from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from airflow.hooks.postgres_hook import PostgresHook
import pandas as pd
import boto3
import logging
import io
import pickle

# ========== Функция предобработки данных ==========
from preprocessing import preprocess_data

# ========== Конфигурация ==========

S3_BUCKET = Variable.get("s3_bucket_name", default_var=None)
S3_ACCESS_KEY = Variable.get("s3_access_key", default_var=None)
S3_SECRET_KEY = Variable.get("s3_secret_key", default_var=None)

S3_MODEL_KEY = Variable.get("s3_model_key", default_var="catboost_model.pkl")
POSTGRES_CONN_ID = "postgres_sales_db"  # ID подключения в Airflow Connections

CAT_FEATURES = ['store', 'dept', 'is_holiday', 'type']

logger = logging.getLogger(__name__)


# ========== Задачи DAG ==========

def load_data_from_postgres(**context):
    """
    Загрузка данных для инференса из Postgres.

    Создаем временную таблицу inference_data_temp, содержащую:
    - исторические продажи из sales;
    - плановые строки из plan с weekly_sales = NULL;
    - признаки из stores и features.

    В XCom передаем первую дату плана.
    """

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    # Первая дата плана
    first_plan_date = hook.get_first(
        """
        SELECT MIN(date)
        FROM plan
        """
    )[0]

    logger.info("Первая дата плана: %s", first_plan_date)

    # На случай повторного запуска DAG
    hook.run("DROP TABLE IF EXISTS inference_data_temp")

    create_temp_table_sql = """
        CREATE TABLE inference_data_temp AS

        WITH combined_data AS (

            -- Исторические данные
            SELECT
                store,
                dept,
                date,
                weekly_sales,
                is_holiday
            FROM sales
            WHERE date < %(first_plan_date)s

            UNION ALL

            -- Данные для инференса
            SELECT
                store,
                dept,
                date,
                NULL::DOUBLE PRECISION AS weekly_sales,
                is_holiday
            FROM plan
        )

        SELECT
            d.store,
            d.dept,
            d.date,
            d.weekly_sales,
            d.is_holiday,
            s.type,
            s.size,
            f.temperature,
            f.fuel_price,
            f.factor1,
            f.factor2,
            f.factor3,
            f.factor4,
            f.factor5,
            f.cpi,
            f.unemployment
        FROM combined_data d

        LEFT JOIN stores s
            ON d.store = s.store

        LEFT JOIN features f
            ON d.store = f.store
            AND d.dept = f.dept
            AND d.date = f.date
    """

    hook.run(
        create_temp_table_sql,
        parameters={"first_plan_date": first_plan_date}
    )

    # Проверяем получившуюся таблицу
    stats = hook.get_first(
        """
        SELECT
            COUNT(*) AS row_count,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM inference_data_temp
        """
    )

    row_count, min_date, max_date = stats

    logger.info("Количество строк: %s", row_count)
    logger.info("Минимальная дата: %s", min_date)
    logger.info("Максимальная дата: %s", max_date)

    # В XCom передаем только одно значение
    context["ti"].xcom_push(
        key="first_plan_date",
        value=str(first_plan_date)
    )


def preprocess_features(**context):
    """
    Предобработка признаков для инференса.

    1. Получаем первую дату плана из XCom.
    2. Загружаем inference_data_temp из PostgreSQL.
    3. Выполняем preprocess_data.
    4. Оставляем только строки плана.
    5. Удаляем weekly_sales.
    6. Заполняем отсутствующие исторические признаки нулями.
    7. Удаляем строки с оставшимися NaN.
    8. Передаем dataframe через XCom в JSON.
    9. Удаляем временную таблицу.
    """

    ti = context["ti"]

    first_plan_date = ti.xcom_pull(
        task_ids="load_data",
        key="first_plan_date"
    )

    first_plan_date = pd.to_datetime(first_plan_date)

    hook = PostgresHook(
        postgres_conn_id=POSTGRES_CONN_ID
    )

    # Загружаем историю + plan
    engine = hook.get_sqlalchemy_engine()

    df = pd.read_sql_query(
        "SELECT * FROM inference_data_temp",
        con=engine
    )

    logger.info(
        "Загружено %s строк для предобработки",
        len(df)
    )

    df["date"] = pd.to_datetime(df["date"])

    # Та же логика feature engineering,
    # которая использовалась при обучении
    df = preprocess_data(df)

    # После расчета лагов оставляем только plan
    inference_df = df[
        df["date"] >= first_plan_date
    ].copy()

    # Target на инференсе отсутствует
    inference_df = inference_df.drop(
        columns=["weekly_sales"]
    )

    # Для первых недель плана часть исторических
    # признаков невозможно вычислить
    lag_features = [
    "avg_sales_before",
    "sales_1week_ago",
    "sales_2week_ago",
    "sales_4week_ago",
    "mean_sales_2week",
    "mean_sales_4week",
]

    inference_df[lag_features] = inference_df[lag_features].fillna(0)

    # Удаляем строки с оставшимися пропусками
    inference_df = inference_df.dropna().copy()

    logger.info(
        "Строк после предобработки: %s",
        len(inference_df)
    )

    # Передаем уже небольшой dataframe через XCom
    ti.xcom_push(
        key="inference_data",
        value=inference_df.to_json(
            orient="split",
            date_format="iso"
        )
    )

    # Временная таблица больше не нужна
    hook.run(
        "DROP TABLE IF EXISTS inference_data_temp"
    )

    logger.info(
        "Таблица inference_data_temp удалена"
    )


def load_model_from_s3(**context):
    """
    Загрузка обученной модели CatBoost из S3.
    В XCom передается путь до временного файла модели.
    """
    s3_client = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        region_name="ru-central1",
    )

    filebuffer = io.BytesIO()

    s3_client.download_fileobj(
        Bucket=S3_BUCKET,
        Key=S3_MODEL_KEY,
        Fileobj=filebuffer,
    )

    filebuffer.seek(0)

    model_path = "/tmp/catboost_model.pkl"

    with open(model_path, "wb") as f:
        f.write(filebuffer.read())

    context["ti"].xcom_push(
        key="model_path",
        value=model_path,
    )

    logger.info(
        "Модель загружена из S3 и сохранена в %s",
        model_path,
    )


def run_batch_inference(**context):
    """
    Batch-инференс: применение модели к подготовленным данным.
    """
    ti = context["ti"]

    # Загружаем подготовленные данные из XCom
    inference_json = ti.xcom_pull(
        task_ids="preprocess_features",
        key="inference_data"
    )
    inference_df = pd.read_json(
        io.StringIO(inference_json),
        orient="split"
    )

    # Загружаем модель
    model_path = ti.xcom_pull(
        task_ids="load_model",
        key="model_path"
    )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Подготавливаем признаки
    X_inference = inference_df[model.feature_names_].copy()

    for col in CAT_FEATURES:
        X_inference[col] = X_inference[col].astype(str)

    # Выполняем предсказание
    inference_df["predicted_weekly_sales"] = model.predict(X_inference)

    # Отрицательные предсказания заменяем на 0
    inference_df["predicted_weekly_sales"] = (
        inference_df["predicted_weekly_sales"].clip(lower=0)
    )

    # Передаем результат в XCom
    ti.xcom_push(
        key="predictions",
        value=inference_df.to_json(
            orient="split",
            date_format="iso"
        )
    )


def save_predictions_to_postgres(**context):
    """
    Запись результатов предсказаний в таблицу predictions в Postgres.
    """
    ti = context["ti"]

    # 1. Загружаем датафрейм с предсказаниями из XCom
    predictions_json = ti.xcom_pull(
        task_ids="run_inference",
        key="predictions"
    )

    predictions_df = pd.read_json(
        io.StringIO(predictions_json),
        orient="split"
    )

    # Добавляем timestamp
    predictions_df["prediction_timestamp"] = datetime.now()

    # 2. Подключаемся к Postgres
    hook = PostgresHook(
        postgres_conn_id=POSTGRES_CONN_ID
    )

    # 3. Удаляем таблицу, если она существует
    hook.run(
        "DROP TABLE IF EXISTS predictions"
    )

    # 4. Создаем таблицу
    hook.run(
        """
        CREATE TABLE predictions (
            store INT,
            dept INT,
            date DATE,
            predicted_weekly_sales FLOAT,
            prediction_timestamp TIMESTAMP
        )
        """
    )

    # 5. Вставляем данные
    rows = predictions_df[
        [
            "store",
            "dept",
            "date",
            "predicted_weekly_sales",
            "prediction_timestamp",
        ]
    ].values.tolist()

    hook.insert_rows(
        table="predictions",
        rows=rows,
        target_fields=[
            "store",
            "dept",
            "date",
            "predicted_weekly_sales",
            "prediction_timestamp",
        ],
    )

    # 6. Проверяем результат
    row_count = hook.get_first(
        "SELECT COUNT(*) FROM predictions"
    )[0]

    first_rows = hook.get_records(
        """
        SELECT *
        FROM predictions
        LIMIT 5
        """
    )

    logger.info(
        "Количество строк в predictions: %s",
        row_count
    )

    logger.info(
        "Первые 5 строк predictions: %s",
        first_rows
    )


# ========== Определение DAG ==========

default_args = {
    'owner': 'Daria Ulitina',
    'depends_on_past': False,
    'email': ['best_data_scientist_in_the_world@example.com'], # заполнить если вкл уведомления
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=1),
}

dag = DAG(
    'sales_prediction_batch_inference',
    default_args=default_args,
    description='Batch-инференс прогнозирования продаж для Прилавка',
    schedule_interval='0 20 * * 0',  # Каждое воскресенье в 20:00
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['sales', 'ml', 'batch-inference', 'production'],
)

task_load_data = PythonOperator(
    task_id='load_data',
    python_callable=load_data_from_postgres,
    provide_context=True,
    dag=dag,
)

task_preprocess = PythonOperator(
    task_id='preprocess_features',
    python_callable=preprocess_features,
    provide_context=True,
    dag=dag,
)

task_load_model = PythonOperator(
    task_id='load_model',
    python_callable=load_model_from_s3,
    provide_context=True,
    dag=dag,
)

task_inference = PythonOperator(
    task_id='run_inference',
    python_callable=run_batch_inference,
    provide_context=True,
    dag=dag,
)

task_save_predictions = PythonOperator(
    task_id='save_predictions',
    python_callable=save_predictions_to_postgres,
    provide_context=True,
    dag=dag,
)

task_load_data >> task_preprocess
task_load_model >> task_inference
task_preprocess >> task_inference >> task_save_predictions
