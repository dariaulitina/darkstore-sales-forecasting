# Prilavok — Darkstore Weekly Sales Forecasting

## Project overview

Prilavok is a darkstore chain specializing in fast delivery of groceries and everyday goods. The company has operated since 2023 and manages more than 45 darkstores.

**Business problem**

Efficient inventory management is critical to darkstore operations. Purchasing is currently planned manually using historical data and analysts' estimates. This leads to:

- Stock shortages during peak periods and losses of 3–5% of revenue;
- Excess inventory and write-offs of perishable products amounting to 2–3% of revenue;
- High operating costs: analysts spend 15–20 hours per week on manual planning.

**Project objective**

Develop an ML pipeline to forecast weekly sales for each darkstore–department combination.

The model is a `CatBoostRegressor`. Forecasts are generated in weekly batches for all darkstores and departments and used to plan purchases for the following week.

The project includes data exploration and preparation, feature engineering, PSI-based feature stability analysis, model training and evaluation, model storage in S3, and an Airflow DAG for batch inference.

## Data description

Data is stored in PostgreSQL.

**`sales`** — historical sales from February 2023 to October 2025:

- `store` — darkstore identifier;
- `dept` — department identifier;
- `date` — week;
- `weekly_sales` — weekly sales, the target variable;
- `is_holiday` — holiday week indicator.

**`stores`** — darkstore characteristics:

- `store` — darkstore identifier;
- `type` — darkstore type (`A`, `B`, `C`);
- `size` — darkstore size.

**`features`** — external factors:

- `store`, `dept`, `date` — identifiers;
- `temperature` — average weekly temperature;
- `fuel_price` — average fuel price;
- `factor1`–`factor5` — anonymized promotion and discount indicators;
- `cpi` — consumer price index;
- `unemployment` — unemployment rate.

**`plan`** — batch inference data from November 2025 to July 2026. Contains `store`, `dept`, `date`, and `is_holiday`, but not the target variable `weekly_sales`.

## Exploratory analysis and preprocessing

EDA covered sales distributions and trends, seasonality, missing values, duplicates, and anomalies.

The `sales` and `stores` tables contain no missing values or full duplicates. In `features`, substantial missingness was found in `factor2`–`factor5`.

The `weekly_sales` distribution is strongly right-skewed. Analysis of high sales showed associations with seasonality, holidays, darkstore type, and specific departments; therefore, high sales were not removed as outliers.

There were 1,285 negative `weekly_sales` values (0.30% of observations). These may represent returns or adjustments rather than actual negative demand, so they were excluded from training data.

## Feature engineering

Reusable feature engineering functions were implemented.

**Calendar features** derived from `date`:

- `month`;
- `quarter`;
- `year`.

**Historical sales features** calculated for each `store`–`dept` combination:

- `avg_sales_before` — average sales across all available prior history;
- `sales_1week_ago` — sales one week earlier;
- `sales_2week_ago` — sales two weeks earlier;
- `sales_4week_ago` — sales four weeks earlier;
- `mean_sales_2week` — average sales over the previous two weeks;
- `mean_sales_4week` — average sales over the previous four weeks.

Aggregate, lag, and rolling features use only information available before the forecast date. The current `weekly_sales` value is not included in the features.

Feature engineering logic is implemented in `preprocessing.py` and reused during batch inference.

## Model training

**Data split**

Data is split chronologically:

- Training: February 2023 – August 2025;
- Validation: September 2025 – October 2025.

**PSI-based feature stability analysis**

Population Stability Index (PSI) measures feature stability between training and validation:

- `PSI < 0.1` — stable feature;
- `0.1 ≤ PSI < 0.2` — moderate drift;
- `PSI ≥ 0.2` — significant drift.

Darkstore identifiers and characteristics, historical sales features (lags, rolling averages, and `avg_sales_before`), and `factor3` and `factor5` were stable.

Significant drift was found in calendar features and several external factors, including `factor1`, `factor2`, `factor4`, `temperature`, `fuel_price`, `cpi`, and `unemployment`. Features with `PSI ≥ 0.2` were excluded from the final feature set.

**Training**

The forecasting model is `CatBoostRegressor`.

Categorical features:

- `store`;
- `dept`;
- `is_holiday`;
- `type`.

CatBoost handles categorical features directly, so additional one-hot encoding is not used.

The model is trained on historical data and evaluated on a chronological holdout using standard ML metrics.

Validation results:

- **MAE ~1,678**
- **RMSE ~3,394**
- **R² ~0.976**

Training and validation metrics are close, so no pronounced signs of overfitting were observed.

Historical sales features are the most important, particularly `sales_1week_ago`. Other lags, rolling averages, and `avg_sales_before` also contribute substantially.

After training, the model is saved to S3-compatible storage under the key `catboost_model.pkl`.

## Pipeline architecture

Batch inference is implemented as the Airflow DAG `sales_prediction_batch_inference`.

The DAG runs every Sunday at 20:00 and consists of five stages:

1. **`load_data`**
   - Loads historical sales and `plan` data from PostgreSQL;
   - Joins them with `stores` and `features`;
   - Creates the intermediate table `inference_data_temp`;
   - Passes only the first date of the planning period through XCom.
2. **`preprocess_features`**
   - Reads `inference_data_temp`;
   - Applies `preprocess_data` from `preprocessing.py`;
   - Calculates temporal, aggregate, lag, and rolling features;
   - Retains planning-period rows;
   - Passes prepared data through XCom;
   - Drops `inference_data_temp`.
3. **`load_model`**
   - Downloads `catboost_model.pkl` from S3;
   - Saves the model to a temporary local file;
   - Passes the file path through XCom.
4. **`run_inference`**
   - Loads prepared features and the model;
   - Selects features according to `model.feature_names_`;
   - Generates batch predictions;
   - Replaces negative sales forecasts with `0`;
   - Passes results through XCom.
5. **`save_predictions`**
   - Creates the PostgreSQL `predictions` table;
   - Saves forecasts and their generation time.

The final `predictions` table contains:

- `store`;
- `dept`;
- `date`;
- `predicted_weekly_sales`;
- `prediction_timestamp`.

To prevent conflicts involving the shared intermediate table, the DAG allows only one active run at a time (`max_active_runs=1`).

## Repository structure

```text
.
├── dags/
│   ├── dag.py
│   └── preprocessing.py
├── model_training.ipynb
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

`model_training.ipynb` contains exploratory analysis, PSI analysis, model training, and evaluation.

`preprocessing.py` contains shared data preparation and feature engineering logic used during batch inference.

`dag.py` contains the Airflow DAG for data loading, feature preparation, model retrieval, batch inference, and forecast storage.

## Running the project

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure PostgreSQL**

   Create an Airflow Connection:

   ```text
   Conn Id: postgres_sales_db
   Conn Type: Postgres
   Host: <host>
   Schema: <database>
   Login: <user>
   Password: <password>
   Port: <port>
   ```

3. **Configure S3**

   Create the following Airflow Variables:

   ```text
   s3_bucket_name = <bucket-name>
   s3_model_key = catboost_model.pkl
   s3_access_key = <access key>
   s3_secret_key = <secret key>
   ```

   For local execution of `model_training.ipynb`, credentials are passed through environment variables and can be loaded from a local `.env` file. Use `.env.example` as a template.

4. **Train the model** — run `model_training.ipynb`. After training, the model is saved to S3 under `catboost_model.pkl`.

5. **Batch inference**
   - After deploying `dag.py` and `preprocessing.py` to Airflow, the `sales_prediction_batch_inference` DAG appears in the Airflow UI.
   - The DAG can be triggered manually for testing. In normal operation it runs every Sunday at 20:00.

## Data Access and Reproducibility

The original datasets are not included in this repository. Full project execution requires authorized access to the PostgreSQL database and S3 storage, as well as appropriate environment configuration.
