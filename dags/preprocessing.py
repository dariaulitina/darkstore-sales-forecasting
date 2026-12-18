import pandas as pd
import numpy as np

import logging
logger = logging.getLogger(__name__)

def create_temporal_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year

    return df


def create_avg_sales_feature(df):
    df = df.copy()

    df = df.sort_values(["store", "dept", "date"])

    df["avg_sales_before"] = (
        df.groupby(["store", "dept"])["weekly_sales"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    return df


def create_lag_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    for weeks in [1, 2, 4]:
        lag_df = df[["store", "dept", "date", "weekly_sales"]].copy()

        lag_df["date"] = lag_df["date"] + pd.Timedelta(weeks=weeks)

        lag_df = lag_df.rename(columns={"weekly_sales": f"sales_{weeks}week_ago"})

        df = df.merge(
            lag_df,
            on=["store", "dept", "date"],
            how="left"
        )

    return df


def create_rolling_features(df):
    df = df.copy()

    df["mean_sales_2week"] = df[["sales_1week_ago", "sales_2week_ago"]].mean(axis=1, skipna=False)

    lag_3week = df[["store", "dept", "date", "weekly_sales"]].copy()

    lag_3week["date"] = (lag_3week["date"] + pd.Timedelta(weeks=3))

    lag_3week = lag_3week.rename(columns={"weekly_sales": "sales_3week_ago"})

    df = df.merge(
        lag_3week,
        on=["store", "dept", "date"],
        how="left"
    )

    df["mean_sales_4week"] = df[
        [
            "sales_1week_ago",
            "sales_2week_ago",
            "sales_3week_ago",
            "sales_4week_ago",
        ]
    ].mean(axis=1, skipna=False)

    df = df.drop(columns=["sales_3week_ago"])

    return df


def preprocess_data(df):
    """
    Полная предобработка данных.

    1. Обрабатывает отрицательные исторические продажи.
    2. Заполняет пропуски числовых признаков средними,
       рассчитанными по историческим данным.
    3. Создает временные признаки.
    4. Создает средние исторические продажи.
    5. Создает лаговые признаки.
    6. Создает скользящие средние.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Удаляем отрицательные исторические продажи,
    # строки plan с weekly_sales = NaN сохраняем
    df = df[
        df["weekly_sales"].isna()
        | (df["weekly_sales"] >= 0)
    ].copy()

    # Заполняем пропуски числовых признаков
    # только по исторической части
    historical_mask = df["weekly_sales"].notna()

    numeric_cols = (
        df.select_dtypes(include=[np.number])
        .columns
        .drop("weekly_sales")
    )

    fill_values = df.loc[historical_mask, numeric_cols].mean()
    df[numeric_cols] = df[numeric_cols].fillna(fill_values)

    df = create_temporal_features(df)
    df = create_avg_sales_feature(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)

    return df