"""Synthetic treasury-dispatch data preparation and forecasting utilities."""
from __future__ import annotations

from datetime import date, timedelta
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RAW_COLUMNS = [
    "date",
    "agency_id",
    "agency_name",
    "municipality",
    "department",
    "dispatched_cop",
    "operations",
    "market_weekday",
]
NUMERIC_FEATURES = [
    "month",
    "day_of_month",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "is_payday",
    "is_mothers_day_window",
    "is_june_prima_season",
    "is_december_prima_season",
    "is_local_market_day",
    "is_fixed_holiday",
    "is_month_end",
]
CATEGORICAL_FEATURES = [
    "agency_id",
    "municipality",
    "department",
    "market_weekday",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

AGENCIES = [
    ("AG-001", "Agencia Silvia", "Silvia", "Cauca", 5, 210_000_000),
    ("AG-002", "Agencia Ipiales", "Ipiales", "Nariño", 5, 285_000_000),
    ("AG-003", "Agencia San Gil", "San Gil", "Santander", 5, 245_000_000),
    ("AG-004", "Agencia Riosucio", "Riosucio", "Caldas", 5, 175_000_000),
    ("AG-005", "Agencia Sincelejo", "Sincelejo", "Sucre", 5, 310_000_000),
]

ALIASES = {
    "fecha": "date",
    "fecha_despacho": "date",
    "agencia": "agency_id",
    "codigo_agencia": "agency_id",
    "nombre_agencia": "agency_name",
    "municipio": "municipality",
    "departamento": "department",
    "dinero_despachado_cop": "dispatched_cop",
    "dinero_despachado": "dispatched_cop",
    "monto_despachado": "dispatched_cop",
    "operaciones": "operations",
    "transacciones": "operations",
    "dia_mercado": "market_weekday",
}


def _normalized_column(column: object) -> str:
    value = unicodedata.normalize("NFKD", str(column).strip().lower())
    return "".join(character for character in value if not unicodedata.combining(character))


def _second_sunday_of_may(year: int) -> date:
    first_sunday = date(year, 5, 1) + timedelta(days=(6 - date(year, 5, 1).weekday()) % 7)
    return first_sunday + timedelta(days=7)


def _fixed_colombian_holiday(day: date) -> bool:
    return (day.month, day.day) in {
        (1, 1), (5, 1), (7, 20), (8, 7), (12, 8), (12, 25)
    }


def _calendar_features(day: date, market_weekday: int) -> dict:
    mothers_day = _second_sunday_of_may(day.year)
    june_prima = day.month == 6 and 15 <= day.day <= 30
    december_prima = day.month == 12 and 1 <= day.day <= 20
    feature = {
        "month": day.month,
        "day_of_month": day.day,
        "day_of_week": day.weekday(),
        "day_of_year": day.timetuple().tm_yday,
        "is_weekend": int(day.weekday() >= 5),
        "is_payday": int(day.day in (14, 15, 16, 29, 30, 31)),
        "is_mothers_day_window": int(abs((day - mothers_day).days) <= 3),
        "is_june_prima_season": int(june_prima),
        "is_december_prima_season": int(december_prima),
        "is_local_market_day": int(day.weekday() == market_weekday),
        "is_fixed_holiday": int(_fixed_colombian_holiday(day)),
        "is_month_end": int((day + timedelta(days=1)).month != day.month),
    }
    return feature


def event_labels(day: date, market_weekday: int) -> list[str]:
    features = _calendar_features(day, market_weekday)
    labels = []
    if features["is_local_market_day"]:
        labels.append("Mercado local")
    if features["is_payday"]:
        labels.append("Quincena / fin de mes")
    if features["is_mothers_day_window"]:
        labels.append("Día de la Madre")
    if features["is_june_prima_season"]:
        labels.append("Pago de prima de junio")
    if features["is_december_prima_season"]:
        labels.append("Pago de prima de diciembre")
    if features["is_fixed_holiday"]:
        labels.append("Festivo nacional")
    return labels or ["Día ordinario"]


def generate_dispatch_data(seed: int = 20261127) -> pd.DataFrame:
    """Create reproducible demonstration records; amounts are not bank observations."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    weekday_multiplier = {0: 0.82, 1: 0.9, 2: 0.96, 3: 1.0, 4: 1.06, 5: 1.12, 6: 0.56}
    rows = []
    for agency_id, name, municipality, department, market_weekday, baseline in AGENCIES:
        for timestamp in dates:
            day = timestamp.date()
            features = _calendar_features(day, market_weekday)
            multiplier = weekday_multiplier[day.weekday()]
            multiplier += 0.23 * features["is_payday"]
            multiplier += 0.28 * features["is_mothers_day_window"]
            multiplier += 0.34 * features["is_june_prima_season"]
            multiplier += 0.46 * features["is_december_prima_season"]
            multiplier += 0.2 * features["is_local_market_day"]
            multiplier -= 0.18 * features["is_fixed_holiday"]
            multiplier = max(0.25, multiplier)
            dispatch = max(0, baseline * multiplier * rng.normal(1.0, 0.11))
            operations = max(0, int(dispatch / rng.uniform(1_200_000, 2_400_000)))
            rows.append(
                (
                    day,
                    agency_id,
                    name,
                    municipality,
                    department,
                    round(dispatch, 2),
                    operations,
                    market_weekday,
                )
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def prepare_layers(raw: pd.DataFrame) -> dict:
    """Normalize input and produce Bronze, Silver, Gold, and explicit quality counts."""
    if raw.empty:
        raise ValueError("El archivo no contiene registros.")
    renamed = raw.copy()
    renamed.columns = [
        ALIASES.get(normalized, normalized)
        for normalized in (_normalized_column(column) for column in renamed.columns)
    ]
    required = {"date", "agency_id", "municipality", "department", "dispatched_cop"}
    missing = sorted(required - set(renamed.columns))
    if missing:
        raise ValueError("Faltan columnas requeridas: " + ", ".join(missing))

    bronze = renamed.copy()
    bronze["ingestion_source"] = "uploaded_csv"
    bronze["_ingested_at_utc"] = pd.Timestamp.now(tz="UTC")

    silver = renamed.copy()
    silver["date"] = pd.to_datetime(silver["date"], errors="coerce").dt.date
    silver["dispatched_cop"] = pd.to_numeric(silver["dispatched_cop"], errors="coerce")
    if "operations" not in silver:
        silver["operations"] = np.nan
    silver["operations"] = pd.to_numeric(silver["operations"], errors="coerce")
    if "market_weekday" not in silver:
        silver["market_weekday"] = 5
    silver["market_weekday"] = pd.to_numeric(silver["market_weekday"], errors="coerce").fillna(5)
    silver["agency_id"] = silver["agency_id"].astype("string").str.strip()
    for column in ("municipality", "department"):
        silver[column] = silver[column].astype("string").str.strip()
    if "agency_name" not in silver:
        silver["agency_name"] = silver["agency_id"]
    silver["agency_name"] = silver["agency_name"].fillna(silver["agency_id"]).astype("string")

    valid = (
        silver["date"].notna()
        & silver["agency_id"].notna()
        & silver["agency_id"].ne("")
        & silver["municipality"].notna()
        & silver["municipality"].ne("")
        & silver["department"].notna()
        & silver["department"].ne("")
        & silver["dispatched_cop"].notna()
        & silver["dispatched_cop"].ge(0)
        & silver["market_weekday"].between(0, 6)
    )
    invalid_rows = int((~valid).sum())
    silver = silver.loc[valid].copy()
    duplicate_mask = silver.duplicated(["date", "agency_id"], keep="last")
    duplicates = int(duplicate_mask.sum())
    silver = silver.loc[~duplicate_mask].copy()
    silver["market_weekday"] = silver["market_weekday"].astype(int)
    silver["operations"] = silver["operations"].fillna(0).clip(lower=0).astype(int)
    silver = silver.sort_values(["date", "agency_id"]).reset_index(drop=True)
    if silver.empty:
        raise ValueError("No quedaron filas válidas tras limpiar el CSV.")

    gold = build_gold(silver)
    quality = {
        "bronze_rows": int(len(bronze)),
        "silver_rows": int(len(silver)),
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicates,
        "agencies": int(silver["agency_id"].nunique()),
        "date_min": silver["date"].min().isoformat(),
        "date_max": silver["date"].max().isoformat(),
    }
    return {"bronze": bronze, "silver": silver, "gold": gold, "quality": quality}


def build_gold(silver: pd.DataFrame) -> pd.DataFrame:
    gold = silver.copy()
    features = [
        _calendar_features(day, int(market_weekday))
        for day, market_weekday in zip(gold["date"], gold["market_weekday"])
    ]
    calendar = pd.DataFrame(features, index=gold.index)
    gold = pd.concat([gold, calendar], axis=1)
    for column in CATEGORICAL_FEATURES:
        gold[column] = gold[column].astype(str)
    return gold


def train_forecaster(gold: pd.DataFrame) -> dict:
    unique_dates = sorted(gold["date"].unique())
    if len(unique_dates) < 120:
        raise ValueError("Se requieren al menos 120 días de historia para entrenar y evaluar.")
    split_index = max(int(len(unique_dates) * 0.8), len(unique_dates) - 90)
    split_index = min(split_index, len(unique_dates) - 30)
    cutoff = unique_dates[split_index]
    train = gold[gold["date"] < cutoff]
    test = gold[gold["date"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("No fue posible separar historia y validación temporal.")

    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = Pipeline(
        [
            ("prepare", preprocess),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=14,
                    min_samples_leaf=3,
                    n_jobs=1,
                    random_state=20261127,
                ),
            ),
        ]
    )
    model.fit(train[FEATURES], train["dispatched_cop"])
    predictions = np.maximum(0, model.predict(test[FEATURES]))
    errors = test["dispatched_cop"].to_numpy() - predictions
    naive_values = (
        train.groupby(["agency_id", "day_of_week"])["dispatched_cop"]
        .median()
        .to_dict()
    )
    fallback = float(train["dispatched_cop"].median())
    naive = np.array(
        [
            naive_values.get((agency, weekday), fallback)
            for agency, weekday in zip(test["agency_id"], test["day_of_week"])
        ]
    )
    actual = test["dispatched_cop"].to_numpy()
    mae = float(np.mean(np.abs(errors)))
    naive_mae = float(np.mean(np.abs(actual - naive)))
    metrics = {
        "mae_cop": mae,
        "rmse_cop": float(np.sqrt(np.mean(np.square(errors)))),
        "wape_pct": float(np.sum(np.abs(errors)) / max(np.sum(np.abs(actual)), 1) * 100),
        "naive_mae_cop": naive_mae,
        "improvement_vs_naive_pct": float((naive_mae - mae) / naive_mae * 100)
        if naive_mae
        else 0.0,
        "validation_days": int(test["date"].nunique()),
        "validation_rows": int(len(test)),
        "cutoff_date": cutoff.isoformat(),
        "error_band_90_cop": float(np.quantile(np.abs(errors), 0.9)),
    }
    return {"model": model, "metrics": metrics, "train": train, "test": test}


def forecast(model, agencies: pd.DataFrame, dates: list[date]) -> pd.DataFrame:
    records = []
    for agency in agencies.to_dict("records"):
        for day in dates:
            record = {
                "date": day,
                "agency_id": str(agency["agency_id"]),
                "agency_name": str(agency["agency_name"]),
                "municipality": str(agency["municipality"]),
                "department": str(agency["department"]),
                "market_weekday": int(agency["market_weekday"]),
            }
            record.update(_calendar_features(day, int(agency["market_weekday"])))
            records.append(record)
    result = pd.DataFrame(records)
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(str)
    result["forecast_cop"] = np.maximum(0, model.predict(result[FEATURES]))
    result["events"] = [
        ", ".join(event_labels(day, int(market_weekday)))
        for day, market_weekday in zip(result["date"], result["market_weekday"])
    ]
    return result
