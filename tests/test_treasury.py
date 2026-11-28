import pandas as pd
import pytest
from pathlib import Path

from lab.treasury import (
    event_labels,
    generate_dispatch_data,
    prepare_layers,
    train_forecaster,
)


def test_synthetic_dataset_has_market_and_calendrical_events():
    data = generate_dispatch_data()
    assert data["agency_id"].nunique() == 5
    assert data["date"].nunique() == 1096
    assert "Mercado local" in event_labels(pd.Timestamp("2025-06-21").date(), 5)
    assert "Pago de prima de junio" in event_labels(pd.Timestamp("2025-06-21").date(), 5)
    assert "Día de la Madre" in event_labels(pd.Timestamp("2025-05-11").date(), 5)


def test_medallion_preparation_counts_invalid_and_duplicate_rows():
    sample = pd.DataFrame(
        [
            {
                "fecha": "2025-01-04",
                "agencia": "A1",
                "municipio": "Silvia",
                "departamento": "Cauca",
                "dinero_despachado_cop": 1000,
                "día_mercado": 2,
            },
            {
                "fecha": "2025-01-04",
                "agencia": "A1",
                "municipio": "Silvia",
                "departamento": "Cauca",
                "dinero_despachado_cop": 1200,
                "día_mercado": 3,
            },
            {
                "fecha": "fecha incorrecta",
                "agencia": "A2",
                "municipio": "Ipiales",
                "departamento": "Nariño",
                "dinero_despachado_cop": 900,
                "día_mercado": 4,
            },
        ]
    )
    layers = prepare_layers(sample)
    assert len(layers["bronze"]) == 3
    assert len(layers["silver"]) == 1
    assert layers["quality"]["invalid_rows"] == 1
    assert layers["quality"]["duplicate_rows"] == 1
    assert "is_local_market_day" in layers["gold"]
    assert layers["silver"]["market_weekday"].iloc[0] == 3


def test_temporal_forecaster_reports_held_out_error_metrics():
    layers = prepare_layers(generate_dispatch_data())
    fitted = train_forecaster(layers["gold"])
    assert fitted["metrics"]["validation_days"] >= 30
    assert fitted["metrics"]["mae_cop"] > 0
    assert fitted["metrics"]["wape_pct"] > 0
    assert fitted["train"]["date"].max() < fitted["test"]["date"].min()


def test_rejects_short_history_and_missing_required_fields():
    with pytest.raises(ValueError, match="120 días"):
        layers = prepare_layers(generate_dispatch_data().head(100))
        train_forecaster(layers["gold"])
    with pytest.raises(ValueError, match="Faltan columnas"):
        prepare_layers(pd.DataFrame({"fecha": ["2025-01-01"]}))


def test_repository_demo_csv_is_ready_for_upload():
    csv_path = Path(__file__).parents[1] / "data" / "efectia_demo_tesoreria.csv"
    layers = prepare_layers(pd.read_csv(csv_path))
    assert layers["quality"]["bronze_rows"] == 5480
    assert layers["quality"]["silver_rows"] == 5480
    assert layers["quality"]["agencies"] == 5
    assert layers["quality"]["date_min"] == "2023-01-01"
    assert layers["quality"]["date_max"] == "2025-12-31"
