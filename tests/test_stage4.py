"""Stage 4 monitoring output validation tests."""

from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_holdout_predictions_exist():
    path = ROOT / "predictions" / "holdout_predictions.csv"
    assert path.exists()

    df = pd.read_csv(path)
    assert len(df) == 250
    assert list(df.columns) == ["record_id", "prediction"]
    assert df["record_id"].notna().all()
    assert df["prediction"].notna().all()


def test_holdout_predictions_are_numeric():
    df = pd.read_csv(ROOT / "predictions" / "holdout_predictions.csv")
    assert pd.api.types.is_numeric_dtype(df["prediction"])


def test_monitoring_report_contains_psi():
    path = ROOT / "reports" / "findings.yaml"
    with open(path, encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    monitoring = findings["monitoring"]
    assert monitoring["psi"]
    assert "other_atms_1km" in monitoring["psi"]
    assert monitoring["psi"]["other_atms_1km"] > 0


def test_monitoring_report_contains_group_mae():
    with open(ROOT / "reports" / "findings.yaml", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    group_mae = findings["monitoring"]["mae_by_group"]
    assert set(group_mae) == {"Highway", "Market", "Residential"}
    assert all(value >= 0 for value in group_mae.values())


def test_monitoring_report_contains_evaluation():
    with open(ROOT / "reports" / "findings.yaml", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    monitoring = findings["monitoring"]
    assert monitoring["mae_v1_on_check"] >= 0
    assert monitoring["mae_v2_on_check"] >= 0
    assert monitoring["decision"] in {"promote_v2", "retain_v1"}