
"""Stage 4: monitoring, v2 evaluation, and holdout predictions."""

import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]
TRAIN_RAW = ROOT / "data/raw/train.csv"
LATER_RAW = ROOT / "data/raw/later.csv"
TRAIN_FILE = ROOT / "data/processed/train_processed.csv"
LATER_FILE = ROOT / "data/processed/later_processed.csv"
HOLDOUT_FILE = ROOT / "data/processed/holdout_processed.csv"
MODEL_FILE = ROOT / "models/model.joblib"
REPORT = ROOT / "reports/findings.yaml"
PREDICTIONS = ROOT / "predictions/holdout_predictions.csv"

FEATURES = [
    "nearby_shops", "days_to_salary", "footfall_index",
    "distance_to_market_km", "avg_ticket_rs", "other_atms_1km",
    "atm_type_bank_branch", "atm_type_mall", "atm_type_standalone",
    "area_highway", "area_market", "area_residential",
]
TARGET = "withdrawal_thousand_rs"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    train_raw = pd.read_csv(TRAIN_RAW)
    later_raw = pd.read_csv(LATER_RAW)
    train = pd.read_csv(TRAIN_FILE)
    later = pd.read_csv(LATER_FILE)
    holdout = pd.read_csv(HOLDOUT_FILE)

    # Align processed rows to raw data by record_id.
    train = train.set_index("record_id").loc[train_raw.record_id].reset_index()
    later = later.set_index("record_id").loc[later_raw.record_id].reset_index()

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_later = later[FEATURES]
    y_later = later[TARGET]

    # PSI: training decile bins, applied to later data.
    psi = {}
    for col in FEATURES[:6]:
        edges = np.unique(np.quantile(X_train[col], np.linspace(0, 1, 11)))
        if len(edges) < 2:
            psi[col] = 0.0
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        a = np.histogram(X_train[col], bins=edges)[0] / len(X_train)
        b = np.histogram(X_later[col], bins=edges)[0] / len(X_later)
        a = np.maximum(a, 0.0001)
        b = np.maximum(b, 0.0001)
        psi[col] = float(np.sum((b - a) * np.log(b / a)))

    print("\nPSI:")
    for k, v in psi.items():
        print(f"{k}: {v:.6f}")
    print("Most drifted:", max(psi, key=psi.get))

    # V1 evaluation on later dataset and area groups.
    v1 = joblib.load(MODEL_FILE)
    pred_v1 = v1.predict(X_later)
    mae_v1 = mean_absolute_error(y_later, pred_v1)
    area_labels = later_raw.set_index("record_id").loc[later.record_id, "area"].values
    group_mae = {}
    for area in sorted(set(area_labels)):
        mask = area_labels == area
        group_mae[area] = float(mean_absolute_error(y_later[mask], pred_v1[mask]))

    print("\nV1 later MAE:", mae_v1)
    print("MAE by area:", group_mae)

    # Chronological 70/30 split of later dataset.
    order = later_raw.sort_values(["date", "record_id"], kind="stable").record_id
    later_ordered = later.set_index("record_id").loc[order].reset_index()
    split = int(len(later_ordered) * 0.70)
    first, check = later_ordered.iloc[:split], later_ordered.iloc[split:]

    X_v2 = pd.concat([X_train, first[FEATURES]], ignore_index=True)
    y_v2 = pd.concat([y_train, first[TARGET]], ignore_index=True)
    X_check, y_check = check[FEATURES], check[TARGET]

    params = dict(
        n_estimators=100, max_depth=10, min_samples_split=5,
        min_samples_leaf=2, random_state=42,
    )
    v2 = RandomForestRegressor(**params)
    data_hash = hashlib.sha256(
        (sha256(TRAIN_RAW) + sha256(LATER_RAW)).encode()
    ).hexdigest()

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ATM_Cash_Demand_Prediction_Stage4")

    # Log v1 evaluation.
    with mlflow.start_run(run_name="Stage4_V1_Check") as run:
        mlflow.log_metric("mae", float(mean_absolute_error(y_check, v1.predict(X_check))))
        mlflow.log_param("model_version", "v1")
        mlflow.log_param("data_sha256", data_hash)
        print("V1 check run:", run.info.run_id)

    # Train and log v2.
    with mlflow.start_run(run_name="Stage4_V2_Candidate") as run:
        v2.fit(X_v2, y_v2)
        pred_v2 = v2.predict(X_check)
        mae_v2 = float(mean_absolute_error(y_check, pred_v2))
        mlflow.log_params(params)
        mlflow.log_param("model_version", "v2")
        mlflow.log_param("training_rows", len(X_v2))
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_metric("mae", mae_v2)
        mlflow.sklearn.log_model(
    v2,
    "model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)
        print("V2 run:", run.info.run_id)

    pred_v1_check = v1.predict(X_check)
    mae_v1_check = float(mean_absolute_error(y_check, pred_v1_check))
    promote = mae_v2 <= mae_v1_check * 0.92

    print("\nV1 check MAE:", mae_v1_check)
    print("V2 check MAE:", mae_v2)
    print("Promote v2:", promote)

    # Register v2 as a new version. Change champion alias only if rule passes.
    model_uri = f"runs:/{run.info.run_id}/model"
    registered = mlflow.register_model(model_uri, "atm_cash_demand_model")
    if promote:
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(
            "atm_cash_demand_model", "champion", str(registered.version)
        )
        champion = int(registered.version)
        final_model = v2
        print("V2 promoted as champion.")
    else:
        champion = 1
        final_model = v1
        print("V1 remains champion.")

    # Log PSI monitoring run.
    with mlflow.start_run(run_name="Stage4_PSI_Monitoring"):
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_metrics({f"psi_{k}": v for k, v in psi.items()})

    # Holdout predictions from final champion.
    holdout = holdout.set_index("record_id")
    raw_holdout = pd.read_csv(ROOT / "data/raw/holdout_features.csv")
    holdout = holdout.loc[raw_holdout.record_id].reset_index()
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": final_model.predict(holdout[FEATURES]),
    }).to_csv(PREDICTIONS, index=False)

    # Update existing findings report.
    with open(REPORT, encoding="utf-8") as f:
        findings = yaml.safe_load(f)
    findings["monitoring"]["psi"] = psi
    findings["monitoring"]["most_drifted_feature"] = max(psi, key=psi.get)
    findings["monitoring"]["mae_by_group"] = group_mae
    findings["monitoring"]["worst_served_group"] = max(group_mae, key=group_mae.get)
    findings["monitoring"]["mae_v1_on_check"] = mae_v1_check
    findings["monitoring"]["mae_v2_on_check"] = mae_v2
    findings["monitoring"]["decision"] = (
        "promote_v2" if promote else "retain_v1"
    )
    findings["tracking"]["champion_version"] = champion
    with open(REPORT, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print("\nHoldout predictions saved:", PREDICTIONS)
    print("Prediction rows:", len(holdout))
    print("Stage 4 complete.")


if __name__ == "__main__":
    main()
