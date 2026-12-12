"""Entrena la línea base y los modelos, registra las ejecuciones y guarda el mejor pipeline.

Uso: python -m src.train
"""
import json
import shutil
import subprocess

import joblib
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import file_sha256, load_config, load_raw_data, path

MODELS = {"dummy": DummyClassifier, "logreg": LogisticRegression,
          "random_forest": RandomForestClassifier}


def build_pipeline(cfg, run):
    preprocess = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cfg["numeric"]),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cfg["categorical"]),
    ])
    params = dict(run["params"])
    if run["model"] == "random_forest":
        params["random_state"] = cfg["random_state"]
    return Pipeline([("preprocess", preprocess), ("model", MODELS[run["model"]](**params))])


def test_metrics(pipeline, X, y):
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    return {"test_recall": recall_score(y, pred), "test_precision": precision_score(y, pred, zero_division=0),
            "test_f1": f1_score(y, pred), "test_accuracy": accuracy_score(y, pred),
            "test_roc_auc": roc_auc_score(y, proba)}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    cfg = load_config()
    results = path(cfg["results_dir"])
    results.mkdir(exist_ok=True)
    path("models").mkdir(exist_ok=True)

    # 1. Datos: verificar hash, quitar duplicados y partición estratificada
    data_hash = file_sha256(path(cfg["data_path"]))
    if cfg["data_sha256"] and cfg["data_sha256"] != data_hash:
        raise ValueError(f"El hash del dataset no coincide: {data_hash}")
    df = load_raw_data(cfg)
    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()  # así un duplicado no puede acabar en train y en test a la vez
    train, test = train_test_split(df, test_size=cfg["test_size"], stratify=df[cfg["target"]],
                                   random_state=cfg["random_state"])
    path(cfg["train_path"]).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(path(cfg["train_path"]), index=False)
    test.to_csv(path(cfg["test_path"]), index=False)
    X_train, y_train = train.drop(columns=cfg["target"]), train[cfg["target"]]
    X_test, y_test = test.drop(columns=cfg["target"]), test[cfg["target"]]
    print(f"Filas: {len(df)} (duplicados eliminados: {n_duplicates}) | "
          f"train: {len(train)} | test: {len(test)} | "
          f"positivos train: {y_train.mean():.2f} | positivos test: {y_test.mean():.2f}")

    # 2. Ejecuciones: validación cruzada en train, evaluación en test, registro en MLflow y CSV
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment(cfg["experiment_name"])
    commit = git_commit()
    rows, fitted = [], {}
    for run in cfg["runs"]:
        pipeline = build_pipeline(cfg, run)
        cv_recall = cross_val_score(pipeline, X_train, y_train, cv=cfg["cv_folds"], scoring="recall").mean()
        pipeline.fit(X_train, y_train)
        metrics = {"cv_recall": cv_recall, **test_metrics(pipeline, X_test, y_test)}

        with mlflow.start_run(run_name=run["name"]) as mlrun:
            artifact = path(f"models/runs/{mlrun.info.run_id}.joblib")
            artifact.parent.mkdir(exist_ok=True)
            joblib.dump(pipeline, artifact)
            mlflow.log_params({"model": run["model"], **run["params"]})
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"data_sha256": data_hash, "git_commit": commit})
            mlflow.log_artifact(str(artifact))

        fitted[mlrun.info.run_id] = (run, pipeline)
        rows.append({"run_id": mlrun.info.run_id, "name": run["name"], "model": run["model"],
                     "params": json.dumps(run["params"]),
                     **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"{run['name']:<16} cv_recall={cv_recall:.3f}  test_recall={metrics['test_recall']:.3f}")

    # Registro estructurado en CSV (se añaden filas en cada entrenamiento)
    log_csv = results / "experiments.csv"
    pd.DataFrame(rows).to_csv(log_csv, mode="a", header=not log_csv.exists(), index=False)

    # 3. Selección por cv_recall (solo con train); test queda para la evaluación final
    best = max(rows, key=lambda r: r["cv_recall"])
    baseline = rows[0]
    run, pipeline = fitted[best["run_id"]]
    shutil.copy(path(f"models/runs/{best['run_id']}.joblib"), path(cfg["model_path"]))

    metadata = {"model_version": best["run_id"], "run_name": best["name"], "model": run["model"],
                "params": run["params"], "data_file": cfg["data_path"], "data_sha256": data_hash,
                "git_commit": commit, "random_state": cfg["random_state"], "test_size": cfg["test_size"],
                "n_train": len(train), "n_test": len(test), "duplicates_removed": n_duplicates,
                "metrics": {k: v for k, v in best.items() if k.startswith(("cv_", "test_"))},
                "baseline_metrics": {k: v for k, v in baseline.items() if k.startswith(("cv_", "test_"))}}
    with open(path(cfg["metadata_path"]), "w") as f:
        json.dump(metadata, f, indent=2)

    # 4. Gráficos del modelo elegido sobre test: matriz de confusión y curva ROC frente a la línea base
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title(f"Matriz de confusión - {best['name']}")
    plt.savefig(results / "confusion_matrix.png")
    plt.close()
    ax = plt.gca()
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, name=best["name"], ax=ax)
    RocCurveDisplay.from_estimator(fitted[baseline["run_id"]][1], X_test, y_test,
                                   name=baseline["name"], ax=ax)
    plt.title("Curva ROC (test)")
    plt.savefig(results / "roc_curve.png")
    plt.close()

    print(f"\nModelo elegido: {best['name']} (versión {best['run_id']})")
    print(f"Guardado en {cfg['model_path']} y metadatos en {cfg['metadata_path']}")


if __name__ == "__main__":
    main()
