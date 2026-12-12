"""Informe de drift con Evidently: referencia (train) frente a un lote actual simulado.

El lote actual es una copia de test sin etiqueta a la que se aplica un cambio controlado
(drift_shift en config.yaml). No se modifica ni el dataset original ni el test.

Uso: python -m src.drift
"""
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.common import load_config, path


def main():
    cfg = load_config()
    results = path(cfg["results_dir"])
    reference = pd.read_csv(path(cfg["train_path"])).drop(columns=cfg["target"])
    current = pd.read_csv(path(cfg["test_path"])).drop(columns=cfg["target"])  # copia en memoria
    for column, shift in cfg["drift_shift"].items():
        current[column] = current[column] + shift
    current.to_csv(path("data/processed/current.csv"), index=False)

    # Por defecto Evidently (muestras < 1000): K-S para numéricas, chi-cuadrado / Z-test para
    # categóricas; una columna tiene drift si p-value < 0.05
    report = Report([DataDriftPreset()]).run(current, reference)
    report.save_html(str(results / "drift_report.html"))

    rows = []
    for metric in report.dict()["metrics"]:
        column = metric["config"].get("column")
        if column:
            rows.append({"column": column, "method": metric["config"]["method"],
                         "p_value": round(metric["value"], 4),
                         "drift": metric["value"] < metric["config"]["threshold"],
                         "mean_reference": round(reference[column].mean(), 2),
                         "mean_current": round(current[column].mean(), 2)})
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "drift_summary.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nColumnas con drift: {list(summary.loc[summary['drift'], 'column'])}")
    print(f"Informe: {cfg['results_dir']}/drift_report.html")


if __name__ == "__main__":
    main()
