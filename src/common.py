"""Funciones compartidas: configuración, datos, esquema de entrada, carga del modelo y log."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]


def load_config():
    with open(ROOT / "config" / "config.yaml") as f:
        return yaml.safe_load(f)


def path(relative):
    """Convierte una ruta del config en ruta absoluta dentro del proyecto."""
    return ROOT / relative


def file_sha256(file_path):
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def load_raw_data(cfg):
    """Lee el fichero original ('?' = valor ausente) y binariza el objetivo."""
    df = pd.read_csv(path(cfg["data_path"]), header=None, names=COLUMNS, na_values="?")
    df[cfg["target"]] = (df[cfg["target"]] > 0).astype(int)
    return df


class Patient(BaseModel):
    """Contrato de entrada: las 13 variables predictoras con sus valores admitidos."""
    model_config = ConfigDict(extra="forbid")

    age: float = Field(ge=1, le=120)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(ge=50, le=250)
    chol: float = Field(ge=50, le=700)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(ge=50, le=250)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0, le=10)
    slope: Literal[1, 2, 3]
    ca: Optional[Literal[0, 1, 2, 3]] = None     # puede faltar (el pipeline lo imputa)
    thal: Optional[Literal[3, 6, 7]] = None      # puede faltar (el pipeline lo imputa)


def load_model(cfg):
    """Devuelve (pipeline, versión). Lanza un error claro si no existe el artefacto."""
    model_file = path(cfg["model_path"])
    if not model_file.exists():
        raise FileNotFoundError(
            f"Modelo no disponible en {cfg['model_path']}. Ejecuta antes: python -m src.train")
    pipeline = joblib.load(model_file)
    with open(path(cfg["metadata_path"])) as f:
        version = json.load(f)["model_version"]
    return pipeline, version


def predict(pipeline, version, rows):
    """rows: lista de diccionarios ya validados. Devuelve clase, probabilidad y versión."""
    X = pd.DataFrame(rows)
    proba = pipeline.predict_proba(X)[:, 1]
    return [{"prediction": int(p >= 0.5), "probability": round(float(p), 4),
             "model_version": version} for p in proba]


def log_inference(cfg, source, version, n_records, n_errors):
    """Registro básico de inferencia (sin guardar los valores clínicos)."""
    log_file = path(cfg["inference_log"])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    new = not log_file.exists()
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["timestamp", "source", "model_version", "n_records", "n_errors"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), source, version,
                         n_records, n_errors])
