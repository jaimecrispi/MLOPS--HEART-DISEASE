"""Comprobaciones automatizadas (requieren haber ejecutado antes: python -m src.train).

Uso: python -m pytest
"""
import json

import pytest
from pydantic import ValidationError

from src.common import ROOT, Patient, load_config, load_model, predict

VALID = json.loads((ROOT / "examples" / "request_valid.json").read_text())
INVALID = json.loads((ROOT / "examples" / "request_invalid.json").read_text())


def test_pipeline_loads():
    pipeline, version = load_model(load_config())
    assert hasattr(pipeline, "predict_proba")
    assert version


def test_valid_prediction():
    pipeline, version = load_model(load_config())
    result = predict(pipeline, version, [Patient(**VALID).model_dump()])[0]
    assert result["prediction"] in (0, 1)
    assert 0 <= result["probability"] <= 1
    assert result["model_version"] == version


def test_invalid_input_rejected():
    with pytest.raises(ValidationError):
        Patient(**INVALID)
