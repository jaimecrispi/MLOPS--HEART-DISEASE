"""Inferencia batch: lee un CSV y escribe las predicciones fila a fila.

Uso: python -m src.predict_batch --input examples/batch_input.csv --output results/predictions.csv
"""
import argparse
import sys

import pandas as pd
from pydantic import ValidationError

from src.common import Patient, load_config, load_model, log_inference, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config()
    try:
        pipeline, version = load_model(cfg)
    except FileNotFoundError as e:
        sys.exit(f"ERROR: {e}")

    df = pd.read_csv(args.input)
    output = []
    for i, row in enumerate(df.to_dict(orient="records")):
        row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        try:
            patient = Patient(**row)
            result = predict(pipeline, version, [patient.model_dump()])[0]
            output.append({"row": i, **result, "error": ""})
        except ValidationError as e:
            errors = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'fila'}: {err['msg']}"
                               for err in e.errors())
            output.append({"row": i, "prediction": None, "probability": None,
                           "model_version": version, "error": errors})

    out = pd.DataFrame(output)
    out["prediction"] = out["prediction"].astype("Int64")
    out.to_csv(args.output, index=False)
    n_errors = int((out["error"] != "").sum())
    log_inference(cfg, "batch", version, len(out), n_errors)
    print(f"{len(out)} filas procesadas, {n_errors} con errores -> {args.output}")


if __name__ == "__main__":
    main()
