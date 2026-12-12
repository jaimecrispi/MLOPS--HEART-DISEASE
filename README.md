# Proyecto MLOps - Heart Disease (Cleveland)

Proyecto académico del Máster en Data Science (Introducción al MLOps). **No es una herramienta de diagnóstico** ni debe usarse para tomar decisiones clínicas.

**Autores:** NOMBRE 1, NOMBRE 2
**Repositorio:** URL_DEL_REPOSITORIO
**Demo (vídeo):** ENLACE_AL_VIDEO

## Datos

| | |
|---|---|
| Fuente | UCI Machine Learning Repository - Heart Disease, subconjunto Cleveland (fichero facilitado por el profesor) |
| Licencia | COMPLETAR (la indicada por el profesor) |
| Archivo | `data/raw/processed.cleveland.data` |
| SHA256 | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |

- Objetivo binario: `0` si la etiqueta original `num` es 0 (ausencia), `1` si es mayor que 0 (presencia).
- 13 variables predictoras: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal.
- Valores ausentes: vienen como `?` (en `ca` y `thal`); se leen como nulos y el pipeline los imputa (mediana en numéricas, moda en categóricas).
- Duplicados: se eliminan antes de la partición, así ningún registro repetido puede quedar a la vez en train y en test.
- Partición estratificada: 80 % entrenamiento / 20 % test, semilla `random_state` de `config/config.yaml`.

El hash se puede verificar con:

```bash
python -c "from src.common import file_sha256; print(file_sha256('data/raw/processed.cleveland.data'))"
```

## Estructura

```
config/config.yaml     parámetros y rutas (sin rutas absolutas)
data/raw/              dataset original (no se modifica)
data/processed/        train, test y lote actual (se generan al ejecutar)
notebooks/eda.ipynb    EDA breve
src/train.py           entrenamiento, registro de experimentos y guardado del pipeline
src/predict_batch.py   inferencia batch sobre un CSV
src/api.py             API HTTP (GET /health, POST /predict)
src/drift.py           informe de drift con Evidently
src/common.py          funciones compartidas y esquema de entrada
tests/test_checks.py   comprobaciones automatizadas
examples/              ejemplos de entrada válidos e inválidos
models/                pipeline elegido (model.joblib) y metadatos (metadata.json)
results/               métricas, gráficos, predicciones e informe de drift
logs/                  registro de inferencia
```

## Preparar el entorno

Python 3.14 (en Windows, si `python` no se reconoce, usar `py` para crear el entorno).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Comandos

Todos se ejecutan desde la raíz del proyecto.

```bash
# 1. Entrenar (genera models/, results/experiments.csv, gráficos y registra en MLflow)
python -m src.train

# 2. Ver los experimentos en MLflow (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Inferencia batch
python -m src.predict_batch --input examples/batch_input.csv --output results/predictions.csv
python -m src.predict_batch --input examples/batch_invalid.csv --output results/predictions_invalid.csv

# 4. API (documentación interactiva en http://127.0.0.1:8000/docs)
uvicorn src.api:app

# 5. Informe de drift
python -m src.drift

# 6. Comprobaciones automatizadas (después de entrenar)
python -m pytest
```

## Contrato de entrada / salida

Entrada: las 13 variables predictoras. Valores admitidos: `sex`, `fbs`, `exang` ∈ {0, 1}; `cp` ∈ {1, 2, 3, 4}; `restecg` ∈ {0, 1, 2}; `slope` ∈ {1, 2, 3}; `ca` ∈ {0, 1, 2, 3} (puede faltar); `thal` ∈ {3, 6, 7} (puede faltar); `age` 1-120; `trestbps` 50-250; `chol` 50-700; `thalach` 50-250; `oldpeak` 0-10. No se admiten campos adicionales.

Salida: `prediction` (0/1), `probability` (probabilidad de la clase positiva) y `model_version` (id de la ejecución de MLflow del modelo). En batch se añaden `row` (fila del CSV de entrada) y `error` (motivo si la fila no es válida).

**Ejemplo válido** (`examples/request_valid.json`):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/request_valid.json
```
```json
RESPUESTA_OBTENIDA
```

**Ejemplo inválido** (`examples/request_invalid.json`: `sex = 5` y un campo desconocido `colesterol`) → error 422:

```json
{"detail":[{"type":"literal_error","loc":["body","sex"],"msg":"Input should be 0 or 1", ...},
           {"type":"extra_forbidden","loc":["body","colesterol"],"msg":"Extra inputs are not permitted", ...}]}
```

Si no existe el artefacto, `/health` y `/predict` responden 503 con el mensaje `Modelo no disponible en models/model.joblib. Ejecuta antes: python -m src.train`, y el comando batch termina con ese mismo mensaje.

## Diseño del flujo

1. `train.py` verifica el hash del dataset, elimina duplicados, hace la partición estratificada y guarda train/test.
2. Para cada ejecución de `config.yaml` construye un pipeline (preprocesamiento + modelo), calcula el recall con validación cruzada **solo en train**, lo ajusta con train y lo evalúa en test.
3. Cada ejecución se registra en MLflow (parámetros, métricas, artefacto, hash de datos y commit) y en `results/experiments.csv`.
4. Se elige el modelo con mayor `cv_recall` (sin mirar test), se copia a `models/model.joblib` y se escribe `models/metadata.json`, que relaciona el artefacto con su configuración, versión de datos y commit.
5. Batch y API cargan ese mismo pipeline, sin reentrenar, y validan la entrada con el mismo esquema (`Patient`).
6. Cada inferencia se anota en `logs/inference_log.csv` (fecha, origen, versión del modelo, nº de registros y nº de errores), sin guardar valores clínicos.

## Experimentos y resultados

Ejecuciones: línea base `DummyClassifier` (clase más frecuente), regresión logística (C = 1 y C = 0.1) y random forest (sin límite de profundidad y con `max_depth = 4`).

PEGAR AQUÍ LA TABLA DE `results/experiments.csv`

**Métrica principal: recall de la clase positiva.** En este caso un falso negativo (no detectar a un paciente con enfermedad) es más grave que un falso positivo (que solo implicaría pruebas adicionales), así que priorizamos detectar el mayor número posible de positivos. Como un recall alto se puede conseguir prediciendo siempre "enfermo", se reportan también precision, F1, accuracy y ROC-AUC, la matriz de confusión y la curva ROC.

Comparación con la línea base: COMPLETAR (la línea base predice siempre la clase mayoritaria, 0, por lo que su recall es 0 y su ROC-AUC 0.5).

Matriz de confusión (test) y curva ROC:

![Matriz de confusión](results/confusion_matrix.png)
![Curva ROC](results/roc_curve.png)

Interpretación del equilibrio falsos negativos / falsos positivos: COMPLETAR con los valores de la matriz de confusión.

## Monitorización y drift

- **Referencia:** conjunto de entrenamiento.
- **Actual:** copia del conjunto de test, sin etiqueta, con un cambio controlado definido en `config.yaml` (`chol + 40` y `thalach - 15`). No se modifican ni el dataset original ni el test.
- **Método:** `DataDriftPreset` de Evidently con su configuración por defecto para muestras pequeñas: test de Kolmogorov-Smirnov en variables numéricas y chi-cuadrado / Z-test en categóricas.
- **Criterio:** una columna tiene drift si el p-value < 0.05.
- **Resultados:** `results/drift_report.html` (estadísticas y gráficos) y `results/drift_summary.csv`.

PEGAR AQUÍ LA TABLA DE `results/drift_summary.csv`

**Interpretación:** COMPLETAR (qué columnas se marcan, si coinciden con las que hemos modificado y si alguna otra aparece por azar).

**Alcance y límites:**
- Drift no equivale necesariamente a pérdida de rendimiento: indica que las entradas han cambiado, no que el modelo prediga peor. Sin etiquetas del lote actual no se puede medir esa pérdida.
- Una alerta de drift no justifica reentrenar automáticamente.
- El lote actual tiene pocas filas, por lo que los tests tienen poca potencia: cambios reales pueden no detectarse y, con 13 tests a la vez, alguno puede salir significativo por azar.

**Actuación propuesta:** COMPLETAR (por ejemplo: revisar el origen del cambio en `chol` y `thalach` (error de unidades, cambio de equipo de medida o de población), obtener etiquetas de una muestra del lote actual para medir el rendimiento real y decidir solo entonces si reentrenar).

## Decisiones, limitación y siguiente paso

- **Decisiones principales:** COMPLETAR
- **Limitación relevante:** COMPLETAR (por ejemplo: dataset pequeño y antiguo; las métricas en test, con unas 60 filas, varían mucho según la partición).
- **Siguiente paso:** COMPLETAR

## Reparto de responsabilidades

| Integrante | Responsabilidades |
|---|---|
| NOMBRE 1 | COMPLETAR |
| NOMBRE 2 | COMPLETAR |

Ambos integrantes conocen y pueden explicar el conjunto de la solución.
