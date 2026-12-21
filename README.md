# Proyecto MLOps - Heart Disease (Cleveland)

Proyecto académico del Máster en Data Science (Introducción al MLOps). **No es una herramienta de diagnóstico** ni debe usarse para tomar decisiones clínicas.

**Autor:** Jaime Crispi Saz  
**Repositorio:** https://github.com/jaimecrispi/MLOPS--HEART-DISEASE  
**Presentación (vídeo):** [ENLACE_AL_VIDEO](https://drive.google.com/file/d/1knOMCViRRDZAplEfR35rYRWTlBK0lr0Z/view?usp=sharing)

## Datos

| | |
|---|---|
| Fuente | UCI Machine Learning Repository - Heart Disease, subconjunto Cleveland (fichero facilitado por el profesor) |
| Licencia | CC BY 4.0 |
| Archivo | `data/raw/processed.cleveland.data` |
| SHA256 | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |

- Objetivo binario: `0` si la etiqueta original `num` es 0 (ausencia), `1` si es mayor que 0 (presencia).
- 13 variables predictoras: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal.
- Valores ausentes: vienen como `?`; hay 4 en `ca` y 2 en `thal`. Se leen como nulos y el pipeline los imputa (mediana en numéricas, moda en categóricas).
- Duplicados: se eliminan antes de la partición, así ningún registro repetido puede quedar a la vez en train y en test.
- Partición estratificada: 80 % entrenamiento (242 pacientes) / 20 % test (61 pacientes: 33 sin enfermedad y 28 con enfermedad), con la semilla `random_state = 42` de `config/config.yaml`.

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
{"prediction": 0, "probability": 0.3585, "model_version": "1d237d14c33f46d19ab0e33329c82ef1"}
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

| Ejecución | Modelo | Parámetros | CV recall | Test recall | Test precision | Test F1 | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| baseline_dummy | Dummy | strategy = most_frequent | 0.000 | 0.000 | 0.000 | 0.000 | 0.541 | 0.500 |
| logreg_C1 | Regresión logística | C = 1.0 | 0.765 | 0.929 | 0.813 | 0.867 | 0.869 | 0.958 |
| **logreg_C01** (elegido) | Regresión logística | C = 0.1 | **0.774** | 0.929 | 0.813 | 0.867 | 0.869 | 0.961 |
| rf_100 | Random forest | n_estimators = 100 | 0.765 | 0.929 | 0.813 | 0.867 | 0.869 | 0.954 |
| rf_100_depth4 | Random forest | n_estimators = 100, max_depth = 4 | 0.756 | 0.929 | 0.867 | 0.897 | 0.902 | 0.957 |

El `run_id` de cada ejecución está en `results/experiments.csv` y en MLflow. El modelo elegido tiene la versión `1d237d14c33f46d19ab0e33329c82ef1`. Aunque `rf_100_depth4` tiene mejor precision en test, no se eligió porque la selección se hace solo con validación cruzada; usar test para elegir sesgaría la evaluación final. Las diferencias de CV recall entre los cuatro modelos son pequeñas (0.756-0.774).

**Métrica principal: recall de la clase positiva.** En este caso un falso negativo (no detectar a un paciente con enfermedad) es más grave que un falso positivo (que solo implicaría pruebas adicionales), así que priorizamos detectar el mayor número posible de positivos. Como un recall alto se puede conseguir prediciendo siempre "enfermo", se reportan también precision, F1, accuracy y ROC-AUC, la matriz de confusión y la curva ROC.

Comparación con la línea base: la línea base (DummyClassifier, clase más frecuente) predice siempre "sin enfermedad", por lo que su recall es 0 y su ROC-AUC 0.5: no detecta ningún enfermo. El modelo elegido, regresión logística con C = 0.1 (`logreg_C01`), obtiene un recall de 0.774 en validación cruzada y de 0.929 en test, con ROC-AUC 0.961.

Matriz de confusión (test) y curva ROC:

![Matriz de confusión](results/confusion_matrix.png)
![Curva ROC](results/roc_curve.png)

Interpretación del equilibrio falsos negativos / falsos positivos: en test, el modelo tiene 2 falsos negativos y 6 falsos positivos. Detecta 26 de los 28 enfermos (recall 0.93) a cambio de marcar como enfermos a 6 pacientes sanos (precision 0.81). Se aceptan más falsos positivos que falsos negativos porque, en un cribado, no detectar a un enfermo es más grave que pedir pruebas adicionales a una persona sana. Con tan pocos pacientes en test, un solo caso cambia el recall en unos 3-4 puntos, así que estas cifras deben leerse con prudencia.

## Monitorización y drift

- **Referencia:** conjunto de entrenamiento.
- **Actual:** copia del conjunto de test, sin etiqueta, con un cambio controlado definido en `config.yaml` (`chol + 40` y `thalach - 15`). No se modifican ni el dataset original ni el test.
- **Método:** `DataDriftPreset` de Evidently con su configuración por defecto para muestras pequeñas: test de Kolmogorov-Smirnov en variables numéricas y chi-cuadrado / Z-test en categóricas.
- **Criterio:** una columna tiene drift si el p-value < 0.05.
- **Resultados:** `results/drift_report.html` (estadísticas y gráficos) y `results/drift_summary.csv`.

| Variable | Método | p-value | Drift | Media referencia | Media actual |
|---|---|---|---|---|---|
| age | K-S | 0.8124 | No | 54.55 | 54.00 |
| sex | Z-test | 0.8848 | No | 0.68 | 0.67 |
| cp | chi-cuadrado | 0.3754 | No | 3.15 | 3.18 |
| trestbps | K-S | 0.2762 | No | 130.96 | 134.59 |
| **chol** | K-S | 0.0029 | **Sí** | 249.84 | 274.21 |
| fbs | Z-test | 0.7047 | No | 0.14 | 0.16 |
| restecg | chi-cuadrado | 0.0000 | Sí | 0.98 | 1.03 |
| **thalach** | K-S | 0.0001 | **Sí** | 149.96 | 133.20 |
| exang | Z-test | 0.9831 | No | 0.33 | 0.33 |
| oldpeak | K-S | 0.2218 | No | 1.00 | 1.20 |
| slope | chi-cuadrado | 0.6781 | No | 1.59 | 1.66 |
| ca | chi-cuadrado | 0.0127 | Sí | 0.61 | 0.93 |
| thal | chi-cuadrado | 0.0310 | Sí | 4.71 | 4.82 |

**Interpretación:** se marcan con drift 5 de 13 variables. Dos de ellas, `chol` y `thalach`, son las que se modificaron a propósito: su media sube de 249.8 a 274.2 y baja de 150.0 a 133.2, respectivamente, y el test K-S lo detecta con claridad (p-value de 0.003 y 0.0001). Las otras tres (`restecg`, `ca` y `thal`) no se modificaron: son falsas alarmas debidas a la partición aleatoria y al tamaño de la muestra. Son variables categóricas con valores muy poco frecuentes (por ejemplo, `restecg = 1` aparece solo 4 veces en todo el dataset), y con 61 filas el test chi-cuadrado es poco fiable. Además, al realizar 13 tests a la vez con un umbral de 0.05, es esperable que alguno salga significativo por azar.

**Alcance y límites:**
- Drift no equivale necesariamente a pérdida de rendimiento: indica que las entradas han cambiado, no que el modelo prediga peor. Sin etiquetas del lote actual no se puede medir esa pérdida.
- Una alerta de drift no justifica reentrenar automáticamente.
- El lote actual tiene pocas filas, por lo que los tests tienen poca potencia: cambios reales pueden no detectarse y, con 13 tests a la vez, alguno puede salir significativo por azar.

**Actuación propuesta:** no reentrenar automáticamente. Primero, investigar el origen del cambio en `chol` y `thalach` (error de unidades, cambio en el equipo de medida o cambio en la población de pacientes). Segundo, confirmar si las alertas de `restecg`, `ca` y `thal` se repiten con lotes más grandes antes de darles importancia. Por último, obtener etiquetas de una muestra del lote actual para medir si el rendimiento del modelo ha empeorado realmente, y decidir solo entonces si reentrenar.

## Decisiones, limitación y siguiente paso

- **Decisiones principales:** (1) Recall de la clase positiva como métrica principal, porque en un cribado un falso negativo es más grave que un falso positivo. (2) Selección del modelo solo con validación cruzada sobre train; test se reserva para la evaluación final. (3) Preprocesamiento (imputación, escalado y one-hot) dentro del mismo pipeline que el modelo, para que batch y API usen exactamente las mismas transformaciones. (4) Validación de las entradas con un único esquema compartido por batch y API, para dar los mismos errores en ambas vías.
- **Limitación relevante:** el dataset es pequeño (303 pacientes) y antiguo. El test tiene solo 61 pacientes (28 con enfermedad), así que un solo caso cambia el recall en unos 3-4 puntos, y los cuatro modelos empatan en recall de test. Por el mismo motivo, el análisis de drift da falsas alarmas en variables categóricas con valores poco frecuentes.
- **Siguiente paso:** validar el modelo con datos más recientes y de otros hospitales (por ejemplo, los subconjuntos de Hungría, Suiza y Long Beach del mismo repositorio) para comprobar si generaliza, y repetir la evaluación con varias particiones para obtener métricas más estables.

## Reparto de responsabilidades

El proyecto se ha realizado de forma individual (comunicado al profesor), por lo que TU_NOMBRE_COMPLETO ha sido responsable de todas las partes: EDA, entrenamiento y experimentación, inferencia batch y API, análisis de drift, comprobaciones automatizadas, documentación y demo.