# Práctica final MLOps - Heart Disease

Este repositorio contiene mi práctica final de la asignatura Introducción al MLOps del Máster en Data Science.

La idea del proyecto es entrenar un modelo que estime si un paciente tiene una enfermedad del corazón, guardarlo y poder usarlo después para hacer predicciones, tanto con un archivo CSV como a través de una API. También he incluido un análisis para comprobar si los datos nuevos cambian respecto a los de entrenamiento (drift).

Es un trabajo académico, así que el modelo no está pensado para hacer diagnósticos reales.

Autor: Jaime Crispi (práctica realizada de forma individual, avisado el profesor)  
Repositorio: https://github.com/jaimecrispi/MLOPS--HEART-DISEASE  
Vídeo de la demo: [ENLACE_AL_VIDEO](https://drive.google.com/file/d/1knOMCViRRDZAplEfR35rYRWTlBK0lr0Z/view?usp=sharing)

## Datos

He usado el subconjunto Cleveland del dataset Heart Disease del repositorio UCI Machine Learning (licencia CC BY 4.0).

- Archivo: `data/raw/processed.cleveland.data`
- SHA256: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`

El hash se puede comprobar con:

```bash
python -c "from src.common import file_sha256; print(file_sha256('data/raw/processed.cleveland.data'))"
```

El dataset tiene 303 pacientes y 13 variables (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal). La variable objetivo `num` la he pasado a binaria: 0 si no hay enfermedad y 1 si el valor original es mayor que 0.

En el EDA (`notebooks/eda.ipynb`) revisé columnas, tipos, valores ausentes y duplicados. Faltan 4 valores en `ca` y 2 en `thal`, que vienen como `?`. Los relleno dentro del pipeline (mediana en las numéricas y el valor más frecuente en las categóricas). No hay filas duplicadas, pero el código las elimina antes de dividir los datos para que una misma fila no pueda acabar en train y en test a la vez.

Los datos se dividen en 80 % para entrenar (242 pacientes) y 20 % para test (61 pacientes, 33 sanos y 28 enfermos), de forma estratificada y con la semilla 42.

## Estructura del proyecto

```
config/config.yaml     parámetros y rutas
data/raw/              dataset original
notebooks/eda.ipynb    análisis exploratorio
src/train.py           entrenamiento y registro de experimentos
src/predict_batch.py   predicción a partir de un CSV
src/api.py             API
src/drift.py           informe de drift
src/common.py          funciones compartidas
tests/                 comprobaciones automáticas
examples/              ejemplos de entrada
models/                modelo guardado y sus metadatos
results/               métricas, gráficos, predicciones e informe de drift
logs/                  registro de las predicciones
```

## Instalación

He usado Python 3.14. En Windows, si el comando `python` no funciona, se puede usar `py` para crear el entorno.

```bash
python -m venv .venv
.venv\Scripts\activate          # en Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Cómo ejecutarlo

Todos los comandos se lanzan desde la carpeta principal del proyecto.

```bash
# Entrenar el modelo
python -m src.train

# Ver los experimentos en MLflow (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Predicción con un CSV
python -m src.predict_batch --input examples/batch_input.csv --output results/predictions.csv
python -m src.predict_batch --input examples/batch_invalid.csv --output results/predictions_invalid.csv

# Arrancar la API (se puede probar en http://127.0.0.1:8000/docs)
uvicorn src.api:app

# Informe de drift
python -m src.drift

# Comprobaciones automáticas (después de entrenar)
python -m pytest
```

## Entrenamiento y resultados

Para cada configuración, el script crea un pipeline con el preprocesado y el modelo, calcula el recall con validación cruzada sobre train, lo entrena y lo evalúa en test. Cada ejecución se guarda en MLflow y en `results/experiments.csv`, con sus parámetros, métricas, el hash de los datos y el commit de Git.

He probado un modelo de referencia (DummyClassifier, que siempre predice la clase más frecuente), regresión logística y random forest:

| Ejecución | Modelo | Parámetros | CV recall | Test recall | Test precision | Test F1 | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| baseline_dummy | Dummy | strategy = most_frequent | 0.000 | 0.000 | 0.000 | 0.000 | 0.541 | 0.500 |
| logreg_C1 | Regresión logística | C = 1.0 | 0.765 | 0.929 | 0.813 | 0.867 | 0.869 | 0.958 |
| logreg_C01 (elegido) | Regresión logística | C = 0.1 | 0.774 | 0.929 | 0.813 | 0.867 | 0.869 | 0.961 |
| rf_100 | Random forest | n_estimators = 100 | 0.765 | 0.929 | 0.813 | 0.867 | 0.869 | 0.954 |
| rf_100_depth4 | Random forest | n_estimators = 100, max_depth = 4 | 0.756 | 0.929 | 0.867 | 0.897 | 0.902 | 0.957 |

Como métrica principal he elegido el recall de la clase positiva. En un caso así me parece más grave no detectar a un enfermo (falso negativo) que dar un falso aviso a una persona sana (falso positivo), que como mucho supondría hacerle más pruebas. Como el recall por sí solo se puede engañar prediciendo siempre "enfermo", también miro precision, F1, accuracy, ROC-AUC y la matriz de confusión.

Elegí el modelo con mejor recall en validación cruzada, que fue la regresión logística con C = 0.1 (versión `1d237d14c33f46d19ab0e33329c82ef1`). El test no lo usé para elegir, solo para la evaluación final. Por eso no me quedé con `rf_100_depth4`, aunque tenga algo más de precision en test. De todas formas, las diferencias entre los cuatro modelos son pequeñas.

Comparado con el modelo de referencia, la mejora es clara: el Dummy no detecta a ningún enfermo (recall 0 y ROC-AUC 0.5), mientras que el modelo elegido detecta 26 de los 28 enfermos del test.

![Matriz de confusión](results/confusion_matrix.png)
![Curva ROC](results/roc_curve.png)

En test hay 2 falsos negativos y 6 falsos positivos. Es decir, se le escapan 2 enfermos a cambio de dar 6 falsos avisos, que me parece un equilibrio razonable para este problema. Hay que tener en cuenta que el test es muy pequeño y que un solo paciente cambia el recall en 3 o 4 puntos.

El modelo elegido se guarda en `models/model.joblib`, y en `models/metadata.json` queda apuntado con qué configuración, datos y commit se generó.

## Predicciones (CSV y API)

Las dos formas de predecir usan el mismo modelo guardado, sin volver a entrenar, y validan los datos de entrada de la misma manera.

Para cada paciente se devuelve la clase predicha (`prediction`), la probabilidad de tener la enfermedad (`probability`) y la versión del modelo (`model_version`). En el CSV de salida también aparece el número de fila (`row`) y, si la fila no es válida, el motivo (`error`).

Valores que acepta cada variable: `sex`, `fbs` y `exang` 0 o 1; `cp` de 1 a 4; `restecg` de 0 a 2; `slope` de 1 a 3; `ca` de 0 a 3 (puede faltar); `thal` 3, 6 o 7 (puede faltar); `age` de 1 a 120; `trestbps` de 50 a 250; `chol` de 50 a 700; `thalach` de 50 a 250; `oldpeak` de 0 a 10. No se aceptan campos que no estén en esta lista.

Ejemplo válido (`examples/request_valid.json`):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/request_valid.json
```

```json
{"prediction": 0, "probability": 0.3585, "model_version": "1d237d14c33f46d19ab0e33329c82ef1"}
```

Ejemplo inválido (`examples/request_invalid.json`, con `sex = 5` y un campo `colesterol` que no existe). La API responde con un error 422 que explica el problema:

```json
{"detail":[{"type":"literal_error","loc":["body","sex"],"msg":"Input should be 0 or 1", ...},
           {"type":"extra_forbidden","loc":["body","colesterol"],"msg":"Extra inputs are not permitted", ...}]}
```

Si el modelo no existe todavía, la API responde con un error 503 y el comando del CSV se para con el mensaje `Modelo no disponible en models/model.joblib. Ejecuta antes: python -m src.train`.

Cada predicción queda apuntada en `logs/inference_log.csv` con la fecha, si viene del CSV o de la API, la versión del modelo, el número de registros y el número de errores. No se guardan los datos médicos de los pacientes.

## Drift

Para simular datos nuevos, cogí una copia del conjunto de test, le quité la etiqueta y modifiqué dos variables a propósito: sumé 40 al colesterol (`chol`) y resté 15 a la frecuencia cardíaca máxima (`thalach`). Lo comparé con los datos de entrenamiento usando Evidently. El dataset original y el test no se modifican.

Evidently usa el test de Kolmogorov-Smirnov para las variables numéricas y chi-cuadrado o Z-test para las categóricas. Considero que una variable tiene drift si el p-value es menor que 0.05. El informe completo con los gráficos está en `results/drift_report.html` y el resumen en `results/drift_summary.csv`:

| Variable | Método | p-value | Drift | Media referencia | Media actual |
|---|---|---|---|---|---|
| age | K-S | 0.8124 | No | 54.55 | 54.00 |
| sex | Z-test | 0.8848 | No | 0.68 | 0.67 |
| cp | chi-cuadrado | 0.3754 | No | 3.15 | 3.18 |
| trestbps | K-S | 0.2762 | No | 130.96 | 134.59 |
| chol | K-S | 0.0029 | Sí | 249.84 | 274.21 |
| fbs | Z-test | 0.7047 | No | 0.14 | 0.16 |
| restecg | chi-cuadrado | 0.0000 | Sí | 0.98 | 1.03 |
| thalach | K-S | 0.0001 | Sí | 149.96 | 133.20 |
| exang | Z-test | 0.9831 | No | 0.33 | 0.33 |
| oldpeak | K-S | 0.2218 | No | 1.00 | 1.20 |
| slope | chi-cuadrado | 0.6781 | No | 1.59 | 1.66 |
| ca | chi-cuadrado | 0.0127 | Sí | 0.61 | 0.93 |
| thal | chi-cuadrado | 0.0310 | Sí | 4.71 | 4.82 |

Salen 5 variables con drift. Dos son las que cambié yo (`chol` y `thalach`), y se detectan claramente. Las otras tres (`restecg`, `ca` y `thal`) no las toqué, así que son falsas alarmas. Creo que se deben a que la muestra es muy pequeña (61 pacientes) y a que estas variables tienen valores que casi no aparecen; por ejemplo, `restecg = 1` solo sale 4 veces en todo el dataset. Además, al hacer 13 pruebas a la vez es normal que alguna salga por casualidad.

Que haya drift no significa que el modelo funcione peor. Solo indica que los datos de entrada han cambiado. Para saber si el modelo ha empeorado harían falta las etiquetas reales de esos pacientes, y aquí no las tenemos. Por eso no reentrenaría automáticamente. Primero revisaría por qué han cambiado el colesterol y las pulsaciones (por ejemplo, un error de unidades o un cambio en los aparatos de medida), comprobaría si las otras alertas se repiten con más datos y, si se pudiera, conseguiría etiquetas de una parte de los pacientes nuevos para medir el rendimiento antes de decidir si reentrenar.

## Decisiones, limitaciones y trabajo futuro

Las decisiones principales han sido:

- Usar el recall como métrica principal, por lo explicado antes sobre los falsos negativos.
- Elegir el modelo solo con validación cruzada y dejar el test para el final.
- Meter el preprocesado dentro del pipeline, para que el CSV y la API transformen los datos exactamente igual.
- Validar las entradas con un único esquema, para que el CSV y la API den los mismos errores.

La principal limitación es que el dataset es pequeño (303 pacientes) y antiguo. Con solo 61 pacientes en test, los resultados cambian bastante con un solo caso, y por eso los cuatro modelos empatan en recall de test. Lo mismo pasa con el drift, que da falsas alarmas.

Como trabajo futuro, me gustaría probar el modelo con pacientes de otros hospitales, por ejemplo con los subconjuntos de Hungría, Suiza y Long Beach del mismo repositorio, para ver si funciona igual de bien fuera de este grupo. También repetiría la evaluación con varias divisiones distintas de los datos para tener resultados más fiables.

## Reparto de tareas

La práctica la he hecho de forma individual, así que me he encargado de todas las partes: EDA, entrenamiento, predicciones por CSV y API, drift, comprobaciones, documentación y vídeo.
