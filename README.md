# Predicción de rangos de precio de inmuebles

Prueba técnica para el cargo de Científico de Datos en Wompi. Autora: Diana Katherine Pedraza.

## 1. Problema y solución

**Problema.** Predecir el rango de precio (`priceRange`) de un inmueble residencial a partir de sus características estructurales, geográficas y descriptivas. La variable objetivo tiene cinco clases ordenadas:

`0-250000` · `250000-350000` · `350000-450000` · `450000-650000` · `650000+`

La predicción busca **priorizar inmuebles para una revisión posterior más detallada**, no reemplazar un avalúo.

**Enfoque.** Clasificación multiclase, evaluada con validación cruzada estratificada de 5 particiones.

- **Métrica principal: F1 macro.** Da el mismo peso a cada rango de precio, incluida la clase menos representada (`0-250000`, 12,5% de los registros).
- **Métricas complementarias:**
  - balanced accuracy
  - accuracy
  - una métrica ordinal, el **acierto ±1 rango**: la proporción de predicciones que coinciden con el rango real o caen en un rango contiguo (uno por encima o uno por debajo). Como los rangos tienen orden, esta métrica mide qué tan graves son los errores.

**Modelo seleccionado.** `HistGradientBoostingClassifier` (gradient boosting de scikit-learn) con variables estructuradas. Los hiperparámetros se ajustaron con `RandomizedSearchCV`:

| Hiperparámetro | Valor |
|---|---|
| learning_rate | 0,05 |
| max_iter | 500 |
| max_leaf_nodes | 15 |
| min_samples_leaf | 40 |
| l2_regularization | 1,0 |

**Resultados (validación cruzada estratificada, 5 particiones)**

| Modelo | F1 macro | Acierto ±1 rango |
|---|---|---|
| Baseline (clase más frecuente) | 0,076 | 0,591 |
| Regresión logística | 0,465 | 0,860 |
| Random Forest | 0,622 | 0,945 |
| **Gradient Boosting ajustado (seleccionado)** | **0,632** | **0,947** |

**Decisiones principales.** La justificación completa está en el notebook, en celdas de markdown junto a cada resultado.

| Decisión | Justificación |
|---|---|
| Gradient Boosting sobre Random Forest | F1 equivalente, menor variabilidad entre particiones (0,008 vs. 0,012) y artefacto más liviano |
| `log1p` en `lotSizeSqFt` | Asimetría de 65,0, que baja a 1,96 |
| Excluir el texto libre (`description`) | El F1 macro bajó de 0,624 a 0,609 con TF-IDF + SVD, aun eliminando los montos en dólares; además hay riesgo de fuga |
| Excluir el código postal imputado | Sin mejora (0,623 vs. 0,624): solo recodifica latitud y longitud |
| Excluir `uid` de las variables | Es un identificador sin significado predictivo; se conserva para trazabilidad |

**Hallazgo clave: dependencia geográfica.** La ubicación es el factor dominante. Al permutar `latitude` o `longitude`, el F1 macro cae cerca de 0,20 puntos absolutos en cada caso.

El modelo también se validó dejando zonas geográficas completas fuera del entrenamiento (20 zonas definidas con K-Means sobre las coordenadas):

- el F1 macro baja de 0,632 a **0,460**
- el acierto ±1 rango baja de 94,7% a **90,1%**

El modelo es confiable dentro de las zonas de Austin cubiertas por el entrenamiento, pero generaliza peor a zonas no vistas. Este hallazgo orienta el diseño en producción (ver sección 9).

## 2. Estructura del repositorio

```
wompi_price_range/
├── data/                      # no versionada; aquí va challenge_train.csv
├── docs/
│   ├── diccionario_datos.md   # diccionario de datos
│   └── architecture.pdf       # Parte 2: arquitectura batch semanal
├── models/
│   ├── price_range_model.joblib
│   └── model_metadata.json    # fecha de entrenamiento, hiperparámetros, métricas de CV
├── notebooks/
│   └── 01_prueba_dkp_modeling.ipynb   # Fase 1: experimentación (ejecutado)
├── src/                       # Fase 2: código modular
│   ├── config.py              # rutas, columnas e hiperparámetros (único lugar para cambiar el comportamiento)
│   ├── data.py                # carga y compuertas de calidad de datos
│   ├── features.py            # preprocesamiento (ColumnTransformer)
│   ├── model.py               # pipeline final
│   ├── metrics.py             # métrica ordinal ±1 rango
│   ├── train.py               # datos crudos -> models/
│   └── predict.py             # CSV de entrada -> uid + clase predicha
├── requirements.txt
└── README.md
```

**Principio de diseño.** Un cambio en el comportamiento del sistema debe implicar cambios mínimos en el código. Las columnas, rutas e hiperparámetros viven solo en `src/config.py`. El preprocesamiento y el modelo forman un único `Pipeline` de scikit-learn, de modo que entrenamiento e inferencia aplican exactamente las mismas transformaciones. Esto evita diferencias entre entrenamiento y producción (*train/serve skew*).

## 3. Entorno

- **Python:** 3.13.9
- **Gestor de dependencias:** pip, con `requirements.txt`. Las librerías del modelo tienen versión fija (scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.5, joblib 1.5.2), porque el artefacto `.joblib` depende de la versión de scikit-learn con la que se entrenó.

Para crear un entorno limpio, desde la raíz del repositorio:

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Datos

El archivo `challenge_train.csv` **no está incluido** en el repositorio. Debe ubicarse en:

```
data/challenge_train.csv
```

La carpeta `data/` está en `.gitignore`.

## 5. Entrenamiento

Desde la raíz del repositorio:

```bash
python -m src.train --data data/challenge_train.csv
```

El script:

1. Carga el CSV crudo y aplica compuertas de calidad:
   - existen las columnas esperadas
   - `uid` no tiene nulos ni duplicados
   - la variable objetivo solo tiene clases válidas

   Si alguna falla, la ejecución se detiene con un error claro en lugar de producir un modelo incorrecto.
2. Estima el desempeño con predicciones fuera de muestra (validación cruzada estratificada de 5 particiones).
3. Entrena el pipeline final con todos los datos.
4. Guarda `models/price_range_model.joblib` y `models/model_metadata.json` (fecha, número de registros, variables, hiperparámetros y métricas de validación).

Salida esperada:

```
Cross-validated metrics: {'f1_macro': 0.6319, 'balanced_accuracy': 0.6248, 'accuracy': 0.6274, 'within_one': 0.9468}
Model saved to models/price_range_model.joblib
```

Argumentos opcionales: `--model` y `--metadata` permiten definir otras rutas de salida.

## 6. Inferencia

```bash
python -m src.predict --input ruta/al/input.csv --output ruta/a/predicciones.csv
```

- **Entrada:** un CSV con el mismo esquema del archivo de entrenamiento, **sin** la columna `priceRange`.
- **Salida:** un CSV con dos columnas, `uid` y `priceRange` (la clase predicha).
- **Opcional:** `--model` carga otro artefacto (por defecto: `models/price_range_model.joblib`).

Prueba rápida con una muestra construida a partir del archivo de entrenamiento:

```bash
python -c "import pandas as pd; pd.read_csv('data/challenge_train.csv').drop(columns='priceRange').head(20).to_csv('data/sample_input.csv', index=False)"
python -m src.predict --input data/sample_input.csv --output predictions/predictions.csv
```

```
uid,priceRange
1748,650000+
13380,350000-450000
4115,0-250000
...
```

## 7. Uso de IA generativa

| Herramienta | Tipo de uso |
|---|---|
| Claude (Anthropic), asistente conversacional | Ayuda conceptual; código inicial y estructura base (*boilerplate*); revisión |

**Flujo de trabajo.** Trabajé de forma iterativa: yo planteaba la siguiente pregunta o decisión, el asistente proponía una celda de código, yo la ejecutaba localmente, revisaba la salida y, a partir de ella, decidía el siguiente paso.

- **Desarrollo propio:**
  - Estructura del notebook y criterios iniciales: no usar `uid` como variable, no eliminar valores extremos y evaluar con métricas adecuadas a clases desbalanceadas.
  - Revisión inicial y calidad de datos: dimensiones, tipos, nulos, duplicados, distribución de la variable objetivo, categorías y descripciones vacías.
  - Análisis exploratorio y hallazgos de las secciones 3 y 4.
- **Ideas propias que se exploraron:**
  - el código postal como variable de sector (sección 6.3)
  - la validación geográfica para cuestionar la dependencia de las coordenadas (sección 7.2)
  - el análisis por zona (sección 7.3)
- **Apoyo del asistente:**
  - **Ayuda conceptual:** estrategia de evaluación (métricas, validación cruzada, riesgos de fuga), interpretación de resultados y diseño de la arquitectura batch.
  - **Código inicial:** propuestas de código para el preprocesamiento, la comparación de modelos, la búsqueda de hiperparámetros y la evaluación. Versión inicial de los módulos de `src/`, del README y del diagrama de arquitectura.
  - **Revisión:** sugerencias sobre la redacción de las interpretaciones.
- **Validación:**
  - Ejecuté cada celda y cada script en mi entorno, y revisé que las salidas tuvieran sentido.
  - Redacté y ajusté las interpretaciones del notebook.
  - Cuestioné conclusiones del asistente cuando no estaban demostradas; por ejemplo, que el modelo extrapola a partir de zonas vecinas, que en el notebook queda como hipótesis y no como hecho.
  - Todos los resultados reportados son los de mis propias ejecuciones.

## 8. Limitaciones y retos

- **Dependencia geográfica.** El F1 macro baja de 0,632 a 0,460 en zonas no vistas durante el entrenamiento. Casi todos los datos son de Austin, por lo que el modelo no debería aplicarse a otras ciudades sin reentrenar.
- **Clases intermedias difíciles de separar.** `350000-450000` tiene el F1 más bajo (0,534), porque se confunde con sus dos rangos vecinos. `0-250000` tiene recall bajo (0,525) y tiende a predecirse un rango por encima.
- **Sin dimensión temporal.** Sin fecha de venta, el modelo no captura la tendencia del mercado; los rangos de precio cambian a medida que el mercado se mueve.
- **Sin datos externos.** No se usaron geocodificación, indicadores de barrio ni índices de mercado.
- **Texto no aprovechado.** Las descripciones se excluyeron tras un resultado negativo con TF-IDF, y tienen riesgo de fuga porque cerca del 4% menciona montos en dólares.

## 9. Próximos pasos

- **Señal de cobertura geográfica:** agregar a cada predicción un indicador de cobertura (distancia a los inmuebles de entrenamiento más cercanos) y una marca `requiere_revision`. Las predicciones se generan siempre; su confiabilidad se reporta junto a ellas, no se usa para descartarlas.
- **Texto:** evaluar embeddings semánticos de `description`, con eliminación estricta de menciones de precio.
- **Código postal externo:** obtenerlo geocodificando la dirección, en lugar de imputarlo a partir de las coordenadas.
- **Modelado ordinal:** un enfoque que penalice más los errores de varios rangos de distancia.
- **Producción:** scoring batch semanal con monitoreo bajo rezago de la etiqueta, descrito en `docs/architecture.pdf` (Parte 2):
  - deriva de datos y proporción del lote fuera de cobertura geográfica, monitoreadas de inmediato
  - F1 macro y acierto ±1 rango por cohorte semanal, cuando llegan los precios reales
  - reentrenamiento con compuertas de validación y comparación *champion/challenger*
