# Notebooks de Machine Learning (Kaggle)

Tres competiciones de Kaggle resueltas con *gradient boosting*: dos de clasificación y una de regresión. En las tres el modelo final es **CatBoost**, por su manejo nativo de variables categóricas y nulos.

| Notebook | Problema | Datos | Enfoque | Resultado |
|---|---|---|---|---|
| [01 · Spaceship Titanic](ST_Nicolas_Victor_Graullera_Villen.ipynb) | Clasificación binaria | Pasajeros (Kaggle) | CatBoost + ingeniería de variables (grupo por apellido) | Accuracy de validación ≈ 0,80–0,81 |
| [02 · Diagnóstico de diabetes](Nicolas_graullera_diabetes.ipynb) | Clasificación binaria | 700.000 filas, 24 variables | CatBoost, CV estratificada (5 folds), validación adversarial con XGBoost | OOF AUC 0,726 · test privado 0,693 |
| [03 · Peso al nacer](BW_Nicolas_Victor_Graullera_Villen.ipynb) | Regresión | Estadísticas vitales (EE. UU.) | CatBoost con nulos nativos, codificación cíclica de variables temporales, *early stopping* | RMSE ≈ 480 g en validación · 492 g en test privado |

## Cómo abrirlos

Los `.ipynb` se pueden ver en GitHub o ejecutar en Kaggle Notebooks / Jupyter. Las rutas de datos (`/kaggle/input/...`) son las del entorno de Kaggle; en local hay que descargar el dataset de cada competición.

    pip install -r requirements.txt
    
## 1. Clasificación binaria — Spaceship Titanic

**Archivo:** [`ST_Nicolas_Victor_Graullera_Villen.ipynb`](ST_Nicolas_Victor_Graullera_Villen.ipynb)

**Problema:** predecir si un pasajero fue *transported* tras la colisión de la nave (clasificación binaria).

**Enfoque:**
- Modelo **CatBoostClassifier** (gradient boosting), elegido por su manejo nativo de categóricas y nulos.
- Ingeniería de variables (incluido apellido como señal de grupo).
- Diagnóstico y corrección de tipos para que CatBoost acepte nulos en features categóricas.

**Métrica:** accuracy de validación aproximadamente **0,80–0,81**.

---

## 2. Clasificación — diagnóstico de diabetes

**Archivo:** [`Nicolas_graullera_diabetes.ipynb`](Nicolas_graullera_diabetes.ipynb)

**Problema:** [Playground Series S5E12](https://www.kaggle.com/competitions/playground-series-s5e12) — predecir `diagnosed_diabetes`.

**Datos:** ~**700.000** observaciones y **24** features (enteras, categóricas y continuas), sin nulos.

**Enfoque:**
- Análisis de asimetría y curtosis; sin transformaciones gaussianas (modelos de árboles).
- Modelo final **CatBoost** con validación cruzada **estratificada** (5 folds); **XGBoost** como clasificador de validación adversarial train/test.
- Ingeniería de variables de riesgo metabólico (p. ej. combinación de obesidad central y BMI).

**Métricas:** OOF AUC **0,726**; mejor *private score* **0,693**.

---

## 3. Regresión — peso al nacer (DBWT)

**Archivo:** [`BW_Nicolas_Victor_Graullera_Villen.ipynb`](BW_Nicolas_Victor_Graullera_Villen.ipynb)

**Problema:** estimar el peso al nacer (`DBWT`) a partir de datos del Sistema Nacional de Estadísticas Vitales.

**Enfoque:**
- **CatBoostRegressor**, con tratamiento nativo de nulos y categóricas (mejor que la imputación manual en RMSE).
- Filtro de outliers extremos (`DBWT` &lt; 1000 g).
- *Early stopping* sobre conjunto de validación.

**Métrica:** RMSE ≈ **480 g** en validación (notebook ejecutado); **492 g** en el test privado de Kaggle.


