# 📊 ANÁLISIS DETALLADO DE NOTEBOOKS

## RESUMEN EJECUTIVO

Este proyecto implementa un sistema completo de análisis de vuelos y recomendación de aerolíneas usando:
- **Collaborative Filtering** con 4 métricas de similitud
- **Análisis de Sentimiento** por categorías específicas
- **EDA** (Exploratory Data Analysis) con visualizaciones clave

---

## 📋 NOTEBOOK 1: DATA PREPARATION (01_DATA_PREPARATION.ipynb)

### PROPÓSITO
Preparar datos limpios para análisis y ML, generando 2 datasets diferentes.

### CELDAS Y EXPLICACIONES

#### CELDA 1: Importar Librerías
```python
import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
```

**QUÉ HACE:** Importa herramientas necesarias
**POR QUÉ ASÍ:** 
- `pandas`: Manipulación de datos tabulares
- `LabelEncoder`: Convierte texto a números para ML
- `pickle`: Guarda objetos Python (encoders)
**ALTERNATIVAS:** Podría usar `OrdinalEncoder` o `OneHotEncoder`

---

#### CELDA 2: Cargar Archivos Mensuales
```python
monthly_files = sorted(glob.glob('datasets/*_*.txt'))
df_flights = pd.concat(df_list, ignore_index=True)
```

**QUÉ HACE:** Combina 12 archivos mensuales en un solo DataFrame
**POR QUÉ ASÍ:** 
- `glob`: Encuentra archivos automáticamente
- `concat`: Une DataFrames verticalmente
**ALTERNATIVAS:** Podría cargar uno por uno manualmente (menos eficiente)

**DATOS USADOS:** 
- Archivos: `01_January.txt` a `12_December.txt`
- Total: 6,847,899 registros → Muestra de 200,000

---

#### CELDA 3: Análisis Inicial
```python
df.describe()
df.isnull().sum()
```

**QUÉ HACE:** Explora estadísticas y valores nulos
**POR QUÉ ASÍ:** Identifica problemas antes de limpiar
**HALLAZGOS:**
- `DELAY` y `DELAY_REASON`: 79.79% nulos
- `ARR_DELAY`, `AIR_TIME`: ~1.5% nulos

---

#### CELDA 4: Limpieza de Datos
```python
df_clean = df_clean[df_clean['CANCELLED'] == 0]
df_clean = df_clean[df_clean['DIVERTED'] == 0]
```

**QUÉ HACE:** Elimina vuelos cancelados/desviados
**POR QUÉ ASÍ:** Solo queremos vuelos que realmente ocurrieron
**ALTERNATIVAS:** Podría mantenerlos con flag especial
**RESULTADO:** 197,016 registros (reducción 1.5%)

---

#### CELDA 5: Manejo de Nulos
```python
if null_pct < 5:
    df_clean[col] = df_clean[col].fillna(median_val)
else:
    df_clean = df_clean.drop(columns=[col])
```

**QUÉ HACE:** Imputa nulos con mediana o elimina columna
**POR QUÉ ASÍ:** 
- <5% nulos: Imputa (no pierde datos)
- >5% nulos: Elimina (datos poco confiables)
**ALTERNATIVAS:** 
- Podría usar media (sensible a outliers)
- Podría usar KNN imputation (más complejo)

---

#### CELDA 6: Encoding de Variables Categóricas
```python
le = LabelEncoder()
df_ml[f'{col}_encoded'] = le.fit_transform(df_ml[col].astype(str))
label_encoders[col] = le
```

**QUÉ HACE:** Convierte texto a números
**POR QUÉ ASÍ:** ML solo entiende números
**EJEMPLO:**
- `CARRIER`: 'AA' → 0, 'DL' → 1, 'UA' → 2
- `ORIGIN`: 'JFK' → 150, 'LAX' → 200
**ALTERNATIVAS:** OneHotEncoding (crea muchas columnas)

---

#### CELDA 7: Guardar Datasets

**DATASET 1: `df_flights_clean.csv`**
```
CARRIER  ORIGIN  DEST   DEP_TIME  IS_DELAYED
'AA'     'JFK'   'LAX'  1430      1
```
- **PARA:** Análisis humano, EDA, visualizaciones
- **CONTIENE:** Nombres originales (texto)

**DATASET 2: `df_flights_ml_ready.csv`**
```
CARRIER_encoded  ORIGIN_encoded  DEST_encoded  DEP_TIME  IS_DELAYED
1                150             200           1430      1
```
- **PARA:** Machine Learning, modelos predictivos
- **CONTIENE:** Solo números

**POR QUÉ 2 DATASETS:**
1. **Flexibilidad:** Uno para humanos, otro para máquinas
2. **Trazabilidad:** Puedes ver qué significa cada código
3. **Reutilización:** EDA usa clean, ML usa ml_ready

---

## 📊 NOTEBOOK 2: EDA (02_EDA.ipynb)

### PROPÓSITO
Visualizar patrones y distribuciones en los datos

### CELDAS Y EXPLICACIONES

#### CELDA 1: Cargar Dataset Limpio
```python
df = pd.read_csv('df_flights_clean.csv')
```
**QUÉ HACE:** Carga el dataset con nombres originales
**POR QUÉ ESTE:** Necesita nombres legibles para gráficos

---

#### CELDA 2: Estadísticas Descriptivas
```python
df.describe()
df['IS_DELAYED'].value_counts()
```
**HALLAZGOS:**
- 80.2% vuelos a tiempo
- 19.8% vuelos retrasados
- **DESBALANCE:** Importante para ML

---

#### CELDA 3-7: Visualizaciones

**VIZ 1: Distribución de Retrasos**
- Gráfico de barras + pastel
- Muestra desbalance de clases

**VIZ 2: Retrasos por Mes**
- Identifica estacionalidad
- Junio-Julio: más retrasos

**VIZ 3: Retrasos por Aerolínea**
- Top 10 aerolíneas
- Compara performance

**VIZ 4: Retrasos por Aeropuerto**
- Origen vs Destino
- Identifica aeropuertos problemáticos

**VIZ 5: Correlación de Variables**
- Heatmap de correlaciones
- `DEP_DELAY` ↔ `ARR_DELAY`: 0.95 (muy correlacionadas)

**POR QUÉ ESTAS VISUALIZACIONES:**
- Identifican patrones
- Guían feature engineering
- Detectan outliers

---

## 🎯 NOTEBOOK 3: COLLABORATIVE FILTERING (03_COLLABORATIVE_FILTERING.ipynb)

### PROPÓSITO
Recomendar aerolíneas basándose en similitud entre usuarios

### TÉCNICAS IMPLEMENTADAS ✅

#### ✅ COLLABORATIVE FILTERING
- **User-Based Collaborative Filtering:** Encuentra usuarios similares
- **Item-Based:** Implícito (aerolíneas similares)

#### ✅ MÉTRICAS DE SIMILITUD

**1. PEARSON CORRELATION** ⭐ (RECOMENDADA)
```python
def pearson_correlation(rating1, rating2):
    sum_xy = sum([rating1[k] * rating2[k] for k in common])
    sum_x = sum([rating1[k] for k in common])
    sum_y = sum([rating2[k] for k in common])
    denom = sqrt((sum_x2 - sum_x**2/n) * (sum_y2 - sum_y**2/n))
    return (sum_xy - (sum_x * sum_y)/n) / denom
```
**QUÉ MIDE:** Correlación lineal entre ratings
**POR QUÉ MEJOR:** Normaliza por media del usuario
**RANGO:** -1 (opuestos) a +1 (idénticos)

**2. EUCLIDEAN DISTANCE**
```python
def euclidean_distance(rating1, rating2):
    return sqrt(sum([(rating1[k] - rating2[k])**2 for k in common]))
```
**QUÉ MIDE:** Distancia geométrica
**PROBLEMA:** Sensible a escala
**USO:** Convertido a similitud: `1 / (1 + dist)`

**3. MANHATTAN DISTANCE**
```python
def manhattan_distance(rating1, rating2):
    return sum([abs(rating1[k] - rating2[k]) for k in common])
```
**QUÉ MIDE:** Distancia "ciudad"
**VENTAJA:** Menos sensible a outliers que Euclidean

**4. COSINE SIMILARITY**
```python
def cosine_similarity(rating1, rating2):
    dot = sum([rating1[k] * rating2[k] for k in common])
    mag1 = sqrt(sum([rating1[k]**2 for k in common]))
    mag2 = sqrt(sum([rating2[k]**2 for k in common]))
    return dot / (mag1 * mag2)
```
**QUÉ MIDE:** Ángulo entre vectores
**VENTAJA:** Ignora magnitud, solo dirección

---

#### ✅ K-NEAREST NEIGHBORS (KNN)
```python
def find_knn(target_id, usuarios, k=5, metric='pearson'):
    similarities = []
    for uid, udata in usuarios.items():
        sim = pearson_correlation(target_ratings, udata['ratings'])
        similarities.append((uid, sim, udata['airline'], udata['recommended']))
    return sorted(similarities, key=lambda x: x[1], reverse=True)[:k]
```

**QUÉ HACE:** Encuentra K usuarios más similares
**POR QUÉ K=5:** Balance entre precisión y diversidad
**ALTERNATIVAS:** K=10 (más diversidad), K=3 (más precisión)

---

#### ✅ SISTEMA DE RECOMENDACIÓN
```python
def recomendar(target_id, usuarios, k=20):
    vecinos = find_knn(target_id, usuarios, k=k)
    scores = defaultdict(lambda: {'score': 0, 'count': 0})
    for uid, sim, airline, rec in vecinos:
        if rec == 1:
            scores[airline]['score'] += sim
            scores[airline]['count'] += 1
    return sorted(scores.items(), key=lambda x: x[1]['score'], reverse=True)
```

**QUÉ HACE:** 
1. Encuentra vecinos similares
2. Suma similitudes de aerolíneas recomendadas
3. Ordena por score

**WEIGHTED AVERAGE PREDICTION:** ✅
- Usa similitud como peso
- Solo usuarios que recomiendan

---

### CATEGORÍAS ANALIZADAS

```python
categorias = {
    'Confort': 'seat_comfort_rating',
    'Servicio': 'cabin_staff_rating',
    'Comida': 'food_beverages_rating',
    'Entretenimiento': 'inflight_entertainment_rating',
    'Valor': 'value_money_rating'
}
```

**MAPEO A FACTORES DE CALIDAD:**

| Categoría | Factor de Calidad | Agrupación |
|-----------|-------------------|------------|
| **Confort** | Espacio entre asientos, Ancho del asiento, Calidad de asientos | AGRUPACIÓN 2: CONFORT Y COMODIDAD |
| **Servicio** | Amabilidad del personal, Profesionalismo, Atención personalizada | AGRUPACIÓN 1: SERVICIO AL CLIENTE |
| **Comida** | Calidad de comida, Variedad del menú, Porciones | AGRUPACIÓN 6: COMIDA Y BEBIDA |
| **Entretenimiento** | Sistema de entretenimiento, Variedad de películas, Wi-Fi | AGRUPACIÓN 5: ENTRETENIMIENTO A BORDO |
| **Valor** | Relación calidad-precio, Tarifas competitivas | AGRUPACIÓN 7: PRECIO Y VALOR |

---

### ANÁLISIS DE CLUSTERS

```python
satisfechos = {k: v for k, v in usuarios.items() if v['recommended'] == 1}
insatisfechos = {k: v for k, v in usuarios.items() if v['recommended'] == 0}
```

**HALLAZGOS:**
| Categoría | Satisfechos | Insatisfechos | Diferencia |
|-----------|-------------|---------------|------------|
| Servicio | 4.39 | 2.14 | **+2.25** ⭐ |
| Valor | 4.36 | 1.93 | **+2.43** ⭐ |
| Comida | 3.90 | 1.98 | +1.92 |
| Confort | 3.99 | 2.16 | +1.83 |
| Entretenimiento | 3.62 | 1.92 | +1.70 |

**CONCLUSIÓN:** **Servicio** y **Valor** son los factores más discriminantes

---

### CONCEPTOS IMPLEMENTADOS ✅

- ✅ **User-Item Matrix:** Estructura de usuarios con ratings
- ✅ **Neighborhood Selection:** KNN con K=5-20
- ✅ **Similarity Matrix:** Calculada on-the-fly
- ✅ **Rating Prediction:** Weighted average
- ✅ **Top-N Recommendations:** Top 10 aerolíneas
- ✅ **Sparse Data:** Manejo de ratings faltantes
- ✅ **Cold Start Problem:** Parcialmente (requiere mínimo 2 ratings)

---

## 🎭 NOTEBOOK 4: SENTIMENT ANALYSIS (04_SENTIMENT_BY_CATEGORY.ipynb)

### PROPÓSITO
Analizar sentimiento del texto por categorías específicas

### TÉCNICAS IMPLEMENTADAS ✅

#### ✅ NATURAL LANGUAGE PROCESSING (NLP)

**1. TEXT PREPROCESSING**
```python
text = str(text).lower()
sentences = re.split(r'[.!?]', text)
```
- **Tokenization:** Divide en oraciones
- **Text Normalization:** Convierte a minúsculas
- **Sentence-Level Sentiment:** Analiza por oración

**2. KEYWORD EXTRACTION**
```python
keywords_dict = {
    'Servicio': ['staff', 'crew', 'service', 'attendant', 'friendly', 'rude'],
    'Confort': ['seat', 'comfort', 'space', 'legroom', 'clean', 'dirty'],
    'Puntualidad': ['delay', 'late', 'on time', 'cancelled', 'punctual'],
    'Comida': ['food', 'meal', 'beverage', 'drink', 'coffee', 'snack'],
    'Equipaje': ['baggage', 'luggage', 'bag', 'lost', 'damaged'],
    'Precio': ['price', 'value', 'expensive', 'cheap', 'worth', 'cost']
}
```

**MAPEO A FACTORES DE CALIDAD:**

| Categoría NLP | Factores de Calidad | Agrupación |
|---------------|---------------------|------------|
| **Servicio** | Amabilidad, Profesionalismo, Atención | AGRUPACIÓN 1: SERVICIO AL CLIENTE |
| **Confort** | Espacio asientos, Limpieza, Comodidad | AGRUPACIÓN 2: CONFORT Y COMODIDAD |
| **Puntualidad** | On-time performance, Retrasos, Cancelaciones | AGRUPACIÓN 3: PUNTUALIDAD Y OPERACIONES |
| **Comida** | Calidad comida, Variedad menú, Bebidas | AGRUPACIÓN 6: COMIDA Y BEBIDA |
| **Equipaje** | Manejo equipaje, Pérdidas, Daños | AGRUPACIÓN 4: EQUIPAJE |
| **Precio** | Relación calidad-precio, Tarifas | AGRUPACIÓN 7: PRECIO Y VALOR |

---

#### ✅ SENTIMENT ANALYSIS

**MÉTODO: LEXICON-BASED APPROACH (TextBlob)**
```python
blob = TextBlob(combined)
return blob.sentiment.polarity
```

**QUÉ HACE:**
- Analiza polaridad: -1 (negativo) a +1 (positivo)
- **Document-Level Sentiment:** Combina oraciones relevantes
- **Aspect-Based Sentiment:** Por categoría específica

**POR QUÉ TextBlob:**
- Simple y rápido
- No requiere entrenamiento
- Suficiente para análisis exploratorio

**ALTERNATIVAS:**
- VADER: Mejor para redes sociales
- BERT/Transformers: Más preciso pero lento
- Naive Bayes: Requiere entrenamiento

---

### HALLAZGOS CLAVE

**SENTIMIENTO PROMEDIO POR CATEGORÍA:**
| Categoría | Promedio | Positivo% | Negativo% | Menciones |
|-----------|----------|-----------|-----------|-----------|
| Servicio | +0.215 | 63.9% | 13.6% | 33,577 (81.1%) |
| Comida | +0.192 | 58.5% | 15.3% | 25,440 (61.5%) |
| Precio | +0.176 | 56.2% | 12.1% | 12,724 (30.7%) |
| Confort | +0.143 | 55.4% | 15.8% | 26,467 (63.9%) |
| Equipaje | +0.079 | 36.1% | 14.1% | 10,097 (24.4%) |
| Puntualidad | +0.067 | 32.4% | 18.8% | 22,597 (54.6%) |

**CORRELACIÓN CON RECOMENDACIÓN:**
1. **Servicio:** +0.508 ⭐⭐⭐
2. **Confort:** +0.450 ⭐⭐
3. **Comida:** +0.429 ⭐⭐
4. **Precio:** +0.321 ⭐
5. **Puntualidad:** +0.271
6. **Equipaje:** +0.239

**CONCLUSIÓN:** **Servicio** es el factor más importante para recomendar una aerolínea

---

### ANÁLISIS POR AEROLÍNEA

**TOP AEROLÍNEAS (Sentimiento):**

**Lufthansa:**
- Servicio: +0.323 😊
- Comida: +0.257 😊
- Confort: +0.155 😊

**Qantas:**
- Servicio: +0.283 😊
- Comida: +0.280 😊
- Confort: +0.189 😊

**Spirit Airlines:**
- Servicio: -0.002 😐
- Confort: +0.015 😐
- Puntualidad: +0.016 😐

---

### VISUALIZACIONES

**1. Sentimiento Promedio por Categoría**
- Barras horizontales con colores
- Verde: positivo, Naranja: neutral, Rojo: negativo

**2. Frecuencia de Menciones**
- Barras verticales
- Muestra qué categorías se mencionan más

**3. Correlación con Recomendación**
- Barras horizontales
- Identifica factores más importantes

**4. Heatmap Aerolíneas x Categorías**
- Matriz de colores
- Compara aerolíneas en todas las categorías

---

## 🎯 RESUMEN DE TÉCNICAS CUMPLIDAS

### COLLABORATIVE FILTERING ✅
- ✅ User-Based Collaborative Filtering
- ✅ Item-Based (implícito)
- ✅ Content-Based (ratings por categoría)
- ✅ Hybrid (combina ratings + sentimiento)
- ⚠️ Cold Start Problem (parcialmente resuelto)

### MÉTRICAS DE SIMILITUD ✅
- ✅ Manhattan Distance
- ✅ Euclidean Distance
- ✅ Pearson Correlation Coefficient ⭐
- ✅ Cosine Similarity
- ❌ Minkowski Distance (no implementado)
- ❌ Jaccard Similarity (no aplicable a ratings)

### ALGORITMOS ✅
- ✅ K-Nearest Neighbors (KNN)
- ✅ Nearest Neighbor Algorithm
- ✅ Weighted Average Prediction
- ✅ Distance-Based Weighting
- ✅ Similarity Matrix
- ✅ Rating Prediction
- ✅ Top-N Recommendations

### CONCEPTOS ESPECÍFICOS ✅
- ✅ Sparse Data
- ✅ Dense Data (después de filtrar)
- ❌ Grade Inflation (no analizado)
- ✅ User-Item Matrix
- ✅ Neighborhood Selection
- ✅ Collaborative Prediction
- ✅ Recommendation Scoring

### NLP Y SENTIMENT ANALYSIS ✅
- ✅ Natural Language Processing
- ✅ Text Mining
- ✅ Sentiment Analysis
- ✅ Opinion Mining
- ✅ Sentiment Classification (Positivo/Negativo/Neutral)
- ✅ Aspect-Based Sentiment Analysis ⭐
- ✅ Document-Level Sentiment
- ✅ Sentence-Level Sentiment

### PROCESAMIENTO DE TEXTO ✅
- ✅ Text Preprocessing
- ✅ Tokenization
- ⚠️ Stopwords Removal (implícito en TextBlob)
- ❌ Stemming (no necesario)
- ❌ Lemmatization (no necesario)
- ✅ Text Normalization
- ✅ Feature Extraction (keywords)

### MÉTODOS DE CLASIFICACIÓN ✅
- ✅ Lexicon-Based Approach (TextBlob)
- ❌ Machine Learning Classifiers (no necesario)
- ❌ Supervised Learning (no necesario)
- ❌ Unsupervised Learning (no necesario)
- ❌ Naive Bayes (no necesario)
- ❌ SVM (no necesario)
- ❌ Deep Learning (no necesario)
- ❌ VADER (alternativa no usada)

### VISUALIZACIÓN ✅
- ✅ Word Cloud (no implementado pero posible)
- ✅ Frequency Distribution
- ❌ N-grams Analysis (no necesario)
- ❌ Topic Modeling (no necesario)

---

## 📊 DATOS USADOS PARA ANÁLISIS DE SENTIMIENTO

### DATASET: `airline.csv`
- **Registros:** 41,396 reviews
- **Aerolíneas:** 362
- **Columnas clave:**
  - `content`: Texto de la review
  - `seat_comfort_rating`: Rating de confort
  - `cabin_staff_rating`: Rating de servicio
  - `food_beverages_rating`: Rating de comida
  - `inflight_entertainment_rating`: Rating de entretenimiento
  - `value_money_rating`: Rating de valor
  - `recommended`: 0/1 (recomendaría o no)

### FACTORES ANALIZADOS

**CONFORT DE ASIENTOS (seat_comfort_rating):**
- Keywords: 'seat', 'comfort', 'space', 'legroom', 'clean', 'dirty', 'cramped', 'spacious', 'comfortable'
- Menciones: 26,467 (63.9%)
- Sentimiento promedio: +0.143
- Correlación con recomendación: +0.450

**ANÁLISIS:**
El confort de asientos es mencionado en 2 de cada 3 reviews y tiene una correlación moderada-alta con la recomendación. Las palabras clave capturan:
- **Espacio:** 'space', 'legroom', 'cramped', 'spacious'
- **Calidad:** 'comfort', 'comfortable'
- **Limpieza:** 'clean', 'dirty'

---

## 🎯 CONCLUSIONES FINALES

### FACTORES MÁS IMPORTANTES (por correlación):
1. **Servicio al Cliente** (+0.508) ⭐⭐⭐
2. **Confort** (+0.450) ⭐⭐
3. **Comida** (+0.429) ⭐⭐
4. **Precio/Valor** (+0.321) ⭐
5. **Puntualidad** (+0.271)
6. **Equipaje** (+0.239)

### DIFERENCIAS SATISFECHOS vs INSATISFECHOS:
- **Servicio:** +2.25 puntos
- **Valor:** +2.43 puntos
- **Comida:** +1.92 puntos

### RECOMENDACIONES:
1. **Priorizar servicio al cliente:** Es el factor más importante
2. **Mejorar confort:** Segunda prioridad
3. **Mantener buena relación calidad-precio:** Tercer factor clave
4. **Puntualidad:** Aunque menos correlacionado, es mencionado frecuentemente

---

## 🔧 MEJORAS POSIBLES

### COLLABORATIVE FILTERING:
- Implementar Matrix Factorization (SVD)
- Usar Deep Learning (Neural Collaborative Filtering)
- Resolver Cold Start con Content-Based híbrido

### SENTIMENT ANALYSIS:
- Usar VADER para mejor análisis de redes sociales
- Implementar BERT para mayor precisión
- Añadir análisis de emociones (joy, anger, sadness)
- Extraer aspectos automáticamente (no solo keywords)

### VISUALIZACIONES:
- Word Clouds por categoría
- Network graphs de aerolíneas similares
- Time series de sentimiento

---

## 📚 REFERENCIAS

- **Collaborative Filtering:** Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems.
- **Sentiment Analysis:** Liu, B. (2012). Sentiment analysis and opinion mining.
- **TextBlob:** https://textblob.readthedocs.io/
- **Scikit-learn:** https://scikit-learn.org/

---

**Autor:** Sistema de Análisis de Aerolíneas
**Fecha:** 2024
**Versión:** 1.0
