# 📖 GUÍA PASO A PASO: Cómo Usar la IA de Predicción de Precios

## ✅ PASO 1: Verificar que todo está instalado

Abre PowerShell y ejecuta:

```bash
cd c:\Users\3020\Desktop\ia\stock-prediction-ai
python --version
```

Deberías ver: `Python 3.x.x` ✓

---

## ✅ PASO 2: Ver la demostración interactiva

**Esto te muestra cómo funciona sin necesidad de cambiar nada:**

```bash
python demo.py
```

**Qué verás:**
- Datos descargados: 502 días de TSLA
- Rango de precios: $142.05 - $489.88
- Indicadores calculados: RSI, MACD, Bollinger Bands, SMA
- 15 predicciones reales vs esperadas
- Error promedio: 3.48%

**Tiempo:** ~30 segundos

---

## ✅ PASO 3: Ejecutar la predicción completa

```bash
python main.py
```

**Esto hace:**
1. Descarga datos de AAPL (último 2 años)
2. Calcula 9 indicadores técnicos
3. Entrena el modelo RandomForest
4. Evalúa la precisión (RMSE, MAE, R²)
5. Crea un gráfico: `data/prediction_plot.png`
6. Guarda el modelo: `models/stock_model.pkl`

**Tiempo:** ~60 segundos

---

## ✅ PASO 4: Cambiar de acción (ticker)

**Edita `main.py` con cualquier editor:**

Busca esta línea (aproximadamente línea 17):
```python
TICKER = "AAPL"  # ← Cambia aquí
```

Cambialo a:
```python
TICKER = "TSLA"   # Tesla
# O
TICKER = "GOOG"   # Google  
# O
TICKER = "MSFT"   # Microsoft
```

Luego ejecuta:
```bash
python main.py
```

---

## ✅ PASO 5: Cambiar configuración avanzada

**En `main.py`, puedes ajustar:**

```python
TICKER = "TSLA"           # Stock a predecir
PERIOD = "2y"             # Datos históricos: '1y', '2y', '5y'
MODEL_TYPE = "random_forest"  # 'linear' o 'random_forest'
LOOKBACK_DAYS = 60        # Días anteriores para predecir (30, 60, 90)
USE_INDICATORS = True     # Con/sin indicadores técnicos (True/False)
```

**Ejemplo - Predicción agresiva de corto plazo:**
```python
TICKER = "TSLA"
PERIOD = "1y"
LOOKBACK_DAYS = 30        # Solo 30 días
MODEL_TYPE = "random_forest"
USE_INDICATORS = True
```

Luego ejecuta:
```bash
python main.py
```

---

## ✅ PASO 6: Comparar modelos

**Ver diferencia entre usar o no indicadores técnicos:**

```bash
python compare_models.py
```

**Esto te muestra:**
- Modelo SIN indicadores: RMSE, MAE, R²
- Modelo CON indicadores: RMSE, MAE, R²
- Mejora en precisión: X%
- Gráfico lado-a-lado: `data/comparison_plot.png`

**Tiempo:** ~120 segundos

---

## ✅ PASO 7: Hacer predicción personalizada (en Python)

**Crea un archivo `mi_prediccion.py`:**

```python
from data_fetcher import StockDataFetcher
from stock_predictor import StockPredictor
import numpy as np

# 1. Descargar datos
print("Descargando datos...")
fetcher = StockDataFetcher("MSFT", period="2y")
fetcher.fetch_data()

# 2. Preparar datos con indicadores
print("Preparando indicadores técnicos...")
X_train, X_test, y_train, y_test, scaler = fetcher.prepare_data_with_indicators(60)
X_train = X_train.reshape(X_train.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

# 3. Entrenar
print("Entrenando modelo...")
predictor = StockPredictor("random_forest")
predictor.train(X_train, y_train)

# 4. Evaluar
print("Evaluando precisión...")
metrics = predictor.evaluate(X_test, y_test)

# 5. Predecir
predictions = predictor.predict(X_test[:10])  # Primeras 10

# 6. Mostrar resultados
dummy_pred = np.zeros((len(predictions), 10))
dummy_pred[:, 0] = predictions
pred_actual = scaler.inverse_transform(dummy_pred)[:, 0]

print("\n✓ Primeras 5 predicciones:")
for i in range(5):
    print(f"  Predicción {i+1}: ${pred_actual[i]:.2f}")
```

**Ejecuta:**
```bash
python mi_prediccion.py
```

---

## 📊 CASOS DE USO COMUNES

### Caso 1: Predicción rápida de una acción
```bash
# Edita main.py y cambia TICKER = "GOOG"
python main.py
```

### Caso 2: Comparar precisión de dos modelos
```bash
python compare_models.py
```

### Caso 3: Probar con diferentes períodos
```python
# En main.py:
PERIOD = "5y"  # Datos de 5 años
LOOKBACK_DAYS = 90  # Horizonte más largo
python main.py
```

### Caso 4: Ver cómo funciona (sin escribir código)
```bash
python demo.py
```

---

## 🎯 FLUJO TÍPICO DE USO

```
1. Abre PowerShell
   ↓
2. cd c:\Users\3020\Desktop\ia\stock-prediction-ai
   ↓
3. python demo.py  (Ver cómo funciona)
   ↓
4. Edita main.py (cambiar TICKER si quieres)
   ↓
5. python main.py (Ejecutar predicción)
   ↓
6. Ver archivo: data/prediction_plot.png
   ↓
7. Listo! ✓
```

---

## ❓ PREGUNTAS FRECUENTES

**P: ¿Cada vez que ejecuto, ¿descarga datos nuevos?**
A: Sí, siempre descarga los últimos datos de Yahoo Finance.

**P: ¿Puedo cambiar el modelo?**
A: Sí, en `main.py` cambia `MODEL_TYPE = "linear"` para usar regresión lineal.

**P: ¿Los indicadores mejoran la precisión?**
A: Depende del ticker. Usa `python compare_models.py` para ver.

**P: ¿Puedo predecir múltiples días adelante?**
A: Por ahora solo 1 día. Para multipasos, necesitarías LSTM.

**P: ¿Funciona en tiempo real?**
A: No, solo con datos históricos de Yahoo Finance (cierre del día).

---

## 🚀 PRÓXIMOS PASOS (OPCIONAL)

Si quieres más features:

```bash
# Futuro: LSTM para mejor precisión
# Futuro: API REST para servir predicciones
# Futuro: Alertas automáticas
# Futuro: Base de datos para histórico
```

---

**¡Listo! Ahora puedes usar la IA. Comienza con `python demo.py` para ver cómo funciona.** 🎯
