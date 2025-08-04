# Entrenamiento y guardado del modelo para clasificador_tickets.py
"""
Este script entrena un modelo simple (Naive Bayes) para la clasificación de tickets y guarda el modelo y el vectorizador.
Debe ejecutarse una vez para generar los archivos 'modelo_ticket.pkl' y 'vectorizador_ticket.pkl'.

Ajusta el mapeo de categorías según tus datos reales.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Configuración ---
# Cambia el nombre del archivo si tu dataset es diferente
DATASET_PATH = "preprocessed_ticket.csv"
COLUMNA_TEXTO = "Summary"  # O 'mensaje' si tu CSV ya está listo
COLUMNA_CATEGORIA = "Assignment group"  # O la columna de categoría real

# --- Cargar datos ---
df = pd.read_csv(DATASET_PATH)

# Filtrar solo las categorías de interés (ajusta si es necesario)
CATEGORIAS = ["logística", "pagos", "producto defectuoso", "soporte técnico", "otros"]
# Mapea tus categorías reales a estas si es necesario
def mapear_categoria(cat):
    cat = str(cat).lower()
    if "logist" in cat:
        return "logística"
    if "pago" in cat:
        return "pagos"
    if "defect" in cat or "falla" in cat:
        return "producto defectuoso"
    if "soporte" in cat or "tecnico" in cat or "técnico" in cat:
        return "soporte técnico"
    return "otros"

df["categoria"] = df[COLUMNA_CATEGORIA].apply(mapear_categoria)

# --- Entrenamiento ---
X = df[COLUMNA_TEXTO].astype(str)
y = df["categoria"]

vectorizador = TfidfVectorizer(max_features=3000)
X_vec = vectorizador.fit_transform(X)

modelo = MultinomialNB()
modelo.fit(X_vec, y)

# --- Guardar modelo y vectorizador ---
joblib.dump(modelo, "modelo_ticket.pkl")
joblib.dump(vectorizador, "vectorizador_ticket.pkl")

print("Modelo y vectorizador guardados como 'modelo_ticket.pkl' y 'vectorizador_ticket.pkl'.")
