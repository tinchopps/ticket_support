# clasificador_tickets.py
"""
Script para la clasificación automática de tickets de soporte y detección de urgencia.

- Lee un archivo CSV con columnas 'id' y 'mensaje'.
- Clasifica cada ticket en una categoría predefinida.
- Detecta urgencia según palabras clave.
- Genera dos archivos de salida: uno con todas las clasificaciones y otro solo con los tickets urgentes.

Uso:
    python clasificador_tickets.py --input tickets.csv --output clasificados.csv --urgentes urgentes.csv

Personaliza las categorías y palabras clave de urgencia al inicio del script.
"""

import argparse
import pandas as pd
import joblib
import re

# Categorías de clasificación (puedes editar)
CATEGORIAS = ["logística", "pagos", "producto defectuoso", "soporte técnico", "otros"]
# Palabras clave para detectar urgencia (puedes editar)
PALABRAS_URGENCIA = ["urgente", "inmediato", "no funciona", "crítico", "inmediatamente", "fallo", "caído", "bloqueado"]

# Ruta al modelo entrenado (ajusta si es necesario)
MODELO_PATH = "modelo_ticket.pkl"
VECTORIZADOR_PATH = "vectorizador_ticket.pkl"

# --- Funciones ---
def leer_tickets_csv(path):
    """Lee el archivo CSV de tickets y valida columnas requeridas."""
    df = pd.read_csv(path)
    if not {'id', 'mensaje'}.issubset(df.columns):
        raise ValueError("El CSV debe tener columnas 'id' y 'mensaje'.")
    return df

def cargar_modelo_y_vectorizador():
    """Carga el modelo y el vectorizador entrenados."""
    modelo = joblib.load(MODELO_PATH)
    vectorizador = joblib.load(VECTORIZADOR_PATH)
    return modelo, vectorizador

def clasificar_ticket(mensaje, modelo, vectorizador):
    """Clasifica un mensaje usando el modelo y vectorizador."""
    X = vectorizador.transform([mensaje])
    pred = modelo.predict(X)[0]
    # Si la predicción no está en CATEGORIAS, asigna 'otros'
    return pred if pred in CATEGORIAS else "otros"

def es_urgente(mensaje):
    """Detecta si un mensaje es urgente según palabras clave."""
    mensaje_lower = mensaje.lower()
    for palabra in PALABRAS_URGENCIA:
        if re.search(rf"\\b{re.escape(palabra)}\\b", mensaje_lower):
            return True
    return False

def procesar_tickets(df, modelo, vectorizador):
    """Clasifica y detecta urgencia en todos los tickets."""
    categorias = []
    urgentes = []
    for _, row in df.iterrows():
        cat = clasificar_ticket(row['mensaje'], modelo, vectorizador)
        categorias.append(cat)
        urgentes.append(es_urgente(row['mensaje']))
    df['categoria'] = categorias
    df['urgente'] = urgentes
    return df

def guardar_resultados(df, output_path, urgentes_path):
    """Guarda el CSV completo y el de urgentes."""
    df.to_csv(output_path, index=False)
    df[df['urgente']].to_csv(urgentes_path, index=False)

# --- Main ---
def main():
    parser = argparse.ArgumentParser(description="Clasificador automático de tickets de soporte.")
    parser.add_argument('--input', required=True, help='Ruta al archivo CSV de entrada')
    parser.add_argument('--output', required=True, help='Ruta al archivo CSV de salida con clasificaciones')
    parser.add_argument('--urgentes', required=True, help='Ruta al archivo CSV de tickets urgentes')
    args = parser.parse_args()

    print("Leyendo tickets...")
    df = leer_tickets_csv(args.input)
    print("Cargando modelo y vectorizador...")
    modelo, vectorizador = cargar_modelo_y_vectorizador()
    print("Clasificando y detectando urgencias...")
    df = procesar_tickets(df, modelo, vectorizador)
    print(f"Guardando resultados en {args.output} y urgentes en {args.urgentes}...")
    guardar_resultados(df, args.output, args.urgentes)
    print("¡Proceso completado!")

if __name__ == "__main__":
    main()
