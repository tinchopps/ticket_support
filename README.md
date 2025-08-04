# Clasificación automática de tickets de soporte usando NLP

Este repositorio implementa una solución para clasificar automáticamente tickets de soporte y detectar urgencias usando Machine Learning y procesamiento de lenguaje natural.

## Archivos principales
- `Support Ticket Classification - EDA and Base Modelling.ipynb`: Notebook para exploración, preprocesamiento y entrenamiento del modelo.
- `entrenar_modelo_ticket.py`: Entrena y guarda el modelo y vectorizador para la clasificación de tickets (opcional si usas el notebook).
- `clasificador_tickets.py`: Clasifica tickets desde un CSV y detecta urgencias, generando dos archivos de salida.

## Flujo de trabajo
1. **Preparar y explorar el dataset**:
   - Usa el notebook para limpiar, explorar y preprocesar tu dataset original (`Automatic Ticket Assignment.xlsx` o similar).
   - Genera el archivo `preprocessed_ticket.csv` desde el notebook.

2. **Entrenar y exportar el modelo**:
   - Desde el notebook, ejecuta la celda de exportación para generar `modelo_ticket.pkl` y `vectorizador_ticket.pkl`.
   - Alternativamente, puedes usar `entrenar_modelo_ticket.py` si ya tienes el CSV preprocesado.

3. **Clasificar tickets y detectar urgencias**:
   - Prepara un archivo CSV con al menos las columnas `id` y `mensaje` (puedes renombrar columnas si es necesario).
   - Ejecuta:
     ```bash
     python clasificador_tickets.py --input tickets.csv --output clasificados.csv --urgentes urgentes.csv
     ```
   - Obtendrás dos archivos:
     - `clasificados.csv`: Todos los tickets con su categoría y si son urgentes.
     - `urgentes.csv`: Solo los tickets marcados como urgentes.

## Personalización
- Puedes editar las categorías (`CATEGORIAS`) y palabras clave de urgencia (`PALABRAS_URGENCIA`) al inicio de `clasificador_tickets.py`.
- Si tus columnas tienen otros nombres, adapta los scripts según corresponda.

## Requisitos
- Python 3.7+
- pandas, scikit-learn, joblib

Instala dependencias con:
```bash
pip install pandas scikit-learn joblib
