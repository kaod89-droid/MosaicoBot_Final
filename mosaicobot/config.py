# -*- coding: utf-8 -*-
"""
Configuración central de MosaicoBot (Proyecto Final).

Junté aquí todas las rutas, umbrales y parámetros para no tenerlos regados
por el código. Si mañana cambio un umbral o el nombre de un archivo, solo
lo cambio en este lugar.
"""
import os
from pathlib import Path

# Carpeta raíz del proyecto (donde está este repositorio)
RAIZ = Path(__file__).resolve().parent.parent

DATA_DIR = RAIZ / "data"
MODELS_DIR = RAIZ / "models"
LOGS_DIR = RAIZ / "logs"
REPORTS_DIR = RAIZ / "reports"

RUTA_CATALOGO = DATA_DIR / "lista_precios_casa_mosaico.csv"
RUTA_DATASET = DATA_DIR / "mochi_dataset_intenciones.csv"
RUTA_FRASES_APRENDER = DATA_DIR / "frases_para_aprender.csv"

# Modelo de texto ya entrenado (TF-IDF + LinearSVC calibrado) guardado con joblib
RUTA_MODELO_TEXTO = MODELS_DIR / "modelo_texto.joblib"

# Modelo de visión v3 (ResNet50 + regresión logística) exportado a TFLite float16
# (~47 MB, cabe en GitHub). El preprocesamiento de ResNet50 va DENTRO del modelo,
# así que recibe la imagen RGB tal cual (valores 0-255).
RUTA_MODELO_VISION_TFLITE = MODELS_DIR / "mosaico_vision_v3_fp16.tflite"
# Modelo del Avance 2 (solo como respaldo/histórico; esperaba imágenes /255)
RUTA_MODELO_VISION_KERAS = MODELS_DIR / "mosaico_vision_v2.keras"
CLASES_VISION = ["crema", "mantequilla", "queso"]  # orden alfabético de flow_from_directory
TAMANO_IMAGEN = (224, 224)

# Umbrales de confianza (los mismos que definí en el Avance 2)
UMBRAL_TEXTO = 0.40          # mensajes de 3+ palabras
UMBRAL_TEXTO_CORTO = 0.25    # mensajes de 1-2 palabras
UMBRAL_IMAGEN = 0.50

# Límites de entrada (prevención de errores y abuso)
MAX_CARACTERES_MENSAJE = 500
MAX_MB_IMAGEN = 20         # las fotos PNG del catálogo llegan a pesar 16 MB
EXTENSIONES_IMAGEN = {"png", "jpg", "jpeg", "webp"}

# Sesiones: después de este tiempo sin actividad se borra la memoria del cliente
MINUTOS_EXPIRACION_SESION = 30

# URL de la API Flask. En Streamlit Cloud se define en Secrets (MOSAICO_API_URL)
API_URL_DEFAULT = os.environ.get("MOSAICO_API_URL", "http://localhost:5000")

# Datos de contacto comercial (se muestran cuando el agente escala con un humano)
CONTACTO_ASESOR = "un asesor de Casa Mosaico"

for _d in (LOGS_DIR, REPORTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
