# -*- coding: utf-8 -*-
"""
Módulo NLP de MosaicoBot.

Es el mismo pipeline que construí en el Avance 2 (normalizar -> tokenizar ->
quitar stopwords -> stemming -> TF-IDF -> LinearSVC calibrado), pero
reorganizado para que se pueda entrenar una sola vez, guardarse con joblib
(Tema 14: persistencia de modelos) y cargarse rápido desde la API o desde
Streamlit sin volver a entrenar cada vez que arranca.

Cambio respecto al Avance 2: la lista de stopwords ya no se descarga de NLTK
en tiempo de ejecución. La guardé en data/stopwords_es.txt porque en la nube
(Streamlit Cloud) la descarga a veces falla y tumbaba toda la app. También
tokenizo con una expresión regular en lugar de word_tokenize (punkt) por la
misma razón: menos dependencias externas = menos puntos de falla.
"""
import re
import unicodedata

import numpy as np
from nltk.stem import SnowballStemmer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config

STEMMER = SnowballStemmer("spanish")


def _cargar_stopwords() -> set:
    ruta = config.DATA_DIR / "stopwords_es.txt"
    try:
        palabras = set(ruta.read_text(encoding="utf-8").split())
    except FileNotFoundError:
        palabras = set()
    # Igual que en el Avance 2: NO quito negaciones ni palabras interrogativas,
    # porque "no quiero crema" y "quiero crema" son intenciones opuestas.
    conservar = {"no", "sin", "más", "mas", "cómo", "como", "cuánto", "cuanto",
                 "cuánta", "dónde", "donde", "qué", "que", "quién", "cuál", "cual"}
    palabras = {normalizar(p) for p in palabras}
    return palabras - {normalizar(c) for c in conservar}


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos, pero respetando la ñ."""
    texto = str(texto).lower().strip()
    texto = texto.replace("ñ", "\x00")  # protejo la ñ antes de quitar acentos
    texto = "".join(c for c in unicodedata.normalize("NFD", texto)
                    if unicodedata.category(c) != "Mn")
    return texto.replace("\x00", "ñ")


STOPWORDS_ES = _cargar_stopwords()
_TOKEN = re.compile(r"[a-zñ0-9]+")


def preprocesar_texto(texto: str) -> str:
    """normalizar -> tokenizar -> quitar stopwords -> stemming."""
    tokens = _TOKEN.findall(normalizar(texto))
    return " ".join(STEMMER.stem(t) for t in tokens
                    if t.isalpha() and t not in STOPWORDS_ES and len(t) > 1)


TFIDF_PARAMS = dict(
    preprocessor=preprocesar_texto,
    ngram_range=(1, 2),   # unigramas y bigramas ("precio mayoreo" pesa distinto a "precio")
    sublinear_tf=True,    # suaviza frecuencias en mensajes largos
    min_df=1,
    max_features=5000,
)


def construir_pipeline() -> Pipeline:
    """TF-IDF -> LinearSVC con class_weight balanced, calibrado para tener probabilidades."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, class_weight="balanced"), cv=3)),
    ])


class ClasificadorIntenciones:
    """Envoltura del pipeline: carga el modelo y aplica el umbral adaptativo."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.clases = [str(c) for c in pipeline.classes_]

    @classmethod
    def desde_archivo(cls, ruta=config.RUTA_MODELO_TEXTO):
        import joblib
        return cls(joblib.load(ruta))

    def predecir(self, texto: str) -> dict:
        """
        Regresa un diccionario con la intención, la confianza y el top-3.
        Si la confianza no supera el umbral, la intención es None y el agente
        decide qué hacer (pedir aclaración o escalar).
        """
        probs = self.pipeline.predict_proba([texto])[0]
        orden = np.argsort(probs)[::-1]
        mejor = orden[0]
        confianza = float(probs[mejor])
        n_palabras = len(texto.split())
        umbral = config.UMBRAL_TEXTO_CORTO if n_palabras <= 2 else config.UMBRAL_TEXTO
        top3 = [(self.clases[i], round(float(probs[i]), 4)) for i in orden[:3]]
        return {
            "intencion": self.clases[mejor] if confianza >= umbral else None,
            "intencion_cruda": self.clases[mejor],
            "confianza": round(confianza, 4),
            "umbral_aplicado": umbral,
            "top3": top3,
        }
