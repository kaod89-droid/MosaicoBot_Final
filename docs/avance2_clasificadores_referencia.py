# -*- coding: utf-8 -*-
"""
=============================================================================
 MosaicoBot v2 — Clasificadores de Texto e Imagen
 Avance 2 | Desarrollo de Aplicaciones con Inteligencia Artificial
 Kenny Ortega Domínguez | Maestría en Inteligencia Artificial | Tecmilenio
=============================================================================

En el Avance 1 construimos MosaicoBot v1 con un enfoque de reglas: diccionarios
de palabras clave y condicionales que mapeaban frases a respuestas predefinidas.
El límite de ese enfoque es claro: si alguien escribe 'kiero pedir' (con k), el
bot no lo reconocía porque no estaba en el diccionario.

En este Avance 2 cambiamos de paradigma. Entrenamos modelos de Machine Learning
que aprenden los patrones del lenguaje a partir de ejemplos. El bot ahora
"entiende" que 'quiero pedir', 'necesito ordenar' y 'kiero pedir' son la misma
intención, porque aprende representaciones estadísticas del texto.

Para Casa Mosaico, esto es importante porque los clientes del sector B2B lácteo
escriben de formas muy distintas (mensajes rápidos de WhatsApp vs correos formales)
y en ocasiones mandan fotos de productos. Este avance construye los dos
clasificadores necesarios para manejar esa variabilidad.

Este archivo implementa los Puntos 2 al 10 del Avance 2. La idea central es
pasar de un chatbot basado en reglas (Avance 1) a uno que "aprende" de datos.
Para eso construimos dos clasificadores:
  1. Texto → TF-IDF + LinearSVC para detectar la intención del usuario
  2. Imagen → ResNet50 con Transfer Learning para identificar el producto

Nota importante: el dataset de texto fue expandido a ≈535 ejemplos en 22 clases
analizando conversaciones reales de WhatsApp de clientes de Casa Mosaico. El
clasificador de imagen sigue trabajando con ≈22 imágenes (limitación conocida).
Este ejercicio es de carácter académico-demostrativo.
"""

# =============================================================================
# INSTALACIÓN DE DEPENDENCIAS (ejecutar sólo en Colab si es necesario)
# =============================================================================
# Descomenta estas líneas si ejecutas en Google Colab:
# !pip install -q nltk scikit-learn tensorflow matplotlib seaborn Pillow

# =============================================================================
# IMPORTACIONES
# =============================================================================
import os
import sys
import json
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# --- NUEVO: fuente externa de precios (Avance 2 — integración CSV) ---
import pandas as pd
from thefuzz import fuzz
import unicodedata as _unicodedata   # alias para no colisionar con el import local de normalizar()

# NLP
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

# Machine Learning - Texto
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from sklearn.preprocessing import LabelEncoder

# Descargas NLTK
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# =============================================================================
# PUNTO 3 — PREPROCESAMIENTO DE TEXTO
# =============================================================================
# Reutilizo exactamente la misma lógica de normalización y stemming que ya
# teníamos en chatbot_casa_mosaico.py para que ambos sistemas sean consistentes.
# El Stemmer aplica el algoritmo Snowball para reducir palabras a su raíz
# morfológica. 'pedidos', 'pidiendo' y 'pedir' se convierten todos en 'ped'.
# Esto es valioso en español, donde los verbos tienen ~50 formas conjugadas
# distintas. Sin stemming, el modelo vería 'pedir' y 'pedirán' como vocabulario
# completamente diferente, aunque representen la misma intención del cliente.

STEMMER = SnowballStemmer("spanish")
STOPWORDS_ES = set(stopwords.words("spanish"))

# Palabras que NO debemos eliminar aunque sean stopwords, porque cambian el
# significado en nuestro contexto (p.ej. "no" en "no quiero pedir")
STOPWORDS_ES -= {"no", "sin", "más", "cómo", "cuánto", "cuánta",
                 "dónde", "qué", "quién", "cuál"}


def normalizar(texto: str) -> str:
    """Convierte a minúsculas y elimina caracteres especiales."""
    import unicodedata
    texto = texto.lower().strip()
    # Normalizar acentos manteniendo ñ
    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn" or c == "̃"
    )
    # Reconstruir ñ
    texto = texto.replace("ñ", "ñ")
    return texto


def preprocesar_texto(texto: str) -> str:
    """
    Pipeline completo de texto: normalizar → tokenizar → quitar stopwords
    → aplicar stemming → reconstruir como cadena.

    Este preprocesador se pasa directamente al TfidfVectorizer como parámetro
    'preprocessor', de modo que la vectorización ya recibe texto limpio.

    Ejemplo del pipeline con '¿Cuánto cuesta el queso crema?':
    1. normalizar → 'cuanto cuesta el queso crema'
    2. tokenizar  → ['cuánto', 'cuesta', 'el', 'queso', 'crema']
    3. filtrar stopwords (conservar 'cuánto') → ['cuánto', 'cuesta', 'queso', 'crema']
    4. stemming → ['cuant', 'cuest', 'ques', 'crem']
    El vector final contiene stems, no palabras completas — TF-IDF opera sobre ellos.
    """
    texto_norm = normalizar(texto)
    tokens = word_tokenize(texto_norm, language="spanish")
    tokens_filtrados = [
        STEMMER.stem(t) for t in tokens
        if t.isalpha() and t not in STOPWORDS_ES and len(t) > 1
    ]
    return " ".join(tokens_filtrados)


# =============================================================================
# PUNTO 2 — DATASET DE ENTRENAMIENTO CONVERSACIONAL
# =============================================================================
# A partir de este avance cargamos el dataset desde un archivo CSV externo
# (mochi_dataset_intenciones.csv) en lugar de tener los datos hardcodeados.
# Esto permite actualizar el vocabulario sin tocar el código: solo se agrega
# una nueva fila al CSV y al reentrenar el modelo se beneficia automáticamente.
#
# El dataset expandido cubre 22 clases con ~535 ejemplos totales (~24 por clase
# en promedio). La expansión se realizó analizando conversaciones reales de
# WhatsApp de clientes de Casa Mosaico para capturar vocabulario específico:
# términos de marca (Anchor, Lurpak, Padilla), subcategorías de producto
# (pizzero, mix 70-30), respuestas cortas de confirmación (si/no/sip/orale),
# y solicitudes de zonas de cobertura específicas (Celaya, León, Tula).
#
# Se eliminó la clase 'estadisticas' (orientada a monitoreo interno) y se
# agregaron 7 nuevas intenciones que surgieron del análisis de los chats reales:
#   muestra, promocion, precio_por_kg, cobertura_zona, consumo_mayor,
#   producto_no_disponible, frecuencia_entrega
#
# El riesgo del desbalance severo sigue siendo real: si 'precio' tuviera 100
# ejemplos y 'cancelar_pedido' solo 3, el bot prácticamente nunca detectaría
# cancelaciones — un error operativo grave para Casa Mosaico.

import csv as _csv

def cargar_dataset_desde_csv(ruta_csv: str) -> list:
    """
    Carga el dataset de entrenamiento desde un archivo CSV.
    El CSV debe tener dos columnas: 'texto' e 'intencion'.

    Retorna una lista de tuplas (texto, intencion) compatible con el
    resto del pipeline de sklearn.
    """
    datos = []
    try:
        with open(ruta_csv, newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f)
            for fila in reader:
                texto = fila.get("texto", "").strip()
                intencion = fila.get("intencion", "").strip()
                if texto and intencion:
                    datos.append((texto, intencion))
        print(f"[Dataset CSV] Cargados {len(datos)} ejemplos desde '{ruta_csv}'")
    except FileNotFoundError:
        print(f"[Dataset CSV] ⚠️  Archivo no encontrado: '{ruta_csv}'")
        print("[Dataset CSV]    Se usará el dataset de respaldo embebido.")
        datos = []
    except Exception as e:
        print(f"[Dataset CSV] ⚠️  Error al leer CSV: {e}")
        datos = []
    return datos


# Intentar cargar desde CSV; si falla, usar dataset de respaldo mínimo.
# El CSV debe estar en la misma carpeta que este script.
_ruta_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "mochi_dataset_intenciones.csv")
DATOS_ENTRENAMIENTO = cargar_dataset_desde_csv(_ruta_csv)

# Si el CSV no se encontró, usar dataset de respaldo embebido (22 intenciones)
if not DATOS_ENTRENAMIENTO:
    DATOS_ENTRENAMIENTO = [
        # saludo
        ("Hola, buenas tardes", "saludo"),
        ("Buenos días, ¿me pueden ayudar?", "saludo"),
        ("Hola!", "saludo"),
        ("buen dia", "saludo"),
        ("buenas noches", "saludo"),
        ("hey hola", "saludo"),
        # despedida
        ("hasta luego", "despedida"),
        ("adiós", "despedida"),
        ("chao", "despedida"),
        ("nos vemos", "despedida"),
        ("bye", "despedida"),
        ("hasta mañana", "despedida"),
        # agradecimiento
        ("muchas gracias", "agradecimiento"),
        ("gracias por la info", "agradecimiento"),
        ("mil gracias", "agradecimiento"),
        ("gracias", "agradecimiento"),
        ("muy amable gracias", "agradecimiento"),
        ("gracias por tu ayuda", "agradecimiento"),
        # ayuda
        ("¿qué puedes hacer?", "ayuda"),
        ("¿en qué me puedes ayudar?", "ayuda"),
        ("necesito ayuda", "ayuda"),
        ("¿qué puedo preguntarte?", "ayuda"),
        ("opciones", "ayuda"),
        ("info", "ayuda"),
        # catalogo
        ("¿qué productos manejan?", "catalogo"),
        ("¿qué venden?", "catalogo"),
        ("catálogo de productos", "catalogo"),
        ("quesos que tienen", "catalogo"),
        ("que tipo de cremas manejan", "catalogo"),
        ("manejan mozzarella", "catalogo"),
        # precio
        ("¿cuánto cuesta el queso crema?", "precio"),
        ("precio de la mantequilla", "precio"),
        ("¿cuánto vale?", "precio"),
        ("dime el precio", "precio"),
        ("¿cuánto cuesta?", "precio"),
        ("precio del mix 70-30", "precio"),
        # precio_por_kg
        ("precio por kilo", "precio_por_kg"),
        ("a como el kilo", "precio_por_kg"),
        ("cuanto el kg de mozzarella", "precio_por_kg"),
        ("precio kilo de queso", "precio_por_kg"),
        ("a cuanto el kilo", "precio_por_kg"),
        ("cuanto el kilo del pizzero", "precio_por_kg"),
        # info_producto
        ("¿para qué sirve la crema?", "info_producto"),
        ("información del producto", "info_producto"),
        ("¿de qué está hecho?", "info_producto"),
        ("descripción del producto", "info_producto"),
        ("que es el mix 70 30", "info_producto"),
        ("para que se usa el pizzero", "info_producto"),
        # hacer_pedido
        ("quiero hacer un pedido", "hacer_pedido"),
        ("quiero pedir 2 cubetas de crema", "hacer_pedido"),
        ("necesito ordenar", "hacer_pedido"),
        ("quiero 4 bloques de mantequilla", "hacer_pedido"),
        ("manda 5 kilos de mozzarella", "hacer_pedido"),
        ("pedir queso para mi restaurante", "hacer_pedido"),
        # ver_pedido
        ("ver pedido", "ver_pedido"),
        ("¿qué llevo?", "ver_pedido"),
        ("muéstrame mi pedido", "ver_pedido"),
        ("resumen del pedido", "ver_pedido"),
        ("mi pedido actual", "ver_pedido"),
        ("detalle del pedido", "ver_pedido"),
        # confirmar_pedido
        ("si", "confirmar_pedido"),
        ("sip", "confirmar_pedido"),
        ("claro", "confirmar_pedido"),
        ("confirmar pedido", "confirmar_pedido"),
        ("si dale", "confirmar_pedido"),
        ("orale si", "confirmar_pedido"),
        # cancelar_pedido
        ("cancelar pedido", "cancelar_pedido"),
        ("no gracias", "cancelar_pedido"),
        ("no", "cancelar_pedido"),
        ("mejor cancela", "cancelar_pedido"),
        ("nel", "cancelar_pedido"),
        ("nop", "cancelar_pedido"),
        # entrega
        ("¿hacen entregas?", "entrega"),
        ("¿tienen servicio a domicilio?", "entrega"),
        ("¿cuánto tarda la entrega?", "entrega"),
        ("¿llegan a Puebla?", "entrega"),
        ("zona de distribución", "entrega"),
        ("cuando llega mi pedido", "entrega"),
        # cobertura_zona
        ("llegan a celaya", "cobertura_zona"),
        ("tienen ruta a leon", "cobertura_zona"),
        ("cubren puebla", "cobertura_zona"),
        ("tienen cobertura en hidalgo", "cobertura_zona"),
        ("hasta donde distribuyen", "cobertura_zona"),
        ("que estados cubren", "cobertura_zona"),
        # frecuencia_entrega
        ("cuando tienen ruta", "frecuencia_entrega"),
        ("cada cuanto pasan", "frecuencia_entrega"),
        ("que dias entregan", "frecuencia_entrega"),
        ("tienen ruta fija", "frecuencia_entrega"),
        ("cada cuantos dias van", "frecuencia_entrega"),
        ("cuando es la ruta para queretaro", "frecuencia_entrega"),
        # conservacion
        ("¿cómo debo conservar?", "conservacion"),
        ("temperatura de refrigeración", "conservacion"),
        ("¿cuánto dura en el refrigerador?", "conservacion"),
        ("¿se puede congelar?", "conservacion"),
        ("vida útil del producto", "conservacion"),
        ("condiciones de almacenamiento", "conservacion"),
        # pago_factura
        ("¿aceptan transferencia?", "pago_factura"),
        ("¿me pueden dar factura?", "pago_factura"),
        ("¿cómo puedo pagar?", "pago_factura"),
        ("métodos de pago", "pago_factura"),
        ("necesito factura", "pago_factura"),
        ("manejan credito", "pago_factura"),
        # asesor
        ("quiero hablar con un asesor", "asesor"),
        ("asesor", "asesor"),
        ("vendedor", "asesor"),
        ("hablar con un humano", "asesor"),
        ("me comunicas con alguien", "asesor"),
        ("hay alguien disponible", "asesor"),
        # muestra
        ("quiero muestra", "muestra"),
        ("pueden mandarme muestra", "muestra"),
        ("quiero probar antes de pedir", "muestra"),
        ("muestra del queso pizzero", "muestra"),
        ("me mandan muestra del mix", "muestra"),
        ("quiero probar sus quesos", "muestra"),
        # promocion
        ("tienen promociones", "promocion"),
        ("hay descuentos", "promocion"),
        ("alguna oferta", "promocion"),
        ("promociones vigentes", "promocion"),
        ("hay algo en descuento", "promocion"),
        ("tienen algun descuento", "promocion"),
        # consumo_mayor
        ("soy panadería y ocupo bastante", "consumo_mayor"),
        ("tengo restaurante", "consumo_mayor"),
        ("compro para surtir mi tienda", "consumo_mayor"),
        ("somos empresa y necesitamos mayoreo", "consumo_mayor"),
        ("distribuyo lácteos", "consumo_mayor"),
        ("tengo pizzeria y compro mucho", "consumo_mayor"),
        # producto_no_disponible
        ("tienen requesón", "producto_no_disponible"),
        ("manejan queso azul", "producto_no_disponible"),
        ("venden crema agria", "producto_no_disponible"),
        ("tienen queso suizo", "producto_no_disponible"),
        ("manejan queso cheddar", "producto_no_disponible"),
        ("tienen doble crema de vaca", "producto_no_disponible"),
    ]
    print(f"[Dataset] Usando dataset de respaldo: {len(DATOS_ENTRENAMIENTO)} ejemplos")

# Separar textos y etiquetas
TEXTOS = [d[0] for d in DATOS_ENTRENAMIENTO]
ETIQUETAS = [d[1] for d in DATOS_ENTRENAMIENTO]

CLASES = sorted(set(ETIQUETAS))
print(f"[Dataset] Total de ejemplos: {len(TEXTOS)}")
print(f"[Dataset] Clases ({len(CLASES)}): {CLASES}")
print("[Dataset] Distribución por clase:")
from collections import Counter
dist = Counter(ETIQUETAS)
for c in CLASES:
    print(f"  {c:20s}: {dist[c]:3d} ejemplos")


# =============================================================================
# PUNTO 4 — REPRESENTACIÓN DE TEXTO CON TF-IDF
# =============================================================================
# TF-IDF (Term Frequency - Inverse Document Frequency) le da más peso a las
# palabras que son específicas de un mensaje y menos peso a las que aparecen
# en todos los mensajes. Es como destacar las palabras "raras" que realmente
# identifican una intención.
#
# Parámetros clave que elegí:
#   ngram_range=(1,2) → considera palabras sueltas Y pares de palabras.
#                        "hacer pedido" juntas dicen más que "hacer" sola.
#   sublinear_tf=True → aplica log a la frecuencia para no castigar textos
#                        cortos (la mayoría de los mensajes de chat son cortos)
#   min_df=1          → incluye términos aunque aparezcan sólo 1 vez
#                        (con dataset pequeño no podemos darnos el lujo de excluir)
#
# TF-IDF vs BoW: en BoW simple 'quiero' tiene el mismo peso en 'quiero pedir'
# y en 'quiero información'. TF-IDF penaliza palabras frecuentes en muchos docs
# (IDF bajo) y premia las específicas de cada clase. Ejemplo: 'cubetas' solo
# aparece en hacer_pedido → IDF alto → más discriminativo. 'quiero' aparece en
# 10 clases → IDF bajo → peso reducido. Esto mejora la separación de intenciones.

TFIDF_PARAMS = dict(
    preprocessor=preprocesar_texto,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=1,
    max_features=5000,
)

# Vista previa del vocabulario
_vectorizer_preview = TfidfVectorizer(**TFIDF_PARAMS)
_X_preview = _vectorizer_preview.fit_transform(TEXTOS)
vocab = _vectorizer_preview.get_feature_names_out()
print(f"\n[TF-IDF] Vocabulario generado: {len(vocab)} n-gramas")
print(f"[TF-IDF] Dimensión de la matriz: {_X_preview.shape}")
print(f"[TF-IDF] Primeros 20 términos: {list(vocab[:20])}")

# Función auxiliar para visualizar términos más importantes por clase
def visualizar_top_terminos(n_top: int = 10):
    """
    Muestra los n_top términos con mayor peso TF-IDF promedio por intención.
    Útil para entender qué palabras "definen" cada clase.

    Muestra los n_top términos con mayor peso TF-IDF promedio por intención.
    Útil para verificar que el pipeline capture bien las señales de cada clase.
    Por ejemplo, para 'hacer_pedido' deberían aparecer 'pedir', 'ped cubeta';
    para 'precio' deberían dominar 'cuesta', 'vale'. Si aparecen términos
    inesperados puede indicar contaminación o solapamiento entre clases.
    """
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X = vec.fit_transform(TEXTOS).toarray()
    nombres = vec.get_feature_names_out()

    n_clases = len(CLASES)
    n_cols = 4
    n_rows = -(-n_clases // n_cols)   # ceil division sin importar math
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 4))
    axes = axes.flatten()

    for i, clase in enumerate(CLASES):
        indices = [j for j, e in enumerate(ETIQUETAS) if e == clase]
        pesos = X[indices].mean(axis=0)
        top_idx = pesos.argsort()[-n_top:][::-1]
        top_terminos = [nombres[k] for k in top_idx]
        top_pesos = [pesos[k] for k in top_idx]

        axes[i].barh(top_terminos[::-1], top_pesos[::-1], color="#2196F3")
        axes[i].set_title(f"Intención: {clase}", fontsize=9, fontweight="bold")
        axes[i].tick_params(axis="y", labelsize=7)

    plt.suptitle("Términos TF-IDF más representativos por intención",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig("tfidf_top_terminos.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("[TF-IDF] Gráfica guardada como tfidf_top_terminos.png")


# =============================================================================
# PUNTO 5 — CLASIFICADOR DE INTENCIONES (LinearSVC + Calibración)
# =============================================================================
# Elegí LinearSVC (Support Vector Classifier lineal) porque funciona muy bien
# con datos textuales de alta dimensionalidad, que es exactamente lo que produce
# TF-IDF. Lo envuelvo en CalibratedClassifierCV para obtener probabilidades,
# que son útiles para decidir si el bot está "seguro" de su predicción o si
# debe pedir aclaración al usuario.
#
# LinearSVC vs Naive Bayes: ambos funcionan bien con texto, pero con perfiles
# distintos. Naive Bayes asume independencia entre características — en texto
# no siempre se cumple: 'hacer' y 'pedido' están correlacionadas. SVM maximiza
# el margen de separación sin esa suposición, siendo más robusto con vocabulario
# especializado. Trade-off: SVM es más lento de entrenar pero más preciso con
# 22 clases y bigramas. Con ~535 ejemplos ambos convergen rápido.

def construir_pipeline_svm() -> Pipeline:
    """Retorna un pipeline de sklearn: TF-IDF → LinearSVC calibrado con pesos balanceados."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",  CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=3000, dual="auto", class_weight="balanced"),
            cv=3
        )),
    ])


# ---------------------------------------------------------------------------
# Validación cruzada estratificada (5-fold)
# ---------------------------------------------------------------------------
# Con sólo ~170 ejemplos, una división fija train/test puede darnos resultados
# con mucha varianza. Usar 5-fold cross-validation es más confiable: en cada
# "fold" entrenamos con el 80% y evaluamos con el 20%, rotando los particiones.
#
# 'Estratificado' significa que cada fold mantiene la misma proporción de clases
# que el dataset completo. Sin estratificación, podría ocurrir que un fold de
# prueba tenga 0 ejemplos de 'cancelar_pedido' y el modelo jamás aprenda a
# evaluar esa clase. Con clases donde una tiene 12 y otra 10 ejemplos, cada fold
# debe mantener esa proporción 12:10, no concentrar todos los de una clase en uno.

def evaluar_con_crossval(n_splits: int = 5) -> dict:
    """
    Realiza validación cruzada estratificada y reporta métricas agregadas.
    Retorna un dict con las métricas promedio y desviación estándar.
    """
    pipeline = construir_pipeline_svm()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    metricas = cross_validate(
        pipeline, TEXTOS, ETIQUETAS,
        cv=skf,
        scoring=["accuracy", "f1_macro", "f1_weighted"],
        return_train_score=True,
    )

    print(f"\n{'='*60}")
    print(f" Validación cruzada estratificada ({n_splits}-Fold)")
    print(f"{'='*60}")
    for m in ["accuracy", "f1_macro", "f1_weighted"]:
        val_scores = metricas[f"test_{m}"]
        print(f"  {m:20s}: {val_scores.mean():.4f} ± {val_scores.std():.4f}")
    print(f"{'='*60}\n")

    return metricas


# ---------------------------------------------------------------------------
# Entrenamiento final y evaluación completa
# ---------------------------------------------------------------------------
def entrenar_y_evaluar(test_size: float = 0.15, random_state: int = 42):
    """
    Entrena el pipeline en 80% de los datos y evalúa en el 20% restante.
    Muestra reporte de clasificación completo y matriz de confusión.

    Retorna: (pipeline_entrenado, X_test, y_test, y_pred)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        TEXTOS, ETIQUETAS,
        test_size=test_size,
        random_state=random_state,
        stratify=ETIQUETAS,
    )

    pipeline = construir_pipeline_svm()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(f"\n{'='*60}")
    print(f" Reporte de Clasificación — Conjunto de Prueba")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=CLASES,
                                 zero_division=0))

    acc = accuracy_score(y_test, y_pred)
    f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1 Macro  : {f1_m:.4f}")
    print(f"  F1 Weighted: {f1_w:.4f}")
    print(f"{'='*60}\n")

    # Matriz de confusión
    _graficar_confusion(y_test, y_pred, titulo="Matriz de Confusión — Texto (SVM)")

    return pipeline, X_test, y_test, y_pred


def _graficar_confusion(y_true, y_pred, titulo: str = "Matriz de Confusión",
                         nombre_archivo: str = "matriz_confusion_texto.png",
                         labels: list = None):
    """Genera y guarda la matriz de confusión normalizada."""
    labels = labels if labels is not None else CLASES
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASES, yticklabels=CLASES,
                linewidths=0.5, ax=ax)
    ax.set_title(titulo, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicción", fontsize=12)
    ax.set_ylabel("Real", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(nombre_archivo, dpi=130, bbox_inches="tight")
    plt.show()
    print(f"[Evaluación] Matriz de confusión guardada como {nombre_archivo}")


def predecir_intencion(texto: str, pipeline: Pipeline,
                        umbral_confianza: float = 0.4) -> tuple:
    """
    Predice la intención de un texto dado y retorna (intención, confianza).
    Si la confianza es menor al umbral efectivo, retorna (None, confianza)
    para que el bot pueda responder con un mensaje de aclaración.

    Umbral adaptivo (novedad vs Avance 1):
    - Mensajes de 1-2 palabras (ej. "si", "asesor", "vendedor") reciben umbral
      0.25 porque TF-IDF penaliza estadísticamente los documentos de un solo
      token: la probabilidad máxima raramente supera 0.3 aunque el modelo
      prediga correctamente. Con umbral fijo de 0.4, "si" obtuvo 14%, "asesor"
      26% — ambos correctos pero rechazados.
    - Mensajes de 3+ palabras mantienen el umbral_confianza estándar (0.4),
      donde la señal léxica es suficiente para discriminar bien.

    En producción analizaría la curva precision-recall para ajustar ambos
    umbrales por clase — 'hacer_pedido' merece umbral más alto (0.5-0.6) para
    evitar pedidos erróneos; 'saludo' puede ser más permisivo.
    """
    probs = pipeline.predict_proba([texto])[0]
    clases_pipeline = pipeline.classes_
    idx_max = np.argmax(probs)
    intencion = clases_pipeline[idx_max]
    confianza = probs[idx_max]

    # Umbral adaptivo: mensajes cortos (≤2 palabras) usan umbral más tolerante
    umbral_efectivo = 0.25 if len(texto.split()) <= 2 else umbral_confianza

    if confianza < umbral_efectivo:
        return None, confianza
    return intencion, confianza


# =============================================================================
# PUNTO 6 — PREPARACIÓN DE IMÁGENES
# =============================================================================
# Para el clasificador visual usamos tres categorías de productos:
#   - crema      → 2 imágenes
#   - mantequilla → 4 imágenes
#   - queso      → ~17 imágenes
#
# La distribución es bastante desbalanceada (queso domina). En producción
# esto requeriría aplicar class_weight="balanced" o técnicas de oversampling.
# Para este ejercicio académico, el Data Augmentation nos ayuda parcialmente.
#
# Con solo 22 imágenes (2 crema, 4 mantequilla, 17 queso), entrenar una CNN
# desde cero es completamente inviable. Una CNN típica tiene millones de parámetros
# y necesita miles de imágenes por clase para generalizarse. Transfer Learning
# reutiliza ResNet50 entrenada en ImageNet (1.2M imágenes) como extractor de
# características: las primeras capas ya aprendieron bordes, texturas y formas.
# Solo entrenamos la cabeza (~263K parámetros) con nuestros datos limitados.

# Mapeo de códigos de producto a categorías
MAPA_PRODUCTO_CATEGORIA = {
    # crema
    "P005": "crema", "P020": "crema",
    # mantequilla
    "P002": "mantequilla", "P003": "mantequilla",
    "P019": "mantequilla", "Familia anchor": "mantequilla",
    # queso
    "P001": "queso", "P006": "queso", "P008": "queso",
    "P009": "queso", "P010": "queso", "P011": "queso",
    "P013": "queso", "P014": "queso", "P016": "queso",
    "P021": "queso", "P023": "queso", "P028": "queso",
    "P046": "queso", "P050": "queso", "P053": "queso",
    "P064": "queso", "P082": "queso",
}


def preparar_directorios_imagenes(ruta_imagenes_origen: str,
                                   ruta_dataset: str = "dataset_imagenes",
                                   val_fraction: float = 0.2) -> dict:
    """
    Organiza las imágenes en la estructura que espera ImageDataGenerator:
        dataset_imagenes/
            train/
                crema/
                mantequilla/
                queso/
            val/
                crema/
                mantequilla/
                queso/

    Parámetros:
        ruta_imagenes_origen: carpeta donde están los PNG originales
        ruta_dataset:         carpeta destino con la estructura de splits
        val_fraction:         fracción de imágenes para validación (default 20%)

    Retorna un dict con las rutas de train y val.
    """
    import shutil
    import random

    categorias = ["crema", "mantequilla", "queso"]
    for split in ["train", "val"]:
        for cat in categorias:
            os.makedirs(os.path.join(ruta_dataset, split, cat), exist_ok=True)

    conteo = {c: 0 for c in categorias}
    for nombre_archivo, categoria in MAPA_PRODUCTO_CATEGORIA.items():
        # Buscar la imagen (puede tener sufijos como _1_litro)
        for archivo in os.listdir(ruta_imagenes_origen):
            if archivo.startswith(nombre_archivo) and archivo.lower().endswith((".png", ".jpg", ".jpeg")):
                origen = os.path.join(ruta_imagenes_origen, archivo)
                split = "val" if random.random() < val_fraction else "train"
                destino = os.path.join(ruta_dataset, split, categoria, archivo)
                shutil.copy2(origen, destino)
                conteo[categoria] += 1
                break

    print(f"\n[Imágenes] Dataset organizado en '{ruta_dataset}':")
    for cat in categorias:
        print(f"  {cat:12s}: {conteo[cat]} imágenes totales")

    return {
        "train": os.path.join(ruta_dataset, "train"),
        "val":   os.path.join(ruta_dataset, "val"),
    }


# =============================================================================
# PUNTO 7 — CLASIFICADOR DE IMÁGENES (ResNet50 + Transfer Learning)
# =============================================================================
# Transfer Learning es la técnica de reutilizar una red neuronal pre-entrenada
# en un dataset grande (ImageNet con 1.2 millones de imágenes) y adaptarla a
# nuestro problema específico. En lugar de entrenar desde cero (lo que
# requeriría miles de imágenes), "congelamos" las capas de ResNet50 que ya
# aprendieron a detectar bordes, texturas y formas, y sólo entrenamos la
# "cabeza" clasificadora que añadimos encima.
#
# Arquitectura:
#   ResNet50 (base, pesos ImageNet, congelada)
#   → GlobalAveragePooling2D (reduce dimensionalidad)
#   → Dense(256, relu)
#   → BatchNormalization
#   → Dropout(0.5)
#   → Dense(3, softmax)   ← 3 clases: crema, mantequilla, queso
#
# Flujo: imagen(224×224×3) → ResNet50 extrae mapas(7×7×2048) → GlobalAvgPool
# reduce a (2048,) promediando espacialmente → Dense(256,relu) aprende
# representación compacta de nuestro dominio → BatchNorm estabiliza activaciones
# → Dropout(0.5) regulariza desactivando neuronas durante entrenamiento →
# Dense(3,softmax) produce probabilidades para [crema, mantequilla, queso].

def construir_modelo_resnet50(num_clases: int = 3,
                               input_shape: tuple = (224, 224, 3)):
    """
    Construye el modelo ResNet50 con cabeza personalizada para clasificación
    de productos lácteos.

    Parámetros:
        num_clases:  número de categorías (default 3: crema, mantequilla, queso)
        input_shape: dimensiones de entrada (default 224×224×3, estándar ResNet)

    Retorna: modelo Keras compilado
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import (GlobalAveragePooling2D, Dense,
                                              BatchNormalization, Dropout)
        from tensorflow.keras.models import Model
        from tensorflow.keras.optimizers import Adam
    except ImportError:
        raise ImportError(
            "TensorFlow no está instalado. Ejecuta: pip install tensorflow"
        )

    # Base pre-entrenada (todos los pesos de ImageNet, sin capa clasificadora)
    base = ResNet50(weights="imagenet", include_top=False,
                    input_shape=input_shape)
    base.trainable = False   # Congela todas las capas base en Fase 1

    # Cabeza clasificadora personalizada
    x = base.output
    x = GlobalAveragePooling2D(name="gap")(x)        # (batch, 2048) → (batch, 2048) promediado
    x = Dense(256, activation="relu", name="fc1")(x)  # Capa densa de representación
    x = BatchNormalization(name="bn1")(x)              # Estabiliza el entrenamiento
    x = Dropout(0.5, name="dropout1")(x)               # Regularización
    salida = Dense(num_clases, activation="softmax",
                   name="prediccion")(x)               # Probabilidad por clase

    modelo = Model(inputs=base.input, outputs=salida, name="MosaicoBotVision")

    modelo.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"\n[ResNet50] Modelo construido:")
    print(f"  Parámetros totales:    {modelo.count_params():,}")
    entrenable = sum(w.numel() for w in modelo.trainable_weights
                     if hasattr(w, "numel")) if False else \
        sum(np.prod(w.shape) for w in modelo.trainable_weights)
    print(f"  Parámetros entrenables: {entrenable:,} (sólo la cabeza)")

    return modelo


def entrenar_modelo_imagen(rutas_dataset: dict,
                            epochs_fase1: int = 15,
                            epochs_fase2: int = 10,
                            batch_size: int = 4) -> tuple:
    """
    Entrena el modelo en dos fases:
      Fase 1: sólo la cabeza (base congelada) — aprendizaje rápido
      Fase 2 (fine-tuning): últimas 30 capas de ResNet50 descongeladas —
              ajuste fino para nuestro dominio

    Parámetros:
        rutas_dataset: dict con claves "train" y "val" (rutas a las carpetas)
        epochs_fase1:  épocas para entrenar sólo la cabeza
        epochs_fase2:  épocas para el fine-tuning
        batch_size:    tamaño del mini-batch (pequeño por el dataset reducido)

    Retorna: (modelo_final, historial_completo)

    Entrenamiento en dos fases para maximizar aprendizaje con datos limitados.

    Fase 1 (base congelada): Solo la cabeza nueva aprende. Los pesos de ResNet50
    no se modifican. Con lr=1e-3 la cabeza converge rápido sin destruir las
    representaciones de ImageNet que costaron semanas de GPU entrenar.

    Fase 2 (fine-tuning): Descongelamos las últimas 30 capas con lr=1e-5
    (100× más lento). Permitimos ajuste sutil a características de productos
    lácteos. El riesgo de hacerlo desde el inicio con lr alto: 'catastrophic
    forgetting', donde gradientes altos destruirían los pesos preentrenados.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    except ImportError:
        raise ImportError("TensorFlow requerido para entrenamiento de imágenes")

    IMG_SIZE = (224, 224)

    # Data Augmentation — vital para compensar el pequeño tamaño del dataset
    # Con sólo 2 imágenes de crema, el modelo necesita ver variaciones
    # artificiales para no sobre-ajustarse.
    gen_entrenamiento = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    gen_validacion = ImageDataGenerator(rescale=1.0 / 255)   # Sin augmentación

    flujo_train = gen_entrenamiento.flow_from_directory(
        rutas_dataset["train"],
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
    )
    flujo_val = gen_validacion.flow_from_directory(
        rutas_dataset["val"],
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    print(f"\n[Imágenes] Clases detectadas: {flujo_train.class_indices}")

    modelo = construir_modelo_resnet50(num_clases=len(flujo_train.class_indices))

    callbacks_fase1 = [
        EarlyStopping(monitor="val_accuracy", patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1),
    ]

    # ---- Fase 1: sólo la cabeza ----
    print(f"\n--- FASE 1: Entrenando cabeza ({epochs_fase1} épocas máx.) ---")
    h1 = modelo.fit(
        flujo_train,
        epochs=epochs_fase1,
        validation_data=flujo_val,
        callbacks=callbacks_fase1,
        verbose=1,
    )

    # ---- Fase 2: fine-tuning de últimas 30 capas ----
    # Descongelamos las últimas capas de ResNet50 con un LR mucho más bajo
    # para ajustar sutilmente las representaciones aprendidas en ImageNet
    # a nuestros productos específicos.
    print(f"\n--- FASE 2: Fine-tuning ({epochs_fase2} épocas máx.) ---")
    for layer in modelo.layers[-30:]:
        layer.trainable = True

    from tensorflow.keras.optimizers import Adam
    modelo.compile(
        optimizer=Adam(learning_rate=1e-5),   # 100× más lento que Fase 1
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_fase2 = [
        EarlyStopping(monitor="val_accuracy", patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, min_lr=1e-7, verbose=1),
    ]

    h2 = modelo.fit(
        flujo_train,
        epochs=epochs_fase2,
        validation_data=flujo_val,
        callbacks=callbacks_fase2,
        verbose=1,
    )

    # Combinamos historiales para graficar
    historial_completo = {
        "accuracy":     h1.history["accuracy"] + h2.history["accuracy"],
        "val_accuracy": h1.history["val_accuracy"] + h2.history["val_accuracy"],
        "loss":         h1.history["loss"] + h2.history["loss"],
        "val_loss":     h1.history["val_loss"] + h2.history["val_loss"],
        "fase1_epochs": len(h1.history["accuracy"]),
    }

    _graficar_historial(historial_completo)
    return modelo, historial_completo


def _graficar_historial(historial: dict,
                         nombre_archivo: str = "historial_entrenamiento.png"):
    """Grafica accuracy y loss de entrenamiento y validación."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(historial["accuracy"]) + 1)
    sep = historial["fase1_epochs"]   # línea divisoria Fase 1 / Fase 2

    for ax, metrica, titulo in [
        (axes[0], "accuracy", "Accuracy por época"),
        (axes[1], "loss",     "Loss por época"),
    ]:
        ax.plot(ep, historial[metrica],     label="Entrenamiento", marker="o", ms=4)
        ax.plot(ep, historial[f"val_{metrica}"], label="Validación", marker="s", ms=4)
        ax.axvline(sep, color="gray", linestyle="--", alpha=0.7, label="Fase 2")
        ax.set_title(titulo, fontweight="bold")
        ax.set_xlabel("Época")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("Historial de Entrenamiento — ResNet50", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(nombre_archivo, dpi=130, bbox_inches="tight")
    plt.show()
    print(f"[ResNet50] Historial guardado como {nombre_archivo}")


# =============================================================================
# PUNTO 8 — EVALUACIÓN DEL MODELO VISUAL
# =============================================================================

def evaluar_modelo_imagen(modelo, rutas_dataset: dict) -> dict:
    """Extrae métricas de validación del modelo visual de forma segura."""
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        raise ImportError("TensorFlow requerido")

    gen_val = ImageDataGenerator(rescale=1.0 / 255)
    flujo_val = gen_val.flow_from_directory(
        rutas_dataset["val"],
        target_size=(224, 224),
        batch_size=1,
        class_mode="categorical",
        shuffle=False,
    )

    # Obtenemos las clases que realmente aparecieron en validación
    indices_presentes = np.unique(flujo_val.classes)
    nombres_clases_todas = list(flujo_val.class_indices.keys())
    nombres_clases_presentes = [nombres_clases_todas[i] for i in indices_presentes]

    y_true_onehot = flujo_val.labels
    y_pred_probs = modelo.predict(flujo_val, verbose=0)
    y_pred_idx = np.argmax(y_pred_probs, axis=1)

    y_true_labels = [nombres_clases_todas[i] for i in y_true_onehot]
    y_pred_labels = [nombres_clases_todas[i] for i in y_pred_idx]

    print(f"\n{'='*60}")
    print(f" Evaluación Visual — Conjunto de Validación")
    print(f"{'='*60}")
    print(classification_report(y_true_labels, y_pred_labels,
                                 labels=nombres_clases_presentes,
                                 target_names=nombres_clases_presentes, 
                                 zero_division=0))

    _graficar_confusion(y_true_labels, y_pred_labels,
                         titulo="Matriz de Confusión — Imagen (ResNet50)",
                         nombre_archivo="matriz_confusion_imagen.png",
                         labels=nombres_clases_todas)

    return {
        "y_true": y_true_labels,
        "y_pred": y_pred_labels,
        "clases": nombres_clases_todas,
    }


def predecir_imagen(ruta_imagen: str, modelo,
                     nombres_clases: list,
                     umbral_confianza: float = 0.5) -> tuple:
    """
    Predice la categoría de producto a partir de una imagen.

    Retorna: (categoria, confianza)
    """
    try:
        from tensorflow.keras.preprocessing import image as keras_image
        import tensorflow as tf
    except ImportError:
        raise ImportError("TensorFlow requerido")

    img = keras_image.load_img(ruta_imagen, target_size=(224, 224))
    x = keras_image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    probs = modelo.predict(x, verbose=0)[0]
    idx = np.argmax(probs)
    categoria = nombres_clases[idx]
    confianza = float(probs[idx])

    if confianza < umbral_confianza:
        return None, confianza
    return categoria, confianza

# --- NUEVO CÓDIGO A INSERTAR AQUÍ ---
from fpdf import FPDF
import pandas as pd
import datetime

def generar_pdf_catalogo(ruta_csv: str, ruta_pdf: str = "Catalogo_Casa_Mosaico.pdf"):
    """Genera un PDF profesional leyendo los datos del CSV actualizados."""
    try:
        df = pd.read_csv(ruta_csv)
    except FileNotFoundError:
        return None

    # Inicializar PDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # Colores corporativos (Azul oscuro para encabezados)
    pdf.set_fill_color(33, 64, 114) 
    pdf.set_text_color(255, 255, 255)
    
    # Título Principal
    pdf.set_font("Arial", 'B', 18)
    pdf.cell(0, 15, "Catálogo de Productos - Casa Mosaico", ln=True, align='C', fill=True)
    pdf.ln(5)
    
    # Subtítulo (Fecha de actualización)
    pdf.set_text_color(100, 100, 100)
    pdf.set_font("Arial", 'I', 10)
    fecha_hoy = datetime.datetime.now().strftime("%d/%m/%Y")
    pdf.cell(0, 10, f"Catálogo B2B - Actualizado al: {fecha_hoy}", ln=True, align='R')
    pdf.ln(5)
    
    # Agrupar por Categorías
    if "Categoria" in df.columns or "Categoría" in df.columns:
        col_cat = "Categoria" if "Categoria" in df.columns else "Categoría"
        categorias = df[col_cat].unique()
    else:
        categorias = ["Catálogo General"]
        df["Categoria"] = "Catálogo General"
        col_cat = "Categoria"

    for cat in categorias:
        # Encabezado de Categoría
        pdf.set_font("Arial", 'B', 14)
        pdf.set_text_color(33, 64, 114)
        pdf.cell(0, 10, str(cat).upper(), ln=True, border='B')
        pdf.ln(3)
        
        # Filtrar productos de esta categoría
        prod_cat = df[df[col_cat] == cat]
        
        for _, row in prod_cat.iterrows():
            nombre = str(row.get("Producto", row.get("Nombre", "")))
            sku = str(row.get("SKU", ""))
            precio = row.get("Precio_MXN", row.get("Precio", "Cotizar"))
            marca = str(row.get("Marca", ""))
            unidad = str(row.get("Unidad", "pza"))
            
            precio_str = f"${float(precio):.2f} MXN / {unidad}" if isinstance(precio, (int, float)) else str(precio)
            
            # Fila de Producto (SKU + Nombre)
            pdf.set_font("Arial", 'B', 11)
            pdf.set_text_color(0, 0, 0)
            txt_producto = f"[{sku}] {nombre} ({marca})"
            pdf.cell(130, 8, txt_producto[:60]) # Truncar si es muy largo
            
            # Fila de Producto (Precio alineado a la derecha)
            pdf.set_font("Arial", '', 11)
            pdf.set_text_color(50, 150, 50) # Verde para precios
            pdf.cell(60, 8, precio_str, ln=True, align='R')
            
        pdf.ln(8) # Espacio entre categorías
        
    pdf.output(ruta_pdf)
    return ruta_pdf

# =============================================================================
# PUNTO 9 — INTEGRACIÓN: MosaicoBotV2
# =============================================================================
# MosaicoBotV2 combina el clasificador de texto (SVM) con el de imagen
# (ResNet50) en una sola interfaz. Cuando el usuario manda texto, usamos SVM.
# Cuando manda una imagen, usamos ResNet50 para identificar el producto y
# luego continuamos la conversación de forma natural.
#
# La integración texto + imagen habilita flujos conversacionales que reflejan
# cómo los clientes realmente se comunican en WhatsApp: a veces escriben el
# nombre del producto, a veces mandan una foto. Casos de uso exclusivos:
# 1. Cliente nuevo sin saber el nombre del producto → manda foto → el bot
#    identifica 'mantequilla' y continúa el flujo de pedido.
# 2. Control de calidad: cliente reporta defecto con foto → el bot identifica
#    el producto antes de escalar al asesor humano.

class MosaicoBotV2:
    """
    Versión 2 de MosaicoBot: combina clasificación de texto (ML) con
    clasificación de imagen (Transfer Learning).

    Atributos:
        pipeline_texto:   Pipeline sklearn entrenado (TF-IDF + LinearSVC)
        modelo_imagen:    Modelo Keras ResNet50 entrenado
        nombres_clases:   Lista de categorías de producto
        umbral_texto:     Confianza mínima para aceptar predicción de texto
        umbral_imagen:    Confianza mínima para aceptar predicción de imagen
    """

    # Respuestas por intención — 22 clases del dataset expandido
    # Se eliminó 'estadisticas' (no está en el CSV) y se agregaron
    # 7 nuevas intenciones detectadas en chats reales de WhatsApp.
    RESPUESTAS = {
        "saludo":       "¡Hola! Bienvenido a Casa Mosaico. ¿En qué te puedo ayudar?",
        "despedida":    "¡Hasta luego! Fue un placer atenderte.",
        "agradecimiento": "Con gusto, ¡para eso estamos!",
        "ayuda": ("Puedo ayudarte con: catálogo de productos, precios, "
                  "pedidos, entregas, conservación y más."),
        "ver_pedido":        "Mostrando tu pedido actual...",
        "confirmar_pedido":  "Pedido confirmado. Te enviamos el resumen.",
        "cancelar_pedido":   "Pedido cancelado. ¿Puedo ayudarte con algo más?",
        "precio":       "Para darte el precio exacto, dime el producto que te interesa.",
        "catalogo": ("Nuestros productos: Crema para batir (1L y 5kg), "
                     "Crema natural (5kg), Queso crema (cubeta), "
                     "Mantequilla Anchor (5kg), Mix Pizzero y más."),
        "info_producto":  "Con gusto te doy información. ¿Qué producto te interesa?",
        "entrega":        "Realizamos entregas en Querétaro, Guanajuato, Puebla y CDMX.",
        "conservacion":   "Mantén nuestros productos entre 0°C y 4°C. ¿Qué producto?",
        "pago_factura":   "Aceptamos transferencia y efectivo. Sí emitimos facturas.",
        "asesor":         "Te pongo en contacto con un asesor. Un momento por favor.",
        "hacer_pedido":   "Anotando tu pedido. ¿Qué producto y qué cantidad necesitas?",
        # --- 7 nuevas intenciones del análisis de chats reales ---
        "muestra": "Con gusto te mandamos una muestra para que valides la calidad. ¿Qué producto específico te interesa probar?",
        "promocion":             "Tenemos promociones vigentes en productos seleccionados. ¿Te interesa alguno en especial?",
        "precio_por_kg":         "El precio por kilo varía según el producto. ¿Cuál te interesa?",
        "cobertura_zona":        "Cubrimos Querétaro, Guanajuato, Puebla y CDMX. ¿De qué ciudad nos escribes?",
        "consumo_mayor":         "Para pedidos de mayoreo te comunico con un asesor especializado. Un momento.",
        "producto_no_disponible":"Ese producto no está en nuestro catálogo actual. ¿Te puedo ayudar con algo similar?",
        "frecuencia_entrega":    "Nuestras rutas son semanales o quincenales según la zona. ¿De qué ciudad nos escribes?",
        None: "Disculpa, no logré comprender tu mensaje. ¿Deseas ver el *catálogo*, hacer un *pedido*, o prefieres hablar con un *asesor*?",
    }

    # Respuestas cuando se identifica un producto por imagen
    RESPUESTA_IMAGEN = {
        "crema":        "Detecté una imagen de crema. ¿Te interesa la crema para batir o la crema natural?",
        "mantequilla":  "Veo mantequilla en la imagen. ¿Te interesa la Mantequilla Anchor 5kg o la laminada?",
        "queso":        "Identifico queso en la imagen. ¿Qué tipo de queso buscas?",
        None:           "No pude identificar claramente el producto en la imagen.",
    }

    def __init__(self, pipeline_texto=None, modelo_imagen=None,
                 nombres_clases=None, umbral_texto=0.4, umbral_imagen=0.5,
                 catalog_path="lista_precios_casa_mosaico.csv"):
        self.pipeline_texto = pipeline_texto
        self.modelo_imagen = modelo_imagen
        self.nombres_clases = nombres_clases or ["crema", "mantequilla", "queso"]
        self.umbral_texto = umbral_texto
        self.umbral_imagen = umbral_imagen
        self.ultima_intencion = None
        self.ultima_categoria_imagen = None
        
        # --- Máquina de Estados, Memoria y Perfilado ---
        self.estado = None 
        self.sku_en_proceso = None
        self.carrito = {}
        
        self.usuario_perfilado = False # ¿Ya sabemos quién es?
        self.datos_cliente = ""        # Guardará su nombre y negocio
        
        self.catalogo = self._cargar_catalogo(catalog_path)

    def _cargar_catalogo(self, path: str) -> list:
        """Carga la lista de precios desde un CSV externo (lista_precios_casa_mosaico.csv).
        Normaliza los nombres de producto para búsqueda sin acentos ni mayúsculas.
        """
        try:
            df = pd.read_csv(path)
            df["Producto_norm"] = df["Producto"].apply(
                lambda x: _unicodedata.normalize("NFKD", str(x).lower())
                          .encode("ascii", "ignore").decode("ascii")
            )
            print(f"[Catálogo] {len(df)} productos cargados desde '{path}'")
            return df.to_dict(orient="records")
        except FileNotFoundError:
            print(f"[Catálogo] ⚠️  Archivo no encontrado: {path}. El bot continuará sin precios del CSV.")
            return []

    def consultar_precio(self, consulta: str) -> str:
        """Busca un producto tolerando errores de ortografía usando thefuzz."""
        consulta_norm = _unicodedata.normalize("NFKD", consulta.lower()).encode("ascii", "ignore").decode("ascii")
        stopwords = {"cuanto", "cuesta", "precio", "dime", "los", "las", "el", "la", "de", "del", "que", "para", "quiero", "tienes", "productos", "cuales", "son"}
        
        palabras_consulta = [p for p in consulta_norm.split() if p not in stopwords and len(p) > 2]
        if not palabras_consulta:
            return None
            
        consulta_limpia = " ".join(palabras_consulta)
        coincidencias = []
        
        for item in self.catalogo:
            nombre = str(item.get("Producto", item.get("Nombre", "")))
            marca = str(item.get("Marca", ""))
            categoria = str(item.get("Categoria", item.get("Categoría", "")))
            sku = str(item.get("SKU", ""))
            
            texto_busqueda = f"{nombre} {marca} {categoria} {sku}".lower()
            texto_norm = _unicodedata.normalize("NFKD", texto_busqueda).encode("ascii", "ignore").decode("ascii")
            
            # --- BÚSQUEDA DIFUSA ---
            # partial_ratio busca si la frase se parece a alguna parte del nombre del producto (tolera errores)
            score = fuzz.partial_ratio(consulta_limpia, texto_norm)
            
            # Si hay más de un 75% de similitud, lo consideramos un match
            if score > 75:
                coincidencias.append((score, item))
        
        if not coincidencias:
            return None
            
        coincidencias.sort(key=lambda x: x[0], reverse=True)
        # Nos quedamos solo con los mejores resultados (los que estén a menos de 5 puntos del mejor score)
        max_score = coincidencias[0][0]
        resultados = [c[1] for c in coincidencias if max_score - c[0] <= 5]
        
        def formatear_item(item):
            nombre = item.get("Producto", item.get("Nombre", "Producto"))
            marca = item.get("Marca", "Sin marca")
            categoria = item.get("Categoria", item.get("Categoría", "General"))
            sku = item.get("SKU", "N/A")
            precio = item.get("Precio_MXN", item.get("Precio", "Cotizar"))
            unidad = item.get("Unidad", "pza")
            precio_str = f"${precio:.2f} MXN" if isinstance(precio, (int, float)) else str(precio)
            return f"[{sku}] {nombre} ({marca}) | {categoria} — {precio_str} / {unidad}"
        
        if len(resultados) == 1:
            item = resultados[0]
            resp = f"• {formatear_item(item)}"
            return resp
        
        opciones = "\n".join(f"  • {formatear_item(i)}" for i in resultados[:7])
        return f"Encontré estas opciones:\n{opciones}\n\n¿Cuál te interesa?"

    def responder_texto(self, mensaje: str) -> str:
        import re
        import random
        
        if self.pipeline_texto is None:
            return "[Error] Clasificador de texto no inicializado."

        mensaje_upper = mensaje.upper()
        
        # 1. Extracción de Entidades (SKU y Cantidades)
        sku_mencionado = next((str(i.get("SKU", "")).upper() for i in self.catalogo 
                               if str(i.get("SKU", "")) != "" and str(i.get("SKU", "")).upper() in mensaje_upper), None)
        
        match_cant = re.search(r'\b(\d+)\b', mensaje)
        cantidad = int(match_cant.group(1)) if match_cant else None

        # 2. Predicción de IA
        intencion, confianza = predecir_intencion(mensaje, self.pipeline_texto, self.umbral_texto)

        # ==========================================
        # 3. GESTIÓN AVANZADA DE CONTEXTO (MÁQUINA DE ESTADOS)
        # ==========================================
        
        # --- NUEVO (Punto 1): Onboarding Proactivo ---
        if intencion == "saludo" and not self.usuario_perfilado:
            self.estado = "esperando_datos_cliente"
            return "¡Hola! Bienvenido a Casa Mosaico. Para brindarte un mejor servicio B2B, ¿me podrías indicar tu nombre y el giro de tu negocio (ej. Panadería, Restaurante, Distribuidora)?"
            
        if self.estado == "esperando_datos_cliente":
            self.datos_cliente = mensaje # Guardamos su perfil
            self.usuario_perfilado = True
            self.estado = None
            return f"¡Excelente! Ahora sí, ¿en qué te puedo ayudar hoy? Puedes consultar nuestro catálogo, preguntar precios o iniciar un pedido."

        # --- MEJORA: Flujo Persistente de Muestras ---
        if self.estado == "esperando_producto_muestra":
            if "TOD" in mensaje_upper:
                self.estado = None
                return "Para solicitar un kit de muestras completo, te canalizaré con un asesor comercial. Un momento por favor."
            
            respuesta_csv = self.consultar_precio(mensaje)
            if respuesta_csv:
                # Si arroja varias opciones (tiene saltos de línea), esperamos el SKU
                if "\n" in respuesta_csv and "Encontré estas opciones" in respuesta_csv:
                    self.estado = "esperando_sku_muestra"
                    return f"Para enviarte la muestra correcta, {respuesta_csv.lower().replace('encontré estas opciones:', 'encontré estas opciones:').capitalize()}"
                else:
                    self.estado = None
                    return f"✅ Hemos registrado tu solicitud de muestra para:\n{respuesta_csv}\n\nUn asesor se contactará para coordinar el envío."

        if self.estado == "esperando_sku_muestra":
            if sku_mencionado:
                respuesta_csv = self.consultar_precio(sku_mencionado)
                self.estado = None
                return f"✅ ¡Perfecto! Hemos registrado tu solicitud de muestra para:\n{respuesta_csv}\n\nUn asesor se contactará para coordinar el envío."
            else:
                return "Por favor, indícame el código (ej. P002) del producto que deseas de muestra."

        # Rescate A: Modo Post-Venta
        if self.estado == "post_venta":
            if intencion in ["cancelar_pedido", "despedida"] or "NO" in mensaje_upper:
                self.estado = None
                return "¡Gracias a ti! Que tengas un excelente día y éxito en tu negocio. Hasta pronto."
            self.estado = None 

        # Rescate B: Capturando la Dirección y C.P.
        if self.estado == "esperando_datos_envio":
            self.estado = "post_venta" 
            return "✅ ¡Perfecto! Hemos registrado de forma segura tus datos de envío y Código Postal. Un asesor de Casa Mosaico te contactará por este medio para coordinar la ruta.\n\n¿Te puedo ayudar con algo más?"

        # --- MEJORA: Blindaje de Cantidad (Evita falsos positivos de ML al pedir números) ---
        if self.estado == "esperando_cantidad":
            if cantidad:
                intencion = "hacer_pedido"
            elif "NO" in mensaje_upper and "CANCELAR" not in mensaje_upper:
                # Si dice algo como "no sé" o "al pedido que ya tengo" sin un número
                return f"Por favor, indícame con un número cuántas piezas necesitas de {self.sku_en_proceso} para poder agregarlo."

        # Rescate C: Parches de NLU
        if "QUISIERA HACER" in mensaje_upper and "PEDIDO" in mensaje_upper:
            intencion = "hacer_pedido"

        # --- MEJORA: Blindaje de Falso Cancelar ---
        if intencion == "cancelar_pedido" and not self.carrito and self.estado is None:
            # Si el usuario dice "no tienes un pdf" y el modelo cree que es cancelar, pero el carrito está vacío:
            intencion = None # Lo mandamos a la respuesta de "No entendí" en lugar de cancelar la nada.

        # Rescate D: Cuando el bot espera el nombre de un producto para comprar
        if self.estado == "esperando_producto" and not sku_mencionado:
            respuesta_csv = self.consultar_precio(mensaje)
            if respuesta_csv:
                self.estado = "esperando_seleccion_sku"
                return f"Para tu pedido, {respuesta_csv.lower().replace('encontré estas opciones:', 'encontré estas opciones:').capitalize()}"

        # Rescate E: Selección de SKU de una lista
        if self.estado == "esperando_seleccion_sku":
            if sku_mencionado:
                intencion = "hacer_pedido" 
            elif "SI" in mensaje_upper or "ESE" in mensaje_upper:
                if self.sku_en_proceso:
                    sku_mencionado = self.sku_en_proceso
                    intencion = "hacer_pedido"

        # Rescate F: Forzar compra
        if sku_mencionado and ("PEDID" in mensaje_upper or "QUIERO" in mensaje_upper or "AGREG" in mensaje_upper):
            intencion = "hacer_pedido"

        self.ultima_intencion = intencion

        # ==========================================
        # 4. EJECUCIÓN DE RESPUESTAS (WORKFLOW)
        # ==========================================
        
        # (NUEVO PUNTO 3) Iniciar flujo de muestra
        if intencion == "muestra":
            self.estado = "esperando_producto_muestra"
            return self.RESPUESTAS["muestra"]

        # --- FLUJO: HACER PEDIDO ---
        if intencion == "hacer_pedido":
            # Caso 1: Da SKU y Cantidad listos
            if sku_mencionado and cantidad:
                item = next((i for i in self.catalogo if str(i.get("SKU")).upper() == sku_mencionado), {})
                nombre = item.get("Producto", item.get("Nombre", sku_mencionado))
                self.carrito[sku_mencionado] = self.carrito.get(sku_mencionado, 0) + cantidad
                self.estado = None
                self.sku_en_proceso = None
                return f"✅ ¡Listo! Agregué {cantidad} x {nombre} a tu carrito.\n\n¿Necesitas algo más o deseas 'confirmar pedido'?"
            
            # Caso 2: Da SKU pero falta cantidad
            elif sku_mencionado:
                item = next((i for i in self.catalogo if str(i.get("SKU")).upper() == sku_mencionado), {})
                nombre = item.get("Producto", item.get("Nombre", sku_mencionado))
                self.estado = "esperando_cantidad"
                self.sku_en_proceso = sku_mencionado
                return f"Entendido, agregaremos {nombre}. ¿Cuántas piezas/unidades necesitas?"
            
            # Caso 3: Da el número esperado
            elif cantidad and self.estado == "esperando_cantidad" and self.sku_en_proceso:
                sku = self.sku_en_proceso
                item = next((i for i in self.catalogo if str(i.get("SKU")).upper() == sku), {})
                nombre = item.get("Producto", item.get("Nombre", sku))
                self.carrito[sku] = self.carrito.get(sku, 0) + cantidad
                self.estado = None
                self.sku_en_proceso = None
                return f"✅ ¡Listo! Agregué {cantidad} x {nombre} a tu carrito.\n\n¿Necesitas algo más o deseas 'confirmar pedido'?"
            
            # Caso 4: Inicia el flujo desde cero
            else:
                self.estado = "esperando_producto"
                return self.RESPUESTAS["hacer_pedido"]

        # --- FLUJO: VER CARRITO ---
        if intencion == "ver_pedido":
            self.estado = None
            if not self.carrito:
                return "Tu carrito está vacío. ¿Qué producto deseas buscar?"
            resumen = "🛒 Tu carrito actual:\n"
            total = 0
            for sku, cant in self.carrito.items():
                item = next((i for i in self.catalogo if str(i.get("SKU")).upper() == sku), {})
                nombre = item.get("Producto", item.get("Nombre", sku))
                precio = item.get("Precio_MXN", item.get("Precio", 0))
                if isinstance(precio, (int, float)):
                    total += precio * cant
                    resumen += f"  • {cant} x [{sku}] {nombre} (${precio * cant:,.2f})\n"
                else:
                    resumen += f"  • {cant} x [{sku}] {nombre} (Cotizar)\n"
            if total > 0:
                resumen += f"\nTotal estimado: **${total:,.2f} MXN**"
            return resumen
            
        # --- FLUJO: CONFIRMAR Y PEDIR DIRECCIÓN / C.P. ---
        if intencion == "confirmar_pedido":
            if not self.carrito:
                self.estado = None
                return "Tu pedido está vacío. No hay nada que confirmar."
            
            folio = f"CM-{random.randint(1000, 9999)}"
            resumen = f"✅ **Pedido Confirmado (Folio: {folio})**\n\nResumen de tu compra:\n"
            total = 0
            for sku, cant in self.carrito.items():
                item = next((i for i in self.catalogo if str(i.get("SKU")).upper() == sku), {})
                nombre = item.get("Producto", item.get("Nombre", sku))
                precio = item.get("Precio_MXN", item.get("Precio", 0))
                if isinstance(precio, (int, float)):
                    total += precio * cant
                    resumen += f"  • {cant} x [{sku}] {nombre} (${precio * cant:,.2f})\n"
                else:
                    resumen += f"  • {cant} x [{sku}] {nombre} (Cotizar)\n"
            if total > 0:
                resumen += f"\nTotal estimado: **${total:,.2f} MXN**\n"
            
            # Aquí añadimos explícitamente la solicitud del C.P.
            resumen += "\n👉 **Para coordinar la entrega, por favor escríbeme: Tu nombre, el de tu negocio, dirección de envío y C.P. (Código Postal).**"
            
            self.carrito = {} 
            self.estado = "esperando_datos_envio" 
            return resumen

        # --- FLUJO: ENVIAR CATÁLOGO PDF ---
        if intencion == "catalogo_pdf":
            self.estado = None
            # Asegúrate de que el nombre del CSV coincida con el que estás usando
            ruta_pdf = generar_pdf_catalogo("lista_precios_casa_mosaico.csv", "Catalogo_Casa_Mosaico.pdf")
            
            if ruta_pdf:
                return f"✅ ¡Claro que sí! He generado el catálogo B2B más actualizado para ti con todos los precios vigentes.\n\n📄 Archivo listo para descarga/envío: [ {ruta_pdf} ]\n\n¿En qué más te puedo apoyar?"
            else:
                return "Disculpa, hubo un problema al generar el PDF en este momento. ¿Te gustaría que te busque los precios por aquí en el chat?"

        # --- FLUJO: BÚSQUEDA Y CONSULTAS ---
        if intencion in ["precio", "info_producto", "catalogo"] or sku_mencionado:
            self.estado = "esperando_seleccion_sku" # Guardamos el estado por si elige uno para comprar
            respuesta_csv = self.consultar_precio(mensaje)
            if respuesta_csv:
                # Guardamos el último sku mostrado por si el cliente dice "sí quiero ese"
                if sku_mencionado:
                    self.sku_en_proceso = sku_mencionado
                return f"{respuesta_csv}"
            elif intencion == "precio":
                return f"{self.RESPUESTAS['producto_no_disponible']}"

        # --- RESPUESTAS POR DEFECTO Y CATÁLOGO DINÁMICO ---
        self.estado = None
        
        if intencion == "catalogo" and not respuesta_csv:
            # Extraer categorías únicas directamente del archivo CSV en tiempo real
            categorias_unicas = sorted(list(set([str(item.get("Categoria", item.get("Categoría", "Otros"))) for item in self.catalogo])))
            lista_categorias = "\n  • ".join(categorias_unicas)
            respuesta = f"Contamos con un catálogo amplio enfocado a B2B, organizado en estas categorías:\n  • {lista_categorias}\n\n¿Qué línea de productos te gustaría explorar, o prefieres descargar el PDF completo?"
        else:
            respuesta = self.RESPUESTAS.get(intencion, self.RESPUESTAS[None])
            
        return f"{respuesta}\n  [DEBUG texto → intención: {intencion} ({confianza:.2%})]"

    def responder_imagen(self, ruta_imagen: str) -> str:
        """Procesa una imagen y retorna una respuesta basada en el producto detectado."""
        if self.modelo_imagen is None:
            return "[Error] Clasificador de imagen no inicializado."

        categoria, confianza = predecir_imagen(
            ruta_imagen, self.modelo_imagen,
            self.nombres_clases, self.umbral_imagen
        )
        self.ultima_categoria_imagen = categoria
        respuesta = self.RESPUESTA_IMAGEN.get(categoria, self.RESPUESTA_IMAGEN[None])

        return f"{respuesta}\n  [DEBUG imagen → categoría: {categoria} ({confianza:.2%})]"




# =============================================================================
# FUNCIÓN PRINCIPAL — Ejecuta todos los puntos en secuencia
# =============================================================================

def main():
    """
    Función principal que ejecuta el pipeline completo de Avance 2.
    """
    print("\n" + "="*70)
    print("  MosaicoBot v2 — Avance 2 | Kenny Ortega Domínguez")
    print("="*70 + "\n")

    # ---- Punto 4: Visualizar TF-IDF ----
    print("\n[1/5] Visualizando representación TF-IDF...")
    visualizar_top_terminos(n_top=8)

    # ---- Punto 5: Entrenar y evaluar clasificador de texto ----
    print("\n[2/5] Validación cruzada del clasificador de texto...")
    evaluar_con_crossval(n_splits=5)

    print("\n[3/5] Entrenamiento y evaluación final (85/15 split)...")
    pipeline_texto, _, _, _ = entrenar_y_evaluar()

    # ---- Puntos 6, 7, 8: Clasificador de imagen ----
    ruta_imagenes = "./Imagenes_productos"   

    if os.path.isdir(ruta_imagenes):
        print("\n[4/5] Preparando dataset de imágenes...")
        import random
        random.seed(42)
        rutas_dataset = preparar_directorios_imagenes(ruta_imagenes)

        print("\n[5/5] Entrenando ResNet50 con Transfer Learning...")
        modelo_imagen, historial = entrenar_modelo_imagen(rutas_dataset)

        print("\n[Evaluación Visual]")
        resultados_imagen = evaluar_modelo_imagen(modelo_imagen, rutas_dataset)
        nombres_clases_img = resultados_imagen["clases"]

        # Guardar modelo
        modelo_imagen.save("mosaico_vision_v2.keras")
        print("[ResNet50] Modelo guardado como mosaico_vision_v2.keras")

        # ---- Punto 9: Crear bot integrado ----
        bot_v2 = MosaicoBotV2(
            pipeline_texto=pipeline_texto,
            modelo_imagen=modelo_imagen,
            nombres_clases=nombres_clases_img,
        )
    else:
        print(f"\n[Aviso] Carpeta de imágenes '{ruta_imagenes}' no encontrada.")
        print("  → El clasificador de imagen se omite. Solo se usa el de texto.")
        bot_v2 = MosaicoBotV2(pipeline_texto=pipeline_texto)

    # Demostración del bot integrado
    print("\n" + "="*60)
    print(" Demostración MosaicoBotV2 (clasificador de texto)")
    print("="*60)
    demos = [
        "Hola, buenas tardes",                        # saludo
        "queso para pizza",                           # catalogo — OOV test
        "si",                                         # confirmar_pedido — msg corto (umbral 0.25)
        "asesor",                                     # asesor — palabra sola (umbral 0.25)
        "cubren celaya",                              # cobertura_zona — nueva intención
        "¿cuánto cuesta el queso crema?",             # precio
        "quiero pedir 3 cubetas de crema natural",    # hacer_pedido
        "¿cuál es el clima mañana?",                  # Fuera de dominio → None
    ]
    for msg in demos:
        resp = bot_v2.responder_texto(msg)
        print(f"\nUsuario: {msg}")
        print(f"Bot    : {resp}")

    print("\n✅ Avance 2 completado con éxito. Revisa los archivos PNG generados.")


if __name__ == "__main__":
    main()
