# -*- coding: utf-8 -*-
"""
Reentrenamiento del clasificador visual (versión 3) — Proyecto Final.

¿Por qué reentrené?
Al integrar el modelo del Avance 2 (mosaico_vision_v2.keras) en la API y
probarlo con las 23 fotos, descubrí que predecía "crema" para TODAS las
imágenes (accuracy 2/23). La curva de validación del Avance 2 ya lo
avisaba: se quedó plana en 16.7 % (1 de 6) durante las 12 épocas.

Causa principal que encontré: los pesos de ResNet50 de ImageNet esperan el
preprocesamiento "caffe" de Keras (resnet50.preprocess_input: BGR y restar
la media de cada canal sobre valores 0-255), pero yo entrené con
rescale=1/255. Con eso la red recibe imágenes casi negras para lo que
aprendió y las características que extrae no sirven. A eso se sumó entrenar
con BatchNormalization y Dropout sobre 17 imágenes.

Qué hace este script (versión 3):
1. Usa ResNet50 congelada como EXTRACTOR de características (2048 valores
   por imagen) con el preprocess_input correcto.
2. Genera variaciones de cada foto (data augmentation: recortes, giros,
   espejo y brillo) para simular fotos de celular.
3. Entrena una regresión logística multinomial (scikit-learn) con
   class_weight="balanced" encima de esas características.
4. Evalúa con validación "deja una foto fuera" (leave-one-image-out): la
   foto que se evalúa y TODAS sus variaciones quedan fuera del
   entrenamiento. Con 23 fotos es la forma más honesta de medir.
5. Arma el modelo final (ResNet50 + capa softmax con los pesos de la
   regresión) y lo exporta a TensorFlow Lite float16 (~47 MB) para que
   quepa en GitHub.

Uso:
    python entrenar_vision.py --carpeta Imagenes_productos
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from mosaicobot import config
from evaluar_vision import MAPA_PRODUCTO_CATEGORIA, etiqueta

Image.MAX_IMAGE_PIXELS = None
N_AUMENTOS = 30
SEMILLA = 42


def cargar_imagen(ruta: Path) -> Image.Image:
    img = Image.open(ruta)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((640, 640))  # algunas fotos pesan 16 MB; las reduzco antes de aumentar
    return img


def aumentar(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    escala = rng.uniform(0.70, 1.0)
    cw, ch = int(w * escala), int(h * escala)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    out = img.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    out = out.rotate(rng.uniform(-20, 20), expand=False, fillcolor=(255, 255, 255))
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.8, 1.2))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.15))
    return out


def a_tensor(img: Image.Image) -> np.ndarray:
    return np.asarray(img.resize(config.TAMANO_IMAGEN), dtype=np.float32)  # 0-255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", default="Imagenes_productos")
    args = ap.parse_args()

    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    rng = random.Random(SEMILLA)
    np.random.seed(SEMILLA)
    tf.random.set_seed(SEMILLA)

    base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, pooling="avg")
    pre = tf.keras.applications.resnet50.preprocess_input

    def embeddings(lote):
        return base.predict(pre(np.stack(lote)), verbose=0, batch_size=16)

    rutas = [r for r in sorted(Path(args.carpeta).iterdir()) if etiqueta(r.name)[1]]
    print(f"{len(rutas)} imágenes etiquetadas")
    X, y, grupo, es_original = [], [], [], []
    for gi, ruta in enumerate(rutas):
        _, clase = etiqueta(ruta.name)
        img = cargar_imagen(ruta)
        lote = [a_tensor(img)] + [a_tensor(aumentar(img, rng)) for _ in range(N_AUMENTOS)]
        emb = embeddings(lote)
        X.extend(emb)
        y.extend([clase] * len(lote))
        grupo.extend([gi] * len(lote))
        es_original.extend([True] + [False] * N_AUMENTOS)
        print(f"  {ruta.name[:40]:40s} -> {clase}")
    X, y, grupo, es_original = map(np.array, (X, y, grupo, es_original))

    def nuevo_modelo():
        return LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")

    # ---------------- Validación leave-one-image-out ----------------
    reales, preds, confs = [], [], []
    for gi in range(len(rutas)):
        entrenar = grupo != gi
        prueba = (grupo == gi) & es_original
        m = nuevo_modelo().fit(X[entrenar], y[entrenar])
        p = m.predict_proba(X[prueba])[0]
        reales.append(y[prueba][0])
        preds.append(m.classes_[int(np.argmax(p))])
        confs.append(float(np.max(p)))
        print(f"  LOO {rutas[gi].name[:35]:35s} real={reales[-1]:11s} pred={preds[-1]:11s} "
              f"conf={confs[-1]:.2f}")

    clases = config.CLASES_VISION
    reporte = classification_report(reales, preds, labels=clases, zero_division=0, output_dict=True)
    cm = confusion_matrix(reales, preds, labels=clases)
    acc = accuracy_score(reales, preds)
    print(classification_report(reales, preds, labels=clases, zero_division=0))
    print("Matriz de confusión (filas=real):\n", cm)

    # ---------------- Modelo final con todas las fotos ----------------
    final = nuevo_modelo().fit(X, y)
    assert list(final.classes_) == clases, final.classes_
    entrada = tf.keras.Input(shape=(*config.TAMANO_IMAGEN, 3), name="imagen_rgb_0_255")
    # preprocess_input "caffe" escrito con operaciones simples para que TFLite lo convierta
    bgr = tf.keras.layers.Lambda(lambda t: t[..., ::-1], name="rgb_a_bgr")(entrada)
    centrada = tf.keras.layers.Normalization(mean=[103.939, 116.779, 123.68],
                                             variance=[1.0, 1.0, 1.0], name="restar_media")(bgr)
    caracteristicas = base(centrada)
    salida = tf.keras.layers.Dense(3, activation="softmax", name="clasificador")(caracteristicas)
    modelo = tf.keras.Model(entrada, salida, name="mosaico_vision_v3")
    modelo.get_layer("clasificador").set_weights([final.coef_.T.astype(np.float32),
                                                  final.intercept_.astype(np.float32)])
    # Verificación: el modelo armado debe dar lo mismo que sklearn
    muestra = np.stack([a_tensor(cargar_imagen(r)) for r in rutas[:4]])
    p_keras = modelo.predict(muestra, verbose=0)
    p_sk = final.predict_proba(embeddings(list(muestra)))
    print("Diferencia máx keras vs sklearn:", float(np.abs(p_keras - p_sk).max()))

    conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    config.RUTA_MODELO_VISION_TFLITE.write_bytes(tfl)
    print(f"Modelo TFLite guardado: {config.RUTA_MODELO_VISION_TFLITE} ({len(tfl)/1e6:.1f} MB)")

    resumen = {
        "version": "v3 (ResNet50 extractor + regresión logística)",
        "n_imagenes": len(rutas),
        "aumentos_por_imagen": N_AUMENTOS,
        "validacion": "leave-one-image-out",
        "accuracy_loo": round(acc, 4),
        "f1_macro_loo": round(reporte["macro avg"]["f1-score"], 4),
        "reporte_loo": reporte,
        "matriz_confusion_loo": cm.tolist(),
        "confianza_media_loo": round(float(np.mean(confs)), 4),
        "detalle_loo": [{"archivo": r.name, "real": a, "pred": b, "confianza": round(c, 4)}
                        for r, a, b, c in zip(rutas, reales, preds, confs)],
        "tamano_tflite_mb": round(len(tfl) / 1e6, 1),
    }
    (config.REPORTS_DIR / "metricas_vision_v3.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clases,
                    yticklabels=clases, cbar=False, ax=ax)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(f"Visión v3 — leave-one-image-out (acc={acc:.2f})")
        fig.tight_layout()
        fig.savefig(config.REPORTS_DIR / "figuras" / "matriz_confusion_vision_v3.png", dpi=150)
    except Exception as e:  # la gráfica es opcional
        print("No se pudo graficar:", e)


if __name__ == "__main__":
    main()
