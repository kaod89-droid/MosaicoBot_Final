# -*- coding: utf-8 -*-
"""
Evaluación del clasificador visual (crema / mantequilla / queso).

Uso:
    python evaluar_vision.py --carpeta Imagenes_productos

Etiqueto cada imagen con el mismo mapa SKU -> categoría del Avance 2 y
reporto accuracy, precision/recall/F1 por clase y matriz de confusión,
separando las imágenes que el modelo vio en entrenamiento de las de validación
(si no separo, el número sale inflado y me estaría engañando solo).

Con --comparar_keras también comparo el modelo original .keras contra la
versión cuantizada .tflite para demostrar que la cuantización no cambió las
predicciones.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from mosaicobot import config
from mosaicobot.vision import ClasificadorVisual, preprocesar, validar_y_cargar

MAPA_PRODUCTO_CATEGORIA = {
    "P005": "crema", "P020": "crema",
    "P002": "mantequilla", "P003": "mantequilla", "P019": "mantequilla",
    "Familia anchor": "mantequilla",
    "P001": "queso", "P006": "queso", "P008": "queso", "P009": "queso", "P010": "queso",
    "P011": "queso", "P013": "queso", "P014": "queso", "P016": "queso", "P021": "queso",
    "P023": "queso", "P028": "queso", "P046": "queso", "P050": "queso", "P053": "queso",
    "P064": "queso", "P082": "queso",
}
# Imágenes que quedaron en dataset_imagenes/val en el Avance 2
VALIDACION = {"P020", "P006", "P009", "P013", "P014", "P050"}


def etiqueta(nombre: str):
    for clave, cat in MAPA_PRODUCTO_CATEGORIA.items():
        if nombre.startswith(clave):
            return clave, cat
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", default="Imagenes_productos")
    ap.add_argument("--comparar_keras", default=None, help="ruta al .keras original")
    ap.add_argument("--salida", default=str(config.REPORTS_DIR / "metricas_vision.json"))
    args = ap.parse_args()

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    clf = ClasificadorVisual()
    modelo_keras = None
    if args.comparar_keras:
        import tensorflow as tf
        modelo_keras = tf.keras.models.load_model(args.comparar_keras)

    filas = []
    for ruta in sorted(Path(args.carpeta).iterdir()):
        sku, real = etiqueta(ruta.name)
        if real is None:
            continue
        img = validar_y_cargar(ruta.read_bytes(), ruta.name) if ruta.stat().st_size < 8 * 2**20 \
            else __import__("PIL.Image", fromlist=["Image"]).open(ruta).convert("RGB")
        r = clf.predecir(img)
        fila = {"archivo": ruta.name, "sku": sku, "real": real, "pred": r["clase_cruda"],
                "confianza": r["confianza"], "latencia_ms": r["latencia_ms"],
                "conjunto": "val" if sku in VALIDACION else "train"}
        if modelo_keras is not None:
            t = time.perf_counter()
            pk = modelo_keras.predict(preprocesar(img, escalar_01=True), verbose=0)[0]
            fila["latencia_keras_ms"] = round((time.perf_counter() - t) * 1000, 1)
            fila["pred_keras"] = config.CLASES_VISION[int(np.argmax(pk))]
            fila["conf_keras"] = round(float(np.max(pk)), 4)
        filas.append(fila)
        print(fila)

    resultado = {"backend": clf.backend, "n_imagenes": len(filas), "detalle": filas}
    for nombre, sub in [("todas", filas), ("validacion", [f for f in filas if f["conjunto"] == "val"]),
                        ("entrenamiento", [f for f in filas if f["conjunto"] == "train"])]:
        y, p = [f["real"] for f in sub], [f["pred"] for f in sub]
        resultado[nombre] = {
            "n": len(sub),
            "accuracy": round(accuracy_score(y, p), 4),
            "reporte": classification_report(y, p, labels=config.CLASES_VISION,
                                             zero_division=0, output_dict=True),
            "matriz_confusion": confusion_matrix(y, p, labels=config.CLASES_VISION).tolist(),
            "confianza_promedio": round(float(np.mean([f["confianza"] for f in sub])), 4),
        }
        print(f"\n== {nombre} (n={len(sub)}) accuracy={resultado[nombre]['accuracy']}")
        print(classification_report(y, p, labels=config.CLASES_VISION, zero_division=0))
    if modelo_keras is not None:
        coinciden = sum(f["pred"] == f["pred_keras"] for f in filas)
        resultado["coincidencia_tflite_vs_keras"] = f"{coinciden}/{len(filas)}"
        resultado["dif_max_confianza"] = round(max(abs(f["confianza"] - f["conf_keras"])
                                                    for f in filas), 4)
        resultado["latencia_media_tflite_ms"] = round(np.mean([f["latencia_ms"] for f in filas]), 1)
        resultado["latencia_media_keras_ms"] = round(np.mean([f["latencia_keras_ms"] for f in filas]), 1)
        print("Coincidencia tflite vs keras:", resultado["coincidencia_tflite_vs_keras"],
              "| dif. máx. confianza:", resultado["dif_max_confianza"])
    Path(args.salida).write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado en", args.salida)


if __name__ == "__main__":
    main()
