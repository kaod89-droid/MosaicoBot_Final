# -*- coding: utf-8 -*-
"""
Limpieza del dataset + entrenamiento y evaluación del clasificador de intenciones.

Uso:
    python entrenar_texto.py

1. Limpieza (data/mochi_dataset_intenciones_original.csv -> data/mochi_dataset_intenciones.csv)
   - Quita frases duplicadas exactas (había 15).
   - Resuelve frases que estaban etiquetadas al mismo tiempo como 'catalogo' y
     'catalogo_pdf' (6 casos, p. ej. "tienes un pdf con el catalogo"). Eso
     confunde al modelo porque le enseño que la misma frase es dos cosas.
     Regla: si la frase pide un PDF/archivo o el catálogo "completo", es catalogo_pdf.
2. Evaluación honesta:
   - Validación cruzada estratificada de 5 folds (accuracy, F1-macro, F1-weighted).
   - Reporte por intención y matriz de confusión sobre un 20 % de prueba que el
     modelo nunca vio.
3. Entrena el modelo final con todo el dataset y lo guarda con joblib en
   models/modelo_texto.joblib (así la API y Streamlit no reentrenan al arrancar).
"""
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from mosaicobot import config
from mosaicobot.nlp import construir_pipeline, normalizar

ORIGINAL = config.DATA_DIR / "mochi_dataset_intenciones_original.csv"


def limpiar_dataset() -> pd.DataFrame:
    df = pd.read_csv(ORIGINAL)
    n0 = len(df)
    df["texto"] = df["texto"].astype(str).str.strip()
    df["clave"] = df["texto"].map(normalizar)
    conflictos = df.groupby("clave")["intencion"].nunique()
    conflictos = conflictos[conflictos > 1].index.tolist()
    for clave in conflictos:
        etiquetas = set(df.loc[df["clave"] == clave, "intencion"])
        if etiquetas == {"catalogo", "catalogo_pdf"}:
            nueva = "catalogo_pdf" if re.search(r"pdf|archivo|completo", clave) else "catalogo"
            df.loc[df["clave"] == clave, "intencion"] = nueva
    duplicados = int(df.duplicated(["clave", "intencion"]).sum())
    df = df.drop_duplicates(["clave", "intencion"]).drop(columns="clave")
    df.to_csv(config.RUTA_DATASET, index=False, encoding="utf-8")
    info = {"filas_originales": n0, "conflictos_resueltos": len(conflictos),
            "duplicados_eliminados": duplicados, "filas_finales": len(df),
            "clases": int(df["intencion"].nunique())}
    print("[Limpieza]", info)
    return df, info


def main():
    df, info_limpieza = limpiar_dataset()
    X, y = df["texto"].tolist(), df["intencion"].tolist()
    clases = sorted(set(y))

    # ---- 1) Validación cruzada estratificada 5-fold ----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_validate(construir_pipeline(), X, y, cv=skf,
                        scoring=["accuracy", "f1_macro", "f1_weighted"])
    resumen_cv = {m: {"media": round(float(cv[f"test_{m}"].mean()), 4),
                      "desv": round(float(cv[f"test_{m}"].std()), 4)}
                  for m in ["accuracy", "f1_macro", "f1_weighted"]}
    print("[CV 5-fold]", resumen_cv)

    # ---- 2) Hold-out 80/20 para el reporte por clase ----
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    pipe = construir_pipeline().fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    reporte = classification_report(y_te, y_pred, labels=clases, zero_division=0, output_dict=True)
    print(classification_report(y_te, y_pred, labels=clases, zero_division=0))
    cm = confusion_matrix(y_te, y_pred, labels=clases)

    # Pares de intenciones que más se confunden (para el análisis del documento)
    confusiones = []
    for i, a in enumerate(clases):
        for j, b in enumerate(clases):
            if i != j and cm[i, j] > 0:
                confusiones.append({"real": a, "predicha": b, "casos": int(cm[i, j])})
    confusiones.sort(key=lambda d: -d["casos"])

    # Efecto del umbral adaptativo en el hold-out: cuántas respuestas se "abstienen"
    probs = pipe.predict_proba(X_te)
    conf = probs.max(axis=1)
    umbrales = np.array([config.UMBRAL_TEXTO_CORTO if len(t.split()) <= 2 else config.UMBRAL_TEXTO
                         for t in X_te])
    acepta = conf >= umbrales
    pred_arr, real_arr = np.array(y_pred), np.array(y_te)
    umbral_info = {
        "cobertura": round(float(acepta.mean()), 4),
        "accuracy_en_aceptadas": round(float((pred_arr[acepta] == real_arr[acepta]).mean()), 4),
        "accuracy_en_rechazadas": round(float((pred_arr[~acepta] == real_arr[~acepta]).mean()), 4)
        if (~acepta).any() else None,
    }
    print("[Umbral adaptativo]", umbral_info)

    resultados = {
        "limpieza": info_limpieza,
        "cv_5fold": resumen_cv,
        "holdout": {"n_prueba": len(y_te), "accuracy": round(accuracy_score(y_te, y_pred), 4),
                    "f1_macro": round(f1_score(y_te, y_pred, average="macro"), 4),
                    "f1_weighted": round(f1_score(y_te, y_pred, average="weighted"), 4),
                    "reporte": reporte, "top_confusiones": confusiones[:10]},
        "umbral_adaptativo": umbral_info,
        "distribucion_clases": df["intencion"].value_counts().to_dict(),
    }
    (config.REPORTS_DIR / "metricas_texto.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        fig, ax = plt.subplots(figsize=(13, 10.5))
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=clases,
                    yticklabels=clases, linewidths=.4, ax=ax, annot_kws={"size": 7})
        ax.set_title("Matriz de confusión normalizada — Intenciones (hold-out 20 %)")
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        fig.tight_layout()
        fig.savefig(config.REPORTS_DIR / "figuras" / "matriz_confusion_texto_final.png", dpi=140)

        f1s = {c: reporte[c]["f1-score"] for c in clases}
        orden = sorted(f1s, key=f1s.get)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(orden, [f1s[c] for c in orden], color="#2b6cb0")
        ax.axvline(reporte["macro avg"]["f1-score"], color="#c05621", ls="--", label="F1-macro")
        ax.set_xlim(0, 1.05)
        ax.set_title("F1-score por intención (hold-out 20 %)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(config.REPORTS_DIR / "figuras" / "f1_por_intencion.png", dpi=140)
    except Exception as e:
        print("No se pudieron generar gráficas:", e)

    # ---- 3) Modelo final con TODO el dataset ----
    final = construir_pipeline().fit(X, y)
    joblib.dump(final, config.RUTA_MODELO_TEXTO)
    print("Modelo guardado en", config.RUTA_MODELO_TEXTO)


if __name__ == "__main__":
    main()
