# -*- coding: utf-8 -*-
"""
¿Ayuda la capa reactiva? Comparo, sobre el MISMO 20 % de prueba de
entrenar_texto.py, el modelo NLP solo contra el modelo + reglas reactivas
(despedida y asesor) del agente híbrido. Uso: python evaluar_agente.py
"""
import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from mosaicobot import config
from mosaicobot.agente import _DESPEDIDA, _PIDE_HUMANO
from mosaicobot.nlp import construir_pipeline, normalizar

df = pd.read_csv(config.RUTA_DATASET)
X, y = df["texto"].tolist(), df["intencion"].tolist()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
pred_nlp = construir_pipeline().fit(X_tr, y_tr).predict(X_te)


def hibrido(texto, p):
    n = normalizar(texto)
    if _PIDE_HUMANO.search(n):
        return "asesor"
    if _DESPEDIDA.search(n) and len(n.split()) <= 8:
        return "despedida"
    return p


pred_hib = [hibrido(t, p) for t, p in zip(X_te, pred_nlp)]
res = {}
for nombre, p in [("solo_nlp", pred_nlp), ("hibrido_reglas+nlp", pred_hib)]:
    res[nombre] = {"accuracy": round(accuracy_score(y_te, p), 4),
                   "f1_macro": round(f1_score(y_te, p, average="macro"), 4),
                   "f1_despedida": round(f1_score(y_te, p, labels=["despedida"], average="macro"), 4),
                   "f1_asesor": round(f1_score(y_te, p, labels=["asesor"], average="macro"), 4)}
cambios = [{"texto": t, "real": r, "nlp": a, "hibrido": b}
           for t, r, a, b in zip(X_te, y_te, pred_nlp, pred_hib) if a != b]
res["cambios_por_reglas"] = cambios
print(json.dumps(res, indent=2, ensure_ascii=False))
(config.REPORTS_DIR / "metricas_agente.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                          encoding="utf-8")
