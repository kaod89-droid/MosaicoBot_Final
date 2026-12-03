# -*- coding: utf-8 -*-
"""Pruebas automáticas de la API (pytest). Uso:  python -m pytest -q"""
import io

import pytest
from PIL import Image

import api


@pytest.fixture()
def cliente():
    api.app.config["TESTING"] = True
    return api.app.test_client()


def _png(color=(240, 220, 120)):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json["ok"] and r.json["modelo_texto"]


def test_chat_saludo(cliente):
    r = cliente.post("/chat", json={"mensaje": "hola buenas tardes"})
    assert r.status_code == 200
    assert r.json["intencion"] == "saludo" and r.json["session_id"]


def test_chat_vacio_y_largo(cliente):
    assert cliente.post("/chat", json={"mensaje": "  "}).status_code == 400
    assert cliente.post("/chat", json={"mensaje": "a" * 600}).status_code == 400
    assert cliente.post("/chat", data="no es json").status_code == 400


def test_flujo_pedido_con_memoria(cliente):
    sid = cliente.post("/chat", json={"mensaje": "quiero P002"}).json["session_id"]
    r = cliente.post("/chat", json={"mensaje": "3", "session_id": sid})
    assert r.json["sesion"]["carrito"] == {"P002": 3}
    r = cliente.post("/chat", json={"mensaje": "confirmar pedido", "session_id": sid})
    assert "folio" in r.json["respuesta"].lower()


def test_regla_dato_sensible(cliente):
    r = cliente.post("/chat", json={"mensaje": "mi tarjeta es 4152 3134 5678 9012"})
    assert r.json["capa"] == "reactiva" and "tarjeta" in r.json["respuesta"]


def test_imagen_invalida(cliente):
    datos = {"imagen": (io.BytesIO(b"esto no es una imagen"), "falsa.png")}
    r = cliente.post("/predict-image", data=datos, content_type="multipart/form-data")
    assert r.status_code in (415, 503)


def test_extension_no_permitida(cliente):
    datos = {"imagen": (_png(), "foto.gif")}
    r = cliente.post("/agent", data=datos, content_type="multipart/form-data")
    assert r.status_code == 415


def test_imagen_valida(cliente):
    if not api.clasificador_visual.disponible:
        pytest.skip("Sin TensorFlow en este entorno")
    r = cliente.post("/predict-image", data={"imagen": (_png(), "foto.png")},
                     content_type="multipart/form-data")
    assert r.status_code == 200
    assert abs(sum(r.json["probabilidades"].values()) - 1) < 0.01


def test_catalogo_y_pdf(cliente):
    r = cliente.get("/catalogo?q=gouda")
    assert r.status_code == 200 and r.json["total"] >= 1
    r = cliente.get("/catalogo/pdf")
    assert r.status_code == 200 and r.data[:4] == b"%PDF"


def test_feedback_y_borrar_sesion(cliente):
    assert cliente.post("/feedback", json={"util": "si"}).status_code == 400
    assert cliente.post("/feedback", json={"util": True}).status_code == 200
    sid = cliente.post("/chat", json={"mensaje": "hola"}).json["session_id"]
    assert cliente.delete(f"/session/{sid}").json["borrada"] is True


def test_metricas(cliente):
    r = cliente.get("/metrics")
    assert r.status_code == 200 and "latencia_ms" in r.json
