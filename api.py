# -*- coding: utf-8 -*-
"""
API REST de MosaicoBot con Flask (Proyecto Final).

La API es el "backend": carga los modelos UNA sola vez al arrancar y expone
endpoints que la interfaz de Streamlit (o cualquier otro cliente, por
ejemplo un futuro bot de WhatsApp) puede consumir.

Endpoints
---------
GET    /health              estado del servicio y de los modelos
POST   /chat                {"mensaje": "...", "session_id": "..."} -> respuesta del agente
POST   /predict-image       multipart: imagen -> clase visual + probabilidades
POST   /agent               multipart: imagen (opcional) + mensaje (opcional) + session_id
GET    /catalogo            ?q=texto&categoria=Cremas -> productos
GET    /catalogo/pdf        descarga del catálogo en PDF
POST   /feedback            {"session_id", "util": true/false, "comentario"}
DELETE /session/<id>        borra la memoria de esa conversación (control del usuario)
GET    /metrics             métricas de monitoreo (latencia, errores, confianza...)

Seguridad básica (lo que comentó la maestra: "toda API es una ventana"):
- Límite de tamaño de archivo (8 MB) y de caracteres por mensaje.
- Validación de tipo de imagen.
- API key opcional en el encabezado X-API-Key (variable MOSAICO_API_KEY).
- Límite de peticiones por IP (rate limit sencillo en memoria).
- Los errores regresan JSON sin exponer el detalle interno.

Uso:
    python api.py                 (puerto 5000)
"""
import os
import threading
import time
from collections import defaultdict, deque

from flask import Flask, g, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from mosaicobot import __version__, config
from mosaicobot.agente import AgenteMosaico, Sesion
from mosaicobot.catalogo import Catalogo
from mosaicobot.monitoreo import Monitor
from mosaicobot.nlp import ClasificadorIntenciones
from mosaicobot.vision import ClasificadorVisual, ErrorImagen, validar_y_cargar

API_KEY = os.environ.get("MOSAICO_API_KEY", "").strip()
LIMITE_POR_MINUTO = int(os.environ.get("MOSAICO_LIMITE_POR_MINUTO", "60"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (config.MAX_MB_IMAGEN + 1) * 1024 * 1024
app.json.ensure_ascii = False

# ---------------------------------------------------------------- carga única de modelos
monitor = Monitor()
catalogo = Catalogo()
clasificador_texto = ClasificadorIntenciones.desde_archivo()
clasificador_visual = ClasificadorVisual()
agente = AgenteMosaico(clasificador_texto, catalogo, clasificador_visual, monitor)
monitor.evento("arranque", version=__version__, vision=clasificador_visual.backend,
               error_vision=clasificador_visual.error_carga)

_sesiones = {}
_lock_sesiones = threading.Lock()
_peticiones_ip = defaultdict(deque)


def obtener_sesion(sesion_id: str = None) -> Sesion:
    """Recupera la memoria del cliente o crea una nueva. Borra las expiradas."""
    with _lock_sesiones:
        for sid in [k for k, v in _sesiones.items() if v.expirada()]:
            del _sesiones[sid]
        if sesion_id and sesion_id in _sesiones:
            return _sesiones[sesion_id]
        nueva = Sesion(sesion_id if sesion_id and len(sesion_id) <= 64 else None)
        _sesiones[nueva.id] = nueva
        return nueva


def error(mensaje: str, codigo: int):
    return jsonify({"ok": False, "error": mensaje}), codigo


# ---------------------------------------------------------------- middleware
@app.before_request
def antes():
    g.inicio = time.perf_counter()
    if request.path in ("/health", "/"):
        return None
    if API_KEY and request.headers.get("X-API-Key") != API_KEY:
        return error("API key inválida o ausente.", 401)
    ip = request.headers.get("CF-Connecting-IP") or request.remote_addr or "?"
    ventana = _peticiones_ip[ip]
    ahora = time.time()
    while ventana and ahora - ventana[0] > 60:
        ventana.popleft()
    if len(ventana) >= LIMITE_POR_MINUTO:
        monitor.contar("rate_limit")
        return error("Demasiadas peticiones. Espera un minuto.", 429)
    ventana.append(ahora)
    return None


@app.after_request
def despues(resp):
    ms = (time.perf_counter() - g.get("inicio", time.perf_counter())) * 1000
    regla = request.url_rule.rule if request.url_rule else request.path
    monitor.registrar_peticion(f"{request.method} {regla}", resp.status_code, ms)
    resp.headers["X-Latencia-ms"] = f"{ms:.1f}"
    return resp


@app.errorhandler(413)
def demasiado_grande(_e):
    monitor.contar("archivos_rechazados")
    return error(f"El archivo supera el máximo de {config.MAX_MB_IMAGEN} MB.", 413)


@app.errorhandler(HTTPException)
def http_error(e):
    return error(e.description, e.code)


@app.errorhandler(Exception)
def error_interno(e):
    monitor.evento("error_500", ruta=request.path, error=repr(e))
    return error("Error interno del servidor. Ya quedó registrado.", 500)


# ---------------------------------------------------------------- utilidades de entrada
def leer_imagen_de_request():
    """Regresa (imagen PIL o None, respuesta_de_error o None)."""
    archivo = request.files.get("imagen")
    if archivo is None or archivo.filename == "":
        return None, None
    try:
        return validar_y_cargar(archivo.read(), archivo.filename), None
    except ErrorImagen as e:
        monitor.contar("archivos_rechazados")
        monitor.evento("imagen_rechazada", motivo=str(e))
        return None, error(str(e), 415)


def leer_mensaje(datos) -> tuple:
    mensaje = datos.get("mensaje", "")
    if not isinstance(mensaje, str):
        return None, error("El campo 'mensaje' debe ser texto.", 400)
    if len(mensaje) > config.MAX_CARACTERES_MENSAJE:
        return None, error(f"El mensaje supera {config.MAX_CARACTERES_MENSAJE} caracteres.", 400)
    return mensaje.strip(), None


# ---------------------------------------------------------------- endpoints
@app.get("/")
def raiz():
    return jsonify({"servicio": "MosaicoBot API", "version": __version__,
                    "endpoints": ["/health", "/chat", "/predict-image", "/agent", "/catalogo",
                                  "/catalogo/pdf", "/feedback", "/session/<id>", "/metrics"]})


@app.get("/health")
def health():
    return jsonify({"ok": True, "version": __version__,
                    "modelo_texto": True,
                    "modelo_vision": clasificador_visual.disponible,
                    "backend_vision": clasificador_visual.backend,
                    "detalle_vision": clasificador_visual.error_carga,
                    "productos_catalogo": len(catalogo.df),
                    "sesiones_activas": len(_sesiones),
                    "uptime_segundos": round(time.time() - monitor.inicio, 1)})


@app.post("/chat")
def chat():
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict):
        return error("Envía un JSON con el campo 'mensaje'.", 400)
    mensaje, err = leer_mensaje(datos)
    if err:
        return err
    if not mensaje:
        return error("El mensaje está vacío.", 400)
    sesion = obtener_sesion(datos.get("session_id"))
    resultado = agente.procesar(sesion, mensaje=mensaje)
    return jsonify({"ok": True, "session_id": sesion.id, **resultado})


@app.post("/predict-image")
def predict_image():
    if not clasificador_visual.disponible:
        return error(clasificador_visual.error_carga or "Modelo de visión no disponible.", 503)
    img, err = leer_imagen_de_request()
    if err:
        return err
    if img is None:
        return error("Adjunta una imagen en el campo 'imagen'.", 400)
    pred = clasificador_visual.predecir(img)
    monitor.registrar_resultado({"vision": pred})
    productos = catalogo.por_clase_visual(pred["clase"], 6) if pred["clase"] else []
    return jsonify({"ok": True, **pred, "productos_sugeridos": productos})


@app.post("/agent")
def agent():
    """Endpoint multimodal: texto + imagen en la misma petición."""
    datos = request.form if request.form or request.files else (request.get_json(silent=True) or {})
    mensaje, err = leer_mensaje(datos)
    if err:
        return err
    img, err = leer_imagen_de_request()
    if err:
        return err
    if not mensaje and img is None:
        return error("Envía un 'mensaje', una 'imagen' o ambos.", 400)
    sesion = obtener_sesion(datos.get("session_id"))
    resultado = agente.procesar(sesion, mensaje=mensaje, imagen=img)
    return jsonify({"ok": True, "session_id": sesion.id, **resultado})


@app.get("/catalogo")
def ver_catalogo():
    q = request.args.get("q", "").strip()[:100]
    categoria = request.args.get("categoria", "").strip()
    if q:
        productos = catalogo.buscar(q, limite=20)
    else:
        df = catalogo.df.drop(columns=["busqueda"])
        if categoria:
            df = df[df["Categoria"] == categoria]
        productos = df.to_dict(orient="records")
    return jsonify({"ok": True, "categorias": catalogo.categorias(), "total": len(productos),
                    "productos": productos})


@app.get("/catalogo/pdf")
def catalogo_pdf():
    import io
    monitor.contar("pdf_generados")
    return send_file(io.BytesIO(catalogo.generar_pdf()), mimetype="application/pdf",
                     as_attachment=True, download_name="Catalogo_Casa_Mosaico.pdf")


@app.post("/feedback")
def feedback():
    datos = request.get_json(silent=True) or {}
    util = datos.get("util")
    if not isinstance(util, bool):
        return error("El campo 'util' debe ser true o false.", 400)
    monitor.contar("feedback_positivo" if util else "feedback_negativo")
    monitor.evento("feedback", sesion=str(datos.get("session_id", ""))[:64], util=util,
                   comentario=str(datos.get("comentario", ""))[:300],
                   intencion=str(datos.get("intencion", ""))[:40])
    return jsonify({"ok": True})


@app.delete("/session/<sesion_id>")
def borrar_sesion(sesion_id):
    with _lock_sesiones:
        existia = _sesiones.pop(sesion_id, None) is not None
    monitor.evento("sesion_borrada", sesion=sesion_id[:64])
    return jsonify({"ok": True, "borrada": existia})


@app.get("/metrics")
def metrics():
    return jsonify({"ok": True, **monitor.resumen(), "sesiones_activas": len(_sesiones),
                    "backend_vision": clasificador_visual.backend})


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", "5000"))
    try:
        # waitress funciona en Windows y aguanta varias peticiones a la vez (hilos)
        from waitress import serve
        print(f"MosaicoBot API v{__version__} en http://localhost:{puerto}  (waitress, 4 hilos)")
        serve(app, host="0.0.0.0", port=puerto, threads=4)
    except ImportError:
        print(f"MosaicoBot API v{__version__} en http://localhost:{puerto}  (servidor de desarrollo)")
        app.run(host="0.0.0.0", port=puerto, debug=False)
