# -*- coding: utf-8 -*-
"""
Interfaz web de MosaicoBot con Streamlit (Proyecto Final).

La interfaz NO carga TensorFlow: le pide todo a la API Flask (frontend y
backend separados, Tema 14). Si la API no responde (por ejemplo, la
computadora con el túnel está apagada), la app entra en "modo respaldo":
carga solo el modelo de texto (que es ligero) y sigue atendiendo el chat,
avisando al usuario que el análisis de fotos no está disponible.

Uso local:
    streamlit run app_streamlit.py
En Streamlit Community Cloud la URL de la API se pone en Secrets:
    MOSAICO_API_URL = "https://xxxx.trycloudflare.com"
"""
import os
import uuid

import pandas as pd
import requests
import streamlit as st

from mosaicobot import __version__, config

st.set_page_config(page_title="MosaicoBot · Casa Mosaico", page_icon="🧀", layout="wide")

AZUL = "#214072"
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; max-width: 1150px;}}
  .titulo {{font-size: 1.9rem; font-weight: 700; color: {AZUL}; margin-bottom: 0;}}
  .sub {{color: #5b6472; margin-top: .1rem;}}
  .pill {{display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.8rem;
          margin-right:.3rem; background:#eef2f8; color:{AZUL}; border:1px solid #d6deea;}}
  .ok {{background:#e8f6ee; color:#1d6b3a; border-color:#bfe3cc;}}
  .warn {{background:#fff4e5; color:#8a5300; border-color:#f3d3a4;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- configuración
def _secreto(nombre, defecto=""):
    try:
        return st.secrets.get(nombre, os.environ.get(nombre, defecto))
    except Exception:  # no hay secrets.toml en local
        return os.environ.get(nombre, defecto)


API_URL = str(_secreto("MOSAICO_API_URL", config.API_URL_DEFAULT)).rstrip("/")
API_KEY = str(_secreto("MOSAICO_API_KEY", ""))
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
TIMEOUT = 25

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


# ---------------------------------------------------------------- conexión con la API
@st.cache_data(ttl=20, show_spinner=False)
def estado_api(url: str):
    try:
        r = requests.get(f"{url}/health", timeout=6)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


@st.cache_resource(show_spinner="Cargando modelo de texto (modo respaldo)…")
def agente_local():
    """Modo respaldo: solo texto, sin TensorFlow."""
    from mosaicobot.agente import AgenteMosaico
    from mosaicobot.catalogo import Catalogo
    from mosaicobot.nlp import ClasificadorIntenciones
    return AgenteMosaico(ClasificadorIntenciones.desde_archivo(), Catalogo())


@st.cache_resource
def catalogo_local():
    from mosaicobot.catalogo import Catalogo
    return Catalogo()


def sesion_local():
    from mosaicobot.agente import Sesion
    if "sesion_local" not in st.session_state:
        st.session_state.sesion_local = Sesion(st.session_state.session_id)
    return st.session_state.sesion_local


def llamar_agente(mensaje: str = "", archivo=None) -> dict:
    """Manda texto y/o foto a la API. Si falla, usa el agente local."""
    if salud:
        try:
            datos = {"mensaje": mensaje, "session_id": st.session_state.session_id}
            if archivo is not None:
                files = {"imagen": (archivo.name, archivo.getvalue(), archivo.type)}
                r = requests.post(f"{API_URL}/agent", data=datos, files=files, headers=HEADERS,
                                  timeout=TIMEOUT)
            else:
                r = requests.post(f"{API_URL}/chat", json=datos, headers=HEADERS, timeout=TIMEOUT)
            cuerpo = r.json()
            if not r.ok:
                return {"respuesta": f"⚠️ {cuerpo.get('error', 'Error en la API')}", "capa": "error"}
            return cuerpo
        except (requests.RequestException, ValueError):
            estado_api.clear()
    # ---- modo respaldo ----
    if archivo is not None and not mensaje:
        return {"respuesta": "📷 El análisis de fotos necesita la API, que ahorita no responde. "
                             "Escríbeme el nombre del producto y te ayudo.", "capa": "respaldo"}
    r = agente_local().procesar(sesion_local(), mensaje=mensaje)
    r["modo"] = "respaldo (solo texto)"
    return r


salud = estado_api(API_URL)

# ---------------------------------------------------------------- encabezado y barra lateral
st.markdown('<p class="titulo">🧀 MosaicoBot</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Asistente B2B de Casa Mosaico: cotiza, identifica productos con una '
            'foto y arma tu pedido.</p>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Estado del sistema")
    if salud:
        st.markdown('<span class="pill ok">API en línea</span>'
                    f'<span class="pill">{salud.get("backend_vision") or "sin visión"}</span>',
                    unsafe_allow_html=True)
        st.caption(f"Catálogo: {salud.get('productos_catalogo')} productos · "
                   f"uptime {salud.get('uptime_segundos', 0)/60:.0f} min")
    else:
        st.markdown('<span class="pill warn">Modo respaldo</span>', unsafe_allow_html=True)
        st.caption("La API no responde. El chat sigue funcionando solo con texto; "
                   "las fotos se activan cuando la API vuelva.")
    st.caption(f"API: `{API_URL}`")
    st.divider()
    st.subheader("Tu conversación")
    st.caption(f"Sesión `{st.session_state.session_id}` · se borra sola tras "
               f"{config.MINUTOS_EXPIRACION_SESION} min sin actividad.")
    if st.button("🗑️ Borrar mi conversación", use_container_width=True):
        if salud:
            try:
                requests.delete(f"{API_URL}/session/{st.session_state.session_id}",
                                headers=HEADERS, timeout=6)
            except requests.RequestException:
                pass
        for k in ("mensajes", "sesion_local"):
            st.session_state.pop(k, None)
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.rerun()
    st.divider()
    st.caption("🔒 Aviso de privacidad: no compartas datos bancarios. Los mensajes se usan solo "
               "para atenderte y mejorar el asistente; los números largos y correos se enmascaran "
               "en los registros. Las fotos no se guardan.")
    st.caption("🤖 Estás hablando con un asistente automático. Puedes pedir un asesor humano "
               "en cualquier momento.")

tab_chat, tab_foto, tab_cat, tab_mon, tab_info = st.tabs(
    ["💬 Chat", "📷 Identificar producto", "📋 Catálogo", "📈 Monitoreo", "ℹ️ Acerca de"])


def mostrar_detalle(r: dict, clave: str):
    """Explicabilidad: por qué el agente respondió eso."""
    if not r.get("capa"):
        return
    with st.expander("¿Cómo decidió el agente esta respuesta?"):
        cols = st.columns(3)
        cols[0].metric("Intención", r.get("intencion") or "—")
        conf = r.get("confianza_texto")
        cols[1].metric("Confianza texto", f"{conf:.0%}" if conf is not None else "—")
        cols[2].metric("Capa", r.get("capa", "—"))
        if r.get("vision") and r["vision"].get("probabilidades"):
            st.caption("Probabilidades de la foto")
            st.bar_chart(pd.Series(r["vision"]["probabilidades"]), height=160)
        st.caption("Herramientas usadas: " + (", ".join(r.get("herramientas", [])) or "ninguna"))
        for paso in r.get("traza", []):
            st.code(paso, language=None)
        if r.get("modo"):
            st.caption(f"Modo: {r['modo']}")


# ---------------------------------------------------------------- pestaña Chat
with tab_chat:
    if not st.session_state.mensajes:
        st.info("Prueba con: *¿cuánto cuesta la mantequilla?*, *quiero P002*, *¿tienen el catálogo "
                "en PDF?* o adjunta una foto y pregunta *¿cuánto cuesta esto?*")
    for i, m in enumerate(st.session_state.mensajes):
        with st.chat_message(m["rol"], avatar="🧑‍🍳" if m["rol"] == "user" else "🧀"):
            if m.get("imagen") is not None:
                st.image(m["imagen"], width=180)
            st.markdown(m["texto"].replace("\n", "  \n"))  # respeta saltos de línea
            if m["rol"] == "assistant":
                r = m.get("detalle", {})
                if r.get("ofrecer_pdf"):
                    st.download_button("📄 Descargar catálogo PDF", data=catalogo_local().generar_pdf(),
                                       file_name="Catalogo_Casa_Mosaico.pdf", mime="application/pdf",
                                       key=f"pdf_{i}")
                if r.get("escalado"):
                    st.warning("🙋 Esta conversación se pasó a un asesor humano.")
                mostrar_detalle(r, f"d{i}")
                c1, c2, _ = st.columns([1, 1, 8])
                if c1.button("👍", key=f"up_{i}") or c2.button("👎", key=f"down_{i}"):
                    util = bool(st.session_state.get(f"up_{i}"))
                    if salud:
                        try:
                            requests.post(f"{API_URL}/feedback", headers=HEADERS, timeout=6,
                                          json={"session_id": st.session_state.session_id,
                                                "util": util, "intencion": r.get("intencion")})
                        except requests.RequestException:
                            pass
                    st.toast("¡Gracias! Tu opinión ayuda a mejorar el asistente.")

    foto = st.file_uploader("Adjuntar foto (opcional)", type=sorted(config.EXTENSIONES_IMAGEN),
                            key=f"foto_{st.session_state.uploader_key}",
                            help=f"PNG, JPG o WEBP de hasta {config.MAX_MB_IMAGEN} MB")
    texto = st.chat_input("Escribe tu mensaje…", max_chars=config.MAX_CARACTERES_MENSAJE)
    if texto or (foto is not None and st.button("Enviar solo la foto")):
        st.session_state.mensajes.append({"rol": "user", "texto": texto or "*(foto)*",
                                          "imagen": foto.getvalue() if foto else None})
        with st.spinner("Pensando…"):
            r = llamar_agente(texto or "", foto)
        st.session_state.mensajes.append({"rol": "assistant", "texto": r.get("respuesta", ""),
                                          "detalle": r})
        st.session_state.uploader_key += 1  # limpia el cargador para la siguiente foto
        st.rerun()

# ---------------------------------------------------------------- pestaña Foto
with tab_foto:
    st.write("Sube la foto de un producto y el modelo de visión te dice si es **crema**, "
             "**mantequilla** o **queso**, con su nivel de confianza.")
    archivo = st.file_uploader("Foto del producto", type=sorted(config.EXTENSIONES_IMAGEN),
                               key="foto_sola")
    if archivo is not None:
        c1, c2 = st.columns([1, 1.3])
        c1.image(archivo, use_container_width=True)
        if not salud or not salud.get("modelo_vision"):
            c2.warning("El modelo de visión está en la API y ahorita no responde.")
        else:
            with st.spinner("Analizando la imagen…"):
                try:
                    resp = requests.post(f"{API_URL}/predict-image", headers=HEADERS, timeout=TIMEOUT,
                                         files={"imagen": (archivo.name, archivo.getvalue(),
                                                           archivo.type)})
                    p = resp.json()
                except (requests.RequestException, ValueError):
                    p = {"ok": False, "error": "No pude conectar con la API."}
            if not p.get("ok"):
                c2.error(p.get("error"))
            else:
                if p["clase"]:
                    c2.success(f"Parece **{p['clase']}** (confianza {p['confianza']:.0%})")
                else:
                    c2.warning(f"No estoy seguro (confianza {p['confianza']:.0%}, umbral "
                               f"{config.UMBRAL_IMAGEN:.0%}). ¿Me ayudas indicando el tipo?")
                c2.bar_chart(pd.Series(p["probabilidades"]), height=180)
                c2.caption(f"Tiempo de inferencia: {p['latencia_ms']} ms · {p['backend']}")
                if p.get("productos_sugeridos"):
                    st.markdown("**Productos relacionados en el catálogo**")
                    st.dataframe(pd.DataFrame(p["productos_sugeridos"])[
                        ["SKU", "Producto", "Marca", "Unidad", "Precio_MXN"]],
                        hide_index=True, use_container_width=True)
    st.caption("⚠️ El modelo se entrenó con 23 fotos; puede equivocarse, sobre todo con cremas. "
               "Úsalo como apoyo, no como verdad absoluta.")

# ---------------------------------------------------------------- pestaña Catálogo
with tab_cat:
    cat = catalogo_local()
    c1, c2 = st.columns([1, 2])
    categoria = c1.selectbox("Categoría", ["Todas"] + cat.categorias())
    busqueda = c2.text_input("Buscar producto", placeholder="ej. gouda, mantequiya, crema batir")
    if busqueda:
        df = pd.DataFrame(cat.buscar(busqueda, limite=30))
    else:
        df = cat.df.drop(columns=["busqueda"])
        if categoria != "Todas":
            df = df[df["Categoria"] == categoria]
    if df.empty:
        st.info("No encontré productos con esa búsqueda.")
    else:
        st.dataframe(df[["SKU", "Producto", "Categoria", "Marca", "Unidad", "Precio_MXN", "Notas"]],
                     hide_index=True, use_container_width=True,
                     column_config={"Precio_MXN": st.column_config.NumberColumn("Precio MXN",
                                                                                 format="$%.2f")})
    st.download_button("📄 Descargar catálogo completo (PDF)", data=cat.generar_pdf(),
                       file_name="Catalogo_Casa_Mosaico.pdf", mime="application/pdf")

# ---------------------------------------------------------------- pestaña Monitoreo
with tab_mon:
    st.write("Métricas en vivo de la API (Tema 14: monitoreo del modelo en producción).")
    if st.button("🔄 Actualizar"):
        estado_api.clear()
    m = None
    if salud:
        try:
            m = requests.get(f"{API_URL}/metrics", headers=HEADERS, timeout=8).json()
        except (requests.RequestException, ValueError):
            m = None
    if not m or not m.get("ok"):
        st.warning("Sin conexión con la API: no hay métricas en vivo.")
    else:
        lat = m["latencia_ms"]
        k = st.columns(5)
        k[0].metric("Peticiones", m["peticiones_totales"])
        k[1].metric("Latencia p50", f"{lat['p50'] or 0:.0f} ms")
        k[2].metric("Latencia p95", f"{lat['p95'] or 0:.0f} ms")
        k[3].metric("Errores 5xx", f"{m['tasa_error_5xx']:.1%}")
        k[4].metric("Uptime", f"{m['uptime_segundos']/60:.0f} min")
        k = st.columns(4)
        ct, cv = m["confianza_texto"], m["confianza_vision"]
        k[0].metric("Confianza media texto", f"{(ct['promedio'] or 0):.0%}")
        k[1].metric("Confianza media visión", f"{(cv['promedio'] or 0):.0%}")
        k[2].metric("Escalamientos a humano", m["contadores"].get("escalamientos", 0))
        k[3].metric("Archivos rechazados", m["contadores"].get("archivos_rechazados", 0))
        c1, c2 = st.columns(2)
        if m["intenciones"]:
            c1.caption("Intenciones detectadas")
            c1.bar_chart(pd.Series(m["intenciones"]), height=260)
        if m["codigos_http"]:
            c2.caption("Códigos HTTP")
            c2.bar_chart(pd.Series(m["codigos_http"]), height=260)
        if m.get("recursos"):
            st.caption(f"CPU {m['recursos']['cpu_porcentaje']}% · RAM del proceso "
                       f"{m['recursos']['ram_proceso_mb']} MB · sesiones activas "
                       f"{m.get('sesiones_activas', 0)}")
        with st.expander("Ver JSON completo"):
            st.json(m)

# ---------------------------------------------------------------- pestaña Acerca de
with tab_info:
    st.markdown(f"""
**MosaicoBot v{__version__}** — Proyecto Final, Maestría en Inteligencia Artificial (Tecmilenio).

**¿Cómo funciona?**
1. **Interfaz (Streamlit)**: lo que estás viendo.
2. **API REST (Flask)**: recibe tus mensajes y fotos.
3. **Agente híbrido**: una capa *reactiva* (reglas rápidas: datos sensibles, pedir humano,
   despedidas) y una capa *deliberativa* (memoria de la conversación, decide qué herramienta usar).
4. **Herramientas**: clasificador de intenciones (TF-IDF + LinearSVC), clasificador visual
   (ResNet50 + regresión logística, TFLite float16), catálogo de 71 productos, carrito y PDF.

**Límites honestos**
- El clasificador de texto acierta ~73 % en validación cruzada; si no está seguro, pregunta
  o te pasa con un asesor.
- El clasificador visual se entrenó con 23 fotos (≈70 % en validación *leave-one-out*).
- Los precios vienen del CSV de lista de precios; un asesor siempre confirma el pedido final.

**Uso de IA**: este proyecto se desarrolló con apoyo de Claude (Anthropic) como herramienta de
asistencia; las decisiones de diseño y la validación son responsabilidad del autor.
""")
