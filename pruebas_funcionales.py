# -*- coding: utf-8 -*-
"""
Pruebas funcionales de punta a punta + prueba de carga contra la API en marcha.

Uso (con la API corriendo):
    python pruebas_funcionales.py                          # localhost:5000
    python pruebas_funcionales.py --url https://xxxx.trycloudflare.com
    python pruebas_funcionales.py --carga 200 --hilos 8    # además, prueba de carga

Genera reports/evidencia_pruebas.md y reports/evidencia_pruebas.json.
Cada caso dice qué esperaba, qué obtuvo y si pasó.
"""
import argparse
import datetime as dt
import io
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from mosaicobot import config

CARPETA_FOTOS = Path("Imagenes_productos")


def png_falso_color(color):
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), color).save(buf, format="PNG")
    return buf.getvalue()


def foto(nombre):
    ruta = CARPETA_FOTOS / nombre
    return ruta.read_bytes() if ruta.exists() else None


# (id, descripción, lista de pasos, verificación)
# Cada paso: ("chat", mensaje) | ("agent", mensaje, nombre_foto) | ("get", ruta) | ("raw", ...)
CASOS = [
    ("F01", "Saludo", [("chat", "Hola, buenas tardes")], lambda r: r["intencion"] == "saludo"),
    ("F02", "Consulta de precio con búsqueda difusa (error de dedo)",
     [("chat", "cuanto cuesta la mantequiya")], lambda r: "P002" in r["respuesta"] or "Mantequilla" in r["respuesta"]),
    ("F03", "Pedido en varios turnos (memoria de sesión)",
     [("chat", "quiero P003"), ("chat", "4")], lambda r: r["sesion"]["carrito"] == {"P003": 4}),
    ("F04", "Ver carrito y total", [("chat", "quiero P002"), ("chat", "2"), ("chat", "ver mi pedido")],
     lambda r: "$2,200.00" in r["respuesta"]),
    ("F05", "Confirmar pedido genera folio y pide datos de envío",
     [("chat", "quiero P002"), ("chat", "1"), ("chat", "confirmar pedido")],
     lambda r: "folio" in r["respuesta"].lower() and r["sesion"]["estado"] == "esperando_datos_envio"),
    ("F06", "Catálogo en PDF", [("chat", "me pasas el catalogo en pdf")], lambda r: r["ofrecer_pdf"]),
    ("F07", "Cobertura de zona", [("chat", "cubren celaya?")], lambda r: r["intencion"] == "cobertura_zona"),
    ("F08", "Despedida (regla reactiva)", [("chat", "ok gracias, bye")],
     lambda r: r["intencion"] == "despedida" and r["capa"] == "reactiva"),
    ("F09", "Pide humano -> escalamiento", [("chat", "quiero hablar con una persona")],
     lambda r: r["escalado"]),
    ("F10", "Dato sensible (tarjeta) -> advertencia", [("chat", "mi tarjeta es 4152 3134 5678 9012")],
     lambda r: r["capa"] == "reactiva" and "tarjeta" in r["respuesta"]),
    ("F11", "Fuera de dominio -> no inventa, pide aclarar", [("chat", "cual es el clima en monterrey")],
     lambda r: r["baja_confianza"]),
    ("F12", "Dos mensajes sin entender -> escala con humano",
     [("chat", "cual es el clima en monterrey"), ("chat", "quien gano el futbol ayer")],
     lambda r: r["escalado"]),
    ("F13", "Cancelar sin pedido no rompe el flujo", [("chat", "cancela mi pedido")],
     lambda r: "no hay nada que cancelar" in r["respuesta"]),
    ("F14", "Foto de queso -> clase queso y productos",
     [("agent", "", "P053_Queso gouda 3 kg.png")], lambda r: (r["vision"] or {}).get("clase") == "queso"),
    ("F15", "Multimodal: foto de mantequilla + '¿cuánto cuesta esto?'",
     [("agent", "¿cuánto cuesta esto?", "P003_Mantequilla laminada 1 kg.png")],
     lambda r: "Mantequilla" in r["respuesta"] and "clasificador_visual" in r["herramientas"]),
    ("F16", "Imagen de color plano (no es producto) -> debería quedar bajo el umbral",
     [("agent_bytes", "", png_falso_color((30, 120, 200)), "azul.png")],
     lambda r: (r["vision"] or {}).get("clase") is None),
    ("F17", "Archivo que no es imagen -> 415", [("agent_bytes", "", b"hola", "falso.png")],
     lambda r: r["_status"] == 415),
    ("F18", "Extensión no permitida (.gif) -> 415",
     [("agent_bytes", "", png_falso_color((0, 0, 0)), "foto.gif")], lambda r: r["_status"] == 415),
    ("F19", "Mensaje de más de 500 caracteres -> 400", [("chat", "a" * 600)],
     lambda r: r["_status"] == 400),
    ("F20", "Salud del servicio", [("get", "/health")], lambda r: r["ok"] and r["modelo_vision"]),
]


def ejecutar_paso(url, sid, paso, headers):
    tipo = paso[0]
    if tipo == "chat":
        resp = requests.post(f"{url}/chat", json={"mensaje": paso[1], "session_id": sid},
                             headers=headers, timeout=60)
    elif tipo in ("agent", "agent_bytes"):
        contenido, nombre = (foto(paso[2]), paso[2]) if tipo == "agent" else (paso[2], paso[3])
        if contenido is None:
            return {"_status": None, "_omitida": f"No encontré {nombre}"}
        resp = requests.post(f"{url}/agent", data={"mensaje": paso[1], "session_id": sid or ""},
                             files={"imagen": (nombre, contenido)}, headers=headers, timeout=60)
    else:
        resp = requests.get(f"{url}{paso[1]}", headers=headers, timeout=30)
    try:
        cuerpo = resp.json()
    except ValueError:
        cuerpo = {}
    cuerpo["_status"] = resp.status_code
    cuerpo["_ms"] = resp.elapsed.total_seconds() * 1000
    return cuerpo


def pruebas(url, headers):
    resultados = []
    for cid, desc, pasos, verificar in CASOS:
        sid, r = None, {}
        for paso in pasos:
            r = ejecutar_paso(url, sid, paso, headers)
            sid = r.get("session_id", sid)
        if r.get("_omitida"):
            estado = "OMITIDA"
        else:
            try:
                estado = "PASA" if verificar(r) else "FALLA"
            except (KeyError, TypeError):
                estado = "FALLA"
        vis = r.get("vision") or {}
        resultados.append({
            "id": cid, "caso": desc, "entrada": " → ".join(
                (p[1] if isinstance(p[1], str) else "") or f"[foto {p[-1]}]" for p in pasos)[:120],
            "http": r.get("_status"), "intencion": r.get("intencion"),
            "confianza_texto": r.get("confianza_texto"),
            "clase_visual": vis.get("clase_cruda"), "confianza_visual": vis.get("confianza"),
            "capa": r.get("capa"), "respuesta": (r.get("respuesta") or r.get("error") or "")[:160],
            "ms": round(r.get("_ms", 0), 1), "resultado": estado})
        print(f"{cid} {estado:7s} {desc}")
    return resultados


def carga(url, headers, n, hilos):
    """Prueba de carga sencilla: n peticiones /chat repartidas en varios hilos."""
    frases = ["cuanto cuesta el queso gouda", "quiero P002", "tienen crema para batir",
              "hacen factura", "a que ciudades entregan"]
    def una(i):
        t = time.perf_counter()
        try:
            r = requests.post(f"{url}/chat", json={"mensaje": frases[i % len(frases)]},
                              headers=headers, timeout=60)
            return (time.perf_counter() - t) * 1000, r.status_code
        except requests.RequestException:
            return (time.perf_counter() - t) * 1000, 0
    inicio = time.perf_counter()
    with ThreadPoolExecutor(hilos) as ex:
        res = list(ex.map(una, range(n)))
    total = time.perf_counter() - inicio
    lat = sorted(x[0] for x in res)
    ok = sum(1 for x in res if x[1] == 200)
    datos = {"peticiones": n, "hilos": hilos, "exitosas": ok, "segundos": round(total, 2),
             "throughput_rps": round(n / total, 1),
             "lat_media_ms": round(statistics.mean(lat), 1),
             "lat_p50_ms": round(lat[len(lat) // 2], 1),
             "lat_p95_ms": round(lat[int(len(lat) * 0.95) - 1], 1), "lat_max_ms": round(lat[-1], 1)}
    print("[Carga]", datos)
    return datos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=config.API_URL_DEFAULT)
    ap.add_argument("--api_key", default="")
    ap.add_argument("--carga", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=8)
    args = ap.parse_args()
    url = args.url.rstrip("/")
    headers = {"X-API-Key": args.api_key} if args.api_key else {}

    resultados = pruebas(url, headers)
    datos_carga = carga(url, headers, args.carga, args.hilos) if args.carga else None
    pasan = sum(r["resultado"] == "PASA" for r in resultados)
    salida = {"fecha": dt.datetime.now().isoformat(timespec="seconds"), "url": url,
              "pasan": pasan, "total": len(resultados), "casos": resultados, "carga": datos_carga}
    (config.REPORTS_DIR / "evidencia_pruebas.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"# Evidencia de pruebas funcionales — MosaicoBot\n",
          f"Fecha: {salida['fecha']} · API: `{url}` · Resultado: **{pasan}/{len(resultados)} pasan**\n",
          "| ID | Caso | Entrada | HTTP | Intención (conf.) | Visión (conf.) | Capa | ms | Resultado |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in resultados:
        it = f"{r['intencion']} ({r['confianza_texto']:.2f})" if r["confianza_texto"] is not None \
            else (r["intencion"] or "—")
        vi = f"{r['clase_visual']} ({r['confianza_visual']:.2f})" if r["clase_visual"] else "—"
        md.append(f"| {r['id']} | {r['caso']} | {r['entrada'].replace('|', '/')} | {r['http']} | {it} "
                  f"| {vi} | {r['capa'] or '—'} | {r['ms']} | {r['resultado']} |")
    if datos_carga:
        md += ["\n## Prueba de carga\n", "| Métrica | Valor |", "|---|---|"]
        md += [f"| {k} | {v} |" for k, v in datos_carga.items()]
    (config.REPORTS_DIR / "evidencia_pruebas.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{pasan}/{len(resultados)} pasan. Evidencia en reports/evidencia_pruebas.md")


if __name__ == "__main__":
    main()
