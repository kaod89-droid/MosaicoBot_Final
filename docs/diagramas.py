# -*- coding: utf-8 -*-
"""Genera los diagramas de arquitectura del documento (matplotlib). Uso: python docs/diagramas.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "reports" / "figuras"
AZUL, CLARO, NAR, VER, GRIS = "#214072", "#e8eef8", "#c05621", "#2f7d4f", "#5b6472"


def caja(ax, x, y, w, h, titulo, sub="", color=AZUL, fondo=CLARO, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fondo, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.22, titulo, ha="center", va="top", fontsize=fs, weight="bold", color=color)
    if sub:
        ax.text(x + w / 2, y + h - 0.55, sub, ha="center", va="top", fontsize=fs - 2.3, color="#1f2633",
                linespacing=1.35)


def flecha(ax, a, b, txt="", color=GRIS, off=(0, 0.12), estilo="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=estilo, mutation_scale=13, color=color, lw=1.4, ls=ls))
    if txt:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, ha="center", fontsize=7.6,
                color=color, bbox=dict(fc="white", ec="none", pad=1))


def arquitectura():
    fig, ax = plt.subplots(figsize=(13, 8.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 8.2); ax.axis("off")
    ax.text(6.5, 7.95, "MosaicoBot v3 — Arquitectura general", ha="center", fontsize=15, weight="bold", color=AZUL)

    caja(ax, 0.2, 5.6, 2.4, 1.7, "Cliente B2B", "Navegador / celular\n(panadería, restaurante,\ndistribuidor)", GRIS, "#f4f6fa")
    caja(ax, 3.2, 5.4, 3.0, 2.1, "Streamlit Community Cloud", "app_streamlit.py\nChat · Foto · Catálogo\nMonitoreo · Acerca de\nModo respaldo (solo texto)", AZUL)
    caja(ax, 6.9, 5.6, 2.3, 1.7, "Cloudflare Tunnel", "cloudflared\nURL pública HTTPS\n*.trycloudflare.com", NAR, "#fdf0e6")
    caja(ax, 9.8, 5.0, 3.0, 2.7, "API REST Flask (PC local)", "api.py · waitress :5000\n/chat  /agent  /predict-image\n/catalogo  /metrics  /feedback\nValidación · rate limit\nAPI key opcional", AZUL)

    flecha(ax, (2.6, 6.45), (3.2, 6.45), "HTTPS", off=(0, 0.15))
    flecha(ax, (6.2, 6.45), (6.9, 6.45), "requests\nJSON / multipart", off=(0, 0.2))
    flecha(ax, (9.2, 6.45), (9.8, 6.45), "localhost", off=(0, 0.15))

    # agente
    caja(ax, 3.2, 1.6, 6.6, 3.0, "Agente híbrido (mosaicobot/agente.py)", "", VER, "#eaf5ee", fs=11)
    caja(ax, 3.45, 2.55, 2.8, 1.55, "Capa reactiva", "Reglas condición→acción\nentrada vacía/larga · tarjeta\npide humano · despedida", VER, "white", fs=9.5)
    caja(ax, 6.75, 2.55, 2.8, 1.55, "Capa deliberativa", "Memoria de sesión (carrito,\nestado, última clase visual)\nplan → elige herramientas", VER, "white", fs=9.5)
    flecha(ax, (6.25, 3.3), (6.75, 3.3), "si ninguna\nregla aplica", color=VER, off=(0, 0.25))
    ax.text(6.5, 1.85, "Traza de decisión (explicabilidad) → respuesta + intención + confianza + herramientas",
            ha="center", fontsize=8, color=VER, style="italic")
    flecha(ax, (10.3, 5.0), (9.8, 4.3), "procesar(sesión,\nmensaje, imagen)", color=AZUL, off=(-0.9, 0.1))

    # herramientas
    hy = 0.15
    caja(ax, 0.2, hy, 2.5, 1.2, "Clasificador NLP", "TF-IDF + LinearSVC\ncalibrado (.joblib)", AZUL, fs=9)
    caja(ax, 2.9, hy, 2.5, 1.2, "Clasificador visual", "ResNet50 + reg. logística\nTFLite float16 (47 MB)", AZUL, fs=9)
    caja(ax, 5.6, hy, 2.3, 1.2, "Catálogo", "71 SKU (CSV)\nbúsqueda difusa", AZUL, fs=9)
    caja(ax, 8.1, hy, 2.0, 1.2, "Carrito / PDF", "pre-orden, folio\ncatálogo PDF", AZUL, fs=9)
    caja(ax, 10.3, hy, 2.5, 1.2, "Asesor humano", "escalamiento\n(supervisión humana)", NAR, "#fdf0e6", fs=9)
    for x in (1.45, 4.15, 6.75, 9.1, 11.55):
        flecha(ax, (6.5, 1.6), (x, 1.35), color="#8a94a6", estilo="-|>")

    caja(ax, 10.2, 2.0, 2.6, 2.4, "Monitoreo", "monitoreo.py\nlatencia p50/p95\nerrores 4xx/5xx\nconfianza texto/visión\nlogs/eventos.jsonl\n(datos enmascarados)", GRIS, "#f4f6fa", fs=9)
    flecha(ax, (9.8, 3.1), (10.2, 3.1), color=GRIS, ls="--")
    fig.savefig(OUT / "arquitectura_mosaicobot.png", dpi=170, bbox_inches="tight")


def flujo_agente():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis("off")
    ax.text(6, 6.4, "Flujo de coordinación del agente (un turno)", ha="center", fontsize=14, weight="bold", color=AZUL)
    pasos = [
        (0.2, 4.6, "1. Percepción", "texto y/o foto\n+ id de sesión"),
        (2.6, 4.6, "2. Reglas reactivas", "¿vacío / largo / tarjeta /\npide humano / despedida?"),
        (5.0, 4.6, "3. Visión (si hay foto)", "clase + confianza\n≥ 0.50 → guarda en memoria"),
        (7.4, 4.6, "4. NLP", "intención + confianza\numbral 0.40 (0.25 si ≤2 palabras)"),
        (9.8, 4.6, "5. Contexto", "estado de la sesión\najusta la intención"),
    ]
    for x, y, t, s in pasos:
        caja(ax, x, y, 2.1, 1.4, t, s, AZUL, fs=9.5)
    for i in range(4):
        flecha(ax, (pasos[i][0] + 2.1, 5.3), (pasos[i + 1][0], 5.3))
    caja(ax, 2.6, 2.4, 2.1, 1.3, "Respuesta inmediata", "advertir · escalar ·\ndespedir", VER, "#eaf5ee", fs=9)
    flecha(ax, (3.65, 4.6), (3.65, 3.7), "regla aplica", color=VER, off=(0.55, 0))
    caja(ax, 5.0, 2.2, 6.9, 1.7, "6. Plan y herramientas", "precio/catálogo → catálogo (filtrado por clase visual)   ·   pedido → carrito\n"
         "confirmar → folio + pide datos de envío   ·   catálogo_pdf → generar PDF\n"
         "asesor / mayoreo → humano   ·   confianza baja → aclarar; 2 seguidas → humano", VER, "#eaf5ee", fs=9.5)
    flecha(ax, (10.85, 4.6), (10.85, 3.9))
    caja(ax, 3.0, 0.2, 6.0, 1.3, "7. Memoria + traza + monitoreo", "actualiza carrito/estado · guarda traza de decisión ·\nregistra latencia, confianza y frases no entendidas", GRIS, "#f4f6fa", fs=9.5)
    flecha(ax, (8.4, 2.2), (7.0, 1.5))
    flecha(ax, (3.65, 2.4), (4.5, 1.5))
    fig.savefig(OUT / "flujo_agente.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    arquitectura()
    flujo_agente()
    print("Diagramas guardados en", OUT)
