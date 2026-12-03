# -*- coding: utf-8 -*-
"""
Catálogo de Casa Mosaico (herramienta que usa el agente).

El CSV lista_precios_casa_mosaico.csv sigue siendo la única fuente de verdad
de precios: si cambia un precio, se edita el CSV y no se toca el código.
"""
import datetime
import io
import unicodedata

import pandas as pd
from thefuzz import fuzz

from . import config

# Qué categorías del catálogo corresponden a cada clase del modelo de visión
CATEGORIAS_POR_CLASE_VISUAL = {
    "crema": ["Cremas"],
    "mantequilla": ["Mantequillas"],
    "queso": ["Quesos Frescos", "Quesos Semimaduros", "Quesos Maduros", "Quesos Pizzeros"],
}

_PALABRAS_VACIAS = {"cuanto", "cuesta", "precio", "precios", "dime", "los", "las", "el", "la",
                    "de", "del", "que", "para", "quiero", "tienes", "tienen", "productos",
                    "cuales", "son", "me", "das", "un", "una", "por", "favor", "info",
                    "informacion", "sobre", "hay", "manejan", "venden", "kilo", "costo"}


def _sin_acentos(texto: str) -> str:
    return (unicodedata.normalize("NFKD", str(texto).lower())
            .encode("ascii", "ignore").decode("ascii"))


class Catalogo:
    def __init__(self, ruta=config.RUTA_CATALOGO):
        self.df = pd.read_csv(ruta)
        self.df = self.df.rename(columns={"Categoría": "Categoria"})
        self.df["Notas"] = self.df["Notas"].fillna("")
        self.df["Marca"] = self.df["Marca"].fillna("Sin marca")
        self.df["busqueda"] = (self.df["Producto"] + " " + self.df["Marca"] + " "
                               + self.df["Categoria"] + " " + self.df["SKU"]).map(_sin_acentos)
        self.skus = set(self.df["SKU"].str.upper())

    # ------------------------------------------------------------------ consultas
    def por_sku(self, sku: str):
        fila = self.df[self.df["SKU"].str.upper() == str(sku).upper()]
        return None if fila.empty else fila.iloc[0].to_dict()

    def categorias(self) -> list:
        return sorted(self.df["Categoria"].unique())

    def por_clase_visual(self, clase: str, limite: int = 6) -> list:
        cats = CATEGORIAS_POR_CLASE_VISUAL.get(clase, [])
        sub = self.df[self.df["Categoria"].isin(cats)]
        return sub.head(limite).to_dict(orient="records")

    def buscar(self, consulta: str, clase_visual: str = None, limite: int = 7) -> list:
        """
        Búsqueda difusa (tolera errores como 'mantequiya' o 'gauda').
        Si el agente ya sabe por la foto que es 'queso', filtra el catálogo a
        quesos antes de buscar: así la visión ayuda a desambiguar el texto.
        """
        palabras = [p for p in _sin_acentos(consulta).split()
                    if p not in _PALABRAS_VACIAS and len(p) > 2]
        if not palabras:
            return []
        limpia = " ".join(palabras)
        sub = self.df
        if clase_visual in CATEGORIAS_POR_CLASE_VISUAL:
            sub = sub[sub["Categoria"].isin(CATEGORIAS_POR_CLASE_VISUAL[clase_visual])]
        puntajes = sub["busqueda"].map(lambda t: fuzz.partial_ratio(limpia, t))
        candidatos = sub.assign(score=puntajes)
        candidatos = candidatos[candidatos["score"] > 75].sort_values("score", ascending=False)
        if candidatos.empty:
            return []
        mejor = candidatos["score"].iloc[0]
        candidatos = candidatos[mejor - candidatos["score"] <= 5]
        return candidatos.head(limite).drop(columns=["busqueda", "score"]).to_dict(orient="records")

    @staticmethod
    def formatear(item: dict) -> str:
        precio = item.get("Precio_MXN")
        precio_txt = f"${float(precio):,.2f} MXN / {item.get('Unidad', 'PZA')}" \
            if pd.notna(precio) else "Cotizar con asesor"
        nota = f" — {item['Notas']}" if item.get("Notas") else ""
        return f"[{item['SKU']}] {item['Producto']} ({item['Marca']}) — {precio_txt}{nota}"

    # ------------------------------------------------------------------ PDF
    def generar_pdf(self) -> bytes:
        """Mismo catálogo PDF del Avance 2, ahora devuelto en memoria (bytes)
        para que la interfaz lo ofrezca como descarga sin guardar archivos."""
        from fpdf import FPDF
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_fill_color(33, 64, 114)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 15, "Catalogo de Productos - Casa Mosaico", new_x="LMARGIN", new_y="NEXT",
                 align="C", fill=True)
        pdf.set_text_color(100, 100, 100)
        pdf.set_font("Helvetica", "I", 10)
        hoy = datetime.datetime.now().strftime("%d/%m/%Y")
        pdf.cell(0, 10, f"Catalogo B2B - Actualizado al {hoy}", new_x="LMARGIN", new_y="NEXT",
                 align="R")
        for cat in self.categorias():
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(33, 64, 114)
            pdf.cell(0, 10, _sin_acentos(cat).upper(), new_x="LMARGIN", new_y="NEXT", border="B")
            for _, r in self.df[self.df["Categoria"] == cat].iterrows():
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(0, 0, 0)
                txt = _sin_acentos(f"[{r['SKU']}] {r['Producto']} ({r['Marca']})")[:70]
                pdf.cell(135, 7, txt)
                pdf.set_text_color(40, 130, 40)
                pdf.cell(55, 7, f"${float(r['Precio_MXN']):,.2f} / {r['Unidad']}",
                         new_x="LMARGIN", new_y="NEXT", align="R")
            pdf.ln(4)
        buffer = io.BytesIO()
        pdf.output(buffer)
        return buffer.getvalue()
