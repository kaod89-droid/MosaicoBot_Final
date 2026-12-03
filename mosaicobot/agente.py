# -*- coding: utf-8 -*-
"""
Agente inteligente HÍBRIDO de MosaicoBot (Tema 11).

¿Por qué híbrido y no solo reactivo o solo deliberativo?
- Un agente REACTIVO (reglas condición -> acción) es rápido y predecible.
  Lo uso para lo que no debe depender de un modelo: validar la entrada,
  detectar datos sensibles, escalar cuando el cliente pide un humano y
  despedirse (el modelo de texto confunde "ok gracias, bye" con
  confirmar_pedido / agradecimiento, lo vi en la matriz de confusión).
- Un agente DELIBERATIVO mantiene un estado interno (memoria de la sesión:
  carrito, perfil, último producto visto en foto) y decide qué herramienta
  usar para cumplir la meta del cliente (cotizar, armar pedido, conseguir
  catálogo). Es más lento pero entiende el contexto.

Ciclo del agente (percepción -> razonamiento -> acción -> memoria):
1. Percibe: texto y/o imagen.
2. Capa reactiva: si alguna regla aplica, responde de inmediato.
3. Capa deliberativa: usa las herramientas (clasificador de texto,
   clasificador visual, catálogo, carrito, PDF, asesor humano), combina sus
   salidas y arma un plan.
4. Actualiza la memoria y deja una TRAZA de qué decidió y por qué
   (explicabilidad y trazabilidad, Tema 12).
"""
import datetime as dt
import random
import re
import time
import uuid

from .catalogo import CATEGORIAS_POR_CLASE_VISUAL, Catalogo
from .nlp import normalizar
from . import config

RESPUESTAS = {
    "saludo": "¡Hola! Bienvenido a Casa Mosaico 🧀. ¿En qué te puedo ayudar?",
    "despedida": "¡Hasta luego! Fue un placer atenderte. Éxito en tu negocio.",
    "agradecimiento": "¡Con gusto, para eso estamos! ¿Necesitas algo más?",
    "ayuda": ("Puedo ayudarte con: catálogo y precios, identificar un producto con una foto, "
              "armar tu pedido, entregas, formas de pago y conservación. "
              "Si prefieres, te comunico con un asesor."),
    "precio": "Para darte el precio exacto, dime qué producto te interesa (o mándame una foto).",
    "info_producto": "Con gusto te doy información. ¿Qué producto te interesa?",
    "entrega": "Hacemos entregas en Querétaro, Guanajuato, Puebla y CDMX.",
    "conservacion": ("Mantén cremas, mantequillas y quesos frescos entre 0 °C y 4 °C. "
                     "Los quesos maduros aguantan un poco más, pero siempre en refrigeración. "
                     "¿De qué producto quieres saber?"),
    "pago_factura": "Aceptamos transferencia y efectivo. Sí emitimos factura (CFDI).",
    "asesor": "Te comunico con {asesor}. En breve te contactan por este medio.",
    "hacer_pedido": "¡Va! ¿Qué producto necesitas? Puedes decirme el nombre o el código (ej. P002).",
    "muestra": "Con gusto te mandamos una muestra para que valides la calidad. ¿Qué producto quieres probar?",
    "promocion": "Tenemos promociones en productos seleccionados. ¿Te interesa alguna línea en especial?",
    "precio_por_kg": "El precio por kilo varía según el producto. ¿Cuál te interesa?",
    "cobertura_zona": "Cubrimos Querétaro, Guanajuato, Puebla y CDMX. ¿De qué ciudad nos escribes?",
    "consumo_mayor": "Para volúmenes de mayoreo te comunico con {asesor} para darte precio especial.",
    "producto_no_disponible": "Ese producto no está en el catálogo actual. ¿Te ayudo con algo similar?",
    "frecuencia_entrega": "Nuestras rutas son semanales o quincenales según la zona. ¿De qué ciudad nos escribes?",
    None: ("Disculpa, no logré entenderte 😅. ¿Quieres ver el *catálogo*, cotizar un *precio*, "
           "hacer un *pedido* o hablar con un *asesor*?"),
}

RESPUESTA_IMAGEN = {
    "crema": "Por la foto parece una **crema**. Estas son algunas opciones del catálogo:",
    "mantequilla": "Por la foto parece una **mantequilla**. Estas son algunas opciones:",
    "queso": "Por la foto parece un **queso**. Estas son algunas opciones:",
}

# ---------------- Reglas de la capa reactiva ----------------
_PIDE_HUMANO = re.compile(r"\b(asesor|humano|persona real|agente humano|ejecutivo|vendedor|"
                          r"queja|reclamo|hablar con alguien)\b")
_DESPEDIDA = re.compile(r"\b(adios|bye|hasta luego|hasta pronto|hasta la proxima|nos vemos|"
                        r"chao|chau|me despido|buenas noches)\b")
_TARJETA = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_SKU = re.compile(r"\bP\d{3}\b", re.IGNORECASE)
_CANTIDAD = re.compile(r"\b(\d{1,4})\b")
_AFIRMACION = re.compile(r"^(si|sí|ese|esa|ok|va|sale|claro|de acuerdo|confirmo)\b")


class Sesion:
    """Memoria de corto plazo del agente (una por cliente)."""

    def __init__(self, sesion_id: str = None):
        self.id = sesion_id or uuid.uuid4().hex[:12]
        self.creada = time.time()
        self.ultima_actividad = time.time()
        self.estado = None            # en qué paso de la conversación vamos
        self.sku_en_proceso = None
        self.carrito = {}             # {sku: cantidad}
        self.perfil = None            # giro del negocio (solo si el cliente lo da)
        self.ultima_clase_visual = None
        self.fallos_seguidos = 0      # mensajes seguidos que no entendí
        self.historial = []           # últimos turnos (máx. 20)

    def expirada(self) -> bool:
        return time.time() - self.ultima_actividad > config.MINUTOS_EXPIRACION_SESION * 60

    def resumen(self) -> dict:
        return {"id": self.id, "estado": self.estado, "carrito": dict(self.carrito),
                "ultima_clase_visual": self.ultima_clase_visual, "perfil": self.perfil,
                "turnos": len(self.historial)}


class AgenteMosaico:
    def __init__(self, clasificador_texto, catalogo: Catalogo = None, clasificador_visual=None,
                 monitor=None):
        self.texto = clasificador_texto
        self.vision = clasificador_visual
        self.catalogo = catalogo or Catalogo()
        self.monitor = monitor

    # ================================================================ API pública
    def procesar(self, sesion: Sesion, mensaje: str = None, imagen=None) -> dict:
        """Punto de entrada único: texto, imagen o ambos (multimodal)."""
        inicio = time.perf_counter()
        sesion.ultima_actividad = time.time()
        r = {"respuesta": "", "intencion": None, "confianza_texto": None, "vision": None,
             "capa": None, "herramientas": [], "traza": [], "productos": [],
             "ofrecer_pdf": False, "escalado": False, "baja_confianza": False}
        mensaje = (mensaje or "").strip()

        try:
            if not self._capa_reactiva(sesion, mensaje, imagen is not None, r):
                self._capa_deliberativa(sesion, mensaje, imagen, r)
        except Exception as e:  # nunca dejo al cliente sin respuesta
            r["respuesta"] = ("Tuve un problema interno procesando tu mensaje. "
                              f"Ya quedó registrado; si es urgente te comunico con {config.CONTACTO_ASESOR}.")
            r["capa"] = "error"
            r["traza"].append(f"Excepción: {type(e).__name__}: {e}")
            if self.monitor:
                self.monitor.evento("error_agente", sesion=sesion.id, error=repr(e))

        r["sesion"] = sesion.resumen()
        r["latencia_ms"] = round((time.perf_counter() - inicio) * 1000, 1)
        sesion.historial.append({"t": dt.datetime.now().isoformat(timespec="seconds"),
                                 "usuario": mensaje[:200], "imagen": imagen is not None,
                                 "bot": r["respuesta"][:300], "intencion": r["intencion"]})
        sesion.historial = sesion.historial[-20:]
        if self.monitor:
            self.monitor.registrar_resultado(r)
            self.monitor.evento("turno", sesion=sesion.id, mensaje=mensaje, intencion=r["intencion"],
                                confianza=r["confianza_texto"], capa=r["capa"],
                                herramientas=r["herramientas"],
                                clase_visual=(r["vision"] or {}).get("clase"),
                                latencia_ms=r["latencia_ms"])
        return r

    # ================================================================ capa reactiva
    def _capa_reactiva(self, s: Sesion, msg: str, hay_imagen: bool, r: dict) -> bool:
        """Reglas condición -> acción. Regresa True si ya respondió."""
        norm = normalizar(msg)
        if not msg and not hay_imagen:
            return self._responde(r, "reactiva", "Mándame un mensaje o una foto del producto 🙂",
                                  "R0: entrada vacía")
        if len(msg) > config.MAX_CARACTERES_MENSAJE:
            return self._responde(r, "reactiva",
                                  f"Tu mensaje es muy largo (máx. {config.MAX_CARACTERES_MENSAJE} "
                                  "caracteres). ¿Me lo resumes?", "R1: mensaje demasiado largo")
        if _TARJETA.search(msg):
            return self._responde(r, "reactiva",
                                  "⚠️ Por tu seguridad no compartas números de tarjeta ni datos "
                                  "bancarios en el chat. Un asesor te dará los datos de pago por un "
                                  "canal oficial. No guardé ese número.", "R2: dato sensible detectado")
        if msg and _PIDE_HUMANO.search(norm):
            r["escalado"] = True
            r["intencion"] = "asesor"
            r["herramientas"].append("asesor_humano")
            return self._responde(r, "reactiva",
                                  RESPUESTAS["asesor"].format(asesor=config.CONTACTO_ASESOR),
                                  "R3: el cliente pidió un humano -> escalar")
        if msg and not hay_imagen and _DESPEDIDA.search(norm) and len(norm.split()) <= 8:
            s.estado = None
            r["intencion"] = "despedida"
            return self._responde(r, "reactiva", RESPUESTAS["despedida"], "R4: despedida por regla")
        return False

    # ================================================================ capa deliberativa
    def _capa_deliberativa(self, s: Sesion, msg: str, imagen, r: dict):
        r["capa"] = "deliberativa"
        clase = None

        # ---- Herramienta 1: clasificador visual ----
        if imagen is not None:
            clase = self._usar_vision(s, imagen, r)
            if not msg:
                return self._responder_solo_imagen(s, clase, r)

        # ---- Herramienta 2: clasificador de intenciones ----
        pred = self.texto.predecir(msg)
        intencion = pred["intencion"]
        r["confianza_texto"] = pred["confianza"]
        r["herramientas"].append("clasificador_texto")
        r["traza"].append(f"NLP: {pred['intencion_cruda']} ({pred['confianza']:.0%}, umbral "
                          f"{pred['umbral_aplicado']:.2f}) top3={pred['top3']}")

        sku = (_SKU.search(msg).group(0).upper() if _SKU.search(msg) else None)
        if sku and sku not in self.catalogo.skus:
            sku = None
        cantidad = self._extraer_cantidad(msg, sku)
        norm = normalizar(msg)

        # ---- Reglas de contexto (memoria de la conversación) ----
        intencion = self._ajustar_por_contexto(s, intencion, sku, cantidad, norm, r)
        r["intencion"] = intencion

        # Si con la foto ya sé la categoría, la uso para desambiguar el texto
        clase = clase or s.ultima_clase_visual

        # ---- Plan según la meta del cliente ----
        if s.estado == "esperando_datos_envio" and intencion not in ("cancelar_pedido", "ver_pedido"):
            s.estado = None
            r["intencion"] = "datos_envio"
            r["traza"].append("Memoria: estaba esperando datos de envío -> los paso al asesor")
            return self._set(r, "✅ ¡Gracias! Registré tus datos de entrega. Un asesor te confirma la "
                                "ruta y el horario. ¿Te ayudo con algo más?")
        if intencion is None:
            return self._no_entendi(s, msg, pred, r)
        s.fallos_seguidos = 0
        if intencion == "saludo":
            return self._set(r, RESPUESTAS["saludo"] + " Puedes escribirme o mandarme una foto del "
                                "producto que buscas.")
        if intencion in ("asesor", "consumo_mayor"):
            r["escalado"] = True
            r["herramientas"].append("asesor_humano")
            return self._set(r, RESPUESTAS[intencion].format(asesor=config.CONTACTO_ASESOR))
        if intencion == "catalogo_pdf":
            r["ofrecer_pdf"] = True
            r["herramientas"].append("generar_pdf")
            return self._set(r, "📄 ¡Claro! Generé el catálogo B2B con precios vigentes. "
                                "Lo puedes descargar con el botón de abajo.")
        if intencion == "muestra":
            s.estado = "esperando_producto_muestra"
            return self._set(r, RESPUESTAS["muestra"])
        if intencion == "hacer_pedido":
            return self._flujo_pedido(s, sku, cantidad, msg, clase, r)
        if intencion == "ver_pedido":
            return self._set(r, self._texto_carrito(s) or "Tu carrito está vacío. ¿Qué producto buscas?")
        if intencion == "confirmar_pedido":
            return self._confirmar(s, r)
        if intencion == "cancelar_pedido":
            s.carrito.clear()
            s.estado = None
            return self._set(r, "Listo, cancelé tu pedido y vacié el carrito. ¿Te ayudo con algo más?")
        if intencion in ("precio", "info_producto", "catalogo", "precio_por_kg", "promocion") or sku:
            return self._consultar_catalogo(s, msg, intencion, sku, clase, r)
        return self._set(r, RESPUESTAS.get(intencion, RESPUESTAS[None]))

    # ---------------------------------------------------------------- herramientas
    def _usar_vision(self, s: Sesion, imagen, r: dict):
        r["herramientas"].append("clasificador_visual")
        if self.vision is None or not self.vision.disponible:
            r["traza"].append("Visión no disponible en este entorno")
            r["vision"] = {"disponible": False}
            return None
        v = self.vision.predecir(imagen)
        r["vision"] = v
        r["traza"].append(f"Visión: {v['clase_cruda']} ({v['confianza']:.0%}) "
                          f"probs={v['probabilidades']} backend={v['backend']}")
        if v["clase"]:
            s.ultima_clase_visual = v["clase"]
        return v["clase"]

    def _responder_solo_imagen(self, s: Sesion, clase, r: dict):
        r["intencion"] = "identificar_producto"
        v = r.get("vision") or {}
        if v.get("disponible") is False:
            return self._set(r, "Ahorita no puedo analizar fotos (el modelo de visión no está "
                                "cargado). Escríbeme el nombre del producto y te ayudo.")
        if clase is None:
            r["baja_confianza"] = True
            return self._set(r, f"No estoy seguro de qué producto es (confianza "
                                f"{v.get('confianza', 0):.0%}). ¿Es crema, mantequilla o queso? "
                                "Así te muestro las opciones correctas.")
        productos = self.catalogo.por_clase_visual(clase, limite=6)
        r["productos"] = productos
        r["herramientas"].append("catalogo")
        lineas = "\n".join(f"• {Catalogo.formatear(p)}" for p in productos)
        return self._set(r, f"{RESPUESTA_IMAGEN[clase]}\n{lineas}\n\n¿Cuál te interesa? "
                            "Si no es lo que buscabas, dime y lo corrijo.")

    def _consultar_catalogo(self, s, msg, intencion, sku, clase, r):
        r["herramientas"].append("catalogo")
        if sku:
            resultados = [self.catalogo.por_sku(sku)]
        else:
            resultados = self.catalogo.buscar(msg, clase_visual=clase)
            if not resultados and clase:
                r["traza"].append(f"Sin coincidencias de texto -> uso la clase visual '{clase}'")
                resultados = self.catalogo.por_clase_visual(clase, limite=6)
        if not resultados:
            if intencion == "catalogo":
                cats = "\n".join(f"• {c}" for c in self.catalogo.categorias())
                r["ofrecer_pdf"] = True
                return self._set(r, f"Manejamos estas líneas:\n{cats}\n\n¿Cuál quieres explorar? "
                                    "También puedes descargar el catálogo completo en PDF.")
            return self._set(r, RESPUESTAS.get(intencion) or RESPUESTAS["producto_no_disponible"])
        r["productos"] = resultados
        if len(resultados) == 1:
            s.sku_en_proceso = resultados[0]["SKU"]
            s.estado = "esperando_seleccion_sku"
            return self._set(r, f"• {Catalogo.formatear(resultados[0])}\n\n¿Te lo agrego al pedido? "
                                "Dime cuántas piezas.")
        s.estado = "esperando_seleccion_sku"
        lineas = "\n".join(f"• {Catalogo.formatear(p)}" for p in resultados)
        return self._set(r, f"Encontré estas opciones:\n{lineas}\n\n¿Cuál te interesa? "
                            "Puedes responder con el código (ej. {}).".format(resultados[0]["SKU"]))

    def _flujo_pedido(self, s, sku, cantidad, msg, clase, r):
        r["herramientas"].append("carrito")
        sku = sku or (s.sku_en_proceso if s.estado in ("esperando_cantidad",
                                                        "esperando_seleccion_sku") else None)
        if sku and cantidad:
            item = self.catalogo.por_sku(sku)
            s.carrito[sku] = s.carrito.get(sku, 0) + cantidad
            s.estado, s.sku_en_proceso = None, None
            return self._set(r, f"✅ Agregué {cantidad} x {item['Producto']} a tu carrito.\n\n"
                                "¿Algo más o quieres *confirmar pedido*?")
        if sku:
            item = self.catalogo.por_sku(sku)
            s.estado, s.sku_en_proceso = "esperando_cantidad", sku
            return self._set(r, f"Perfecto, {item['Producto']}. ¿Cuántas piezas necesitas?")
        # No sé el producto todavía: intento encontrarlo en el mensaje
        resultados = self.catalogo.buscar(msg, clase_visual=clase)
        if len(resultados) == 1:
            s.sku_en_proceso = resultados[0]["SKU"]
            if cantidad:
                return self._flujo_pedido(s, s.sku_en_proceso, cantidad, msg, clase, r)
            s.estado = "esperando_cantidad"
            return self._set(r, f"Perfecto, {resultados[0]['Producto']}. ¿Cuántas piezas necesitas?")
        if resultados:
            r["productos"] = resultados
            s.estado = "esperando_seleccion_sku"
            lineas = "\n".join(f"• {Catalogo.formatear(p)}" for p in resultados)
            return self._set(r, f"Para tu pedido encontré:\n{lineas}\n\n¿Cuál quieres? "
                                "Respóndeme con el código y la cantidad (ej. P002 3).")
        s.estado = "esperando_producto"
        return self._set(r, RESPUESTAS["hacer_pedido"])

    def _texto_carrito(self, s: Sesion):
        if not s.carrito:
            return None
        lineas, total = [], 0.0
        for sku, cant in s.carrito.items():
            item = self.catalogo.por_sku(sku)
            subtotal = float(item["Precio_MXN"]) * cant
            total += subtotal
            lineas.append(f"• {cant} x [{sku}] {item['Producto']} — ${subtotal:,.2f}")
        return "🛒 Tu carrito:\n" + "\n".join(lineas) + f"\n\nTotal estimado: **${total:,.2f} MXN**"

    def _confirmar(self, s: Sesion, r: dict):
        if not s.carrito:
            return self._set(r, "Tu carrito está vacío, no hay nada que confirmar todavía.")
        r["herramientas"].append("carrito")
        resumen = self._texto_carrito(s)
        folio = f"CM-{random.randint(1000, 9999)}"
        s.carrito.clear()
        s.estado = "esperando_datos_envio"
        r["folio"] = folio
        return self._set(r, f"✅ **Pedido registrado (folio {folio})**\n\n{resumen}\n\n"
                            "Es una pre-orden: un asesor confirma existencias y precio final. "
                            "Para coordinar la entrega escríbeme el nombre del negocio, la ciudad y el C.P.")

    # ---------------------------------------------------------------- contexto
    def _ajustar_por_contexto(self, s, intencion, sku, cantidad, norm, r):
        """La parte 'deliberativa' que usa la memoria. Es lo que en el Avance 2
        llamé 'rescates' de la máquina de estados, ahora ordenado."""
        original = intencion
        if s.estado == "esperando_cantidad" and cantidad:
            intencion = "hacer_pedido"
        elif s.estado == "esperando_seleccion_sku" and (sku or (_AFIRMACION.match(norm) and s.sku_en_proceso)):
            intencion = "hacer_pedido"
        elif s.estado == "esperando_producto" and intencion in (None, "precio", "info_producto",
                                                                 "catalogo", "confirmar_pedido"):
            intencion = "hacer_pedido"
        elif s.estado == "esperando_producto_muestra" and intencion in (None, "precio", "info_producto",
                                                                         "catalogo", "muestra"):
            resultados = self.catalogo.buscar(norm)
            if resultados:
                s.estado = None
                r["escalado"] = True
                r["herramientas"] += ["catalogo", "asesor_humano"]
                r["productos"] = resultados[:3]
                r["traza"].append("Memoria: esperaba producto para muestra")
                intencion = "muestra_registrada"
        if sku and re.search(r"\b(pedid|quiero|agreg|ponme|mandame)", norm):
            intencion = "hacer_pedido"
        if intencion == "cancelar_pedido" and not s.carrito and s.estado is None:
            r["traza"].append("Regla: 'cancelar' con carrito vacío -> no hay nada que cancelar")
            r["respuesta"] = ("No tienes ningún pedido abierto, así que no hay nada que cancelar. "
                              "¿Buscabas otra cosa? Puedo mostrarte el catálogo o precios.")
        if intencion == "confirmar_pedido" and not s.carrito and s.estado is None:
            # "ok/listo" sin carrito: casi siempre es un cierre o un agradecimiento
            intencion = "agradecimiento"
        if intencion != original:
            r["traza"].append(f"Contexto: {original} -> {intencion} (estado={s.estado})")
        if intencion == "muestra_registrada":
            nombres = ", ".join(p["Producto"] for p in r["productos"])
            r["respuesta"] = (f"✅ Registré tu solicitud de muestra ({nombres}). "
                              f"Un asesor de Casa Mosaico te contacta para coordinar el envío.")
        return intencion

    def _no_entendi(self, s: Sesion, msg: str, pred: dict, r: dict):
        r["baja_confianza"] = True
        s.fallos_seguidos += 1
        if self.monitor:
            self.monitor.guardar_frase_para_aprender(msg, pred["intencion_cruda"], pred["confianza"])
        if s.fallos_seguidos >= 2:
            s.fallos_seguidos = 0
            r["escalado"] = True
            r["herramientas"].append("asesor_humano")
            r["traza"].append("Dos mensajes seguidos sin entender -> escalo con humano")
            return self._set(r, "Creo que no te estoy entendiendo bien y no quiero darte información "
                                f"equivocada. Te comunico con {config.CONTACTO_ASESOR} 🙋.")
        sugerencia = pred["top3"][0][0].replace("_", " ")
        return self._set(r, RESPUESTAS[None] + f"\n\n(¿Quizá te refieres a *{sugerencia}*?)")

    # ---------------------------------------------------------------- utilidades
    @staticmethod
    def _extraer_cantidad(msg: str, sku: str):
        sin_sku = _SKU.sub(" ", msg)
        m = _CANTIDAD.search(sin_sku)
        return int(m.group(1)) if m and 0 < int(m.group(1)) <= 999 else None

    @staticmethod
    def _set(r: dict, texto: str) -> bool:
        if not r["respuesta"]:
            r["respuesta"] = texto
        return True

    @staticmethod
    def _responde(r: dict, capa: str, texto: str, regla: str) -> bool:
        r["capa"] = capa
        r["respuesta"] = texto
        r["traza"].append(regla)
        return True


def productos_por_clase(clase: str) -> list:
    """Atajo usado por la interfaz para explicar el mapeo visión -> catálogo."""
    return CATEGORIAS_POR_CLASE_VISUAL.get(clase, [])
