# -*- coding: utf-8 -*-
"""
Monitoreo de MosaicoBot (Tema 14, Tabla 3: métricas de monitoreo).

Qué mido y por qué:
- Latencia de cada petición (promedio, p50, p95): si sube, el usuario lo siente.
- Errores HTTP 4xx (culpa de la entrada) y 5xx (culpa del sistema).
- Confianza promedio de texto y de visión: si baja con el tiempo puede ser
  señal de que los clientes están escribiendo o mandando fotos distintas a
  las que vio el modelo (data drift).
- Distribución de intenciones y de clases visuales.
- Archivos rechazados, escalamientos a humano y respuestas de baja confianza.
- Uptime, CPU y RAM del proceso.

Todo se guarda en logs/eventos.jsonl (una línea JSON por evento) para poder
analizarlo después con pandas. Antes de guardar enmascaro números largos
(teléfonos, tarjetas) para no guardar datos personales en los logs.
"""
import csv
import datetime as dt
import json
import re
import threading
import time
from collections import Counter, deque

import numpy as np

from . import config

_NUMEROS_LARGOS = re.compile(r"\d[\d\s-]{7,}\d")
_CORREO = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def enmascarar(texto: str, max_len: int = 200) -> str:
    """Quita teléfonos, tarjetas y correos antes de escribir en el log."""
    if texto is None:
        return None
    texto = _NUMEROS_LARGOS.sub("[numero]", str(texto))
    texto = _CORREO.sub("[correo]", texto)
    return texto[:max_len]


class Monitor:
    def __init__(self, ruta_log=None, ventana=2000):
        self.ruta_log = ruta_log or (config.LOGS_DIR / "eventos.jsonl")
        self.inicio = time.time()
        self._lock = threading.Lock()
        self.latencias = deque(maxlen=ventana)          # ms de las últimas N peticiones
        self.latencias_por_ruta = {}
        self.conf_texto = deque(maxlen=ventana)
        self.conf_vision = deque(maxlen=ventana)
        self.peticiones = Counter()
        self.codigos = Counter()
        self.intenciones = Counter()
        self.clases_visuales = Counter()
        self.capas = Counter()
        self.contadores = Counter()  # rechazados, escalamientos, baja_confianza, feedback...

    # ------------------------------------------------------------ registro
    def registrar_peticion(self, ruta: str, codigo: int, ms: float):
        with self._lock:
            self.peticiones[ruta] += 1
            self.codigos[str(codigo)] += 1
            self.latencias.append(ms)
            self.latencias_por_ruta.setdefault(ruta, deque(maxlen=500)).append(ms)

    def registrar_resultado(self, resultado: dict):
        """Recibe la salida del agente y actualiza contadores."""
        with self._lock:
            if resultado.get("intencion"):
                self.intenciones[resultado["intencion"]] += 1
            if resultado.get("confianza_texto") is not None:
                self.conf_texto.append(resultado["confianza_texto"])
            vis = resultado.get("vision") or {}
            if vis.get("confianza") is not None:
                self.conf_vision.append(vis["confianza"])
                self.clases_visuales[vis.get("clase") or "sin_clase"] += 1
            if resultado.get("capa"):
                self.capas[resultado["capa"]] += 1
            if resultado.get("escalado"):
                self.contadores["escalamientos"] += 1
            if resultado.get("baja_confianza"):
                self.contadores["baja_confianza"] += 1

    def contar(self, nombre: str, n: int = 1):
        with self._lock:
            self.contadores[nombre] += n

    def evento(self, tipo: str, **datos):
        """Escribe una línea en logs/eventos.jsonl (trazabilidad)."""
        registro = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "tipo": tipo}
        for k, v in datos.items():
            registro[k] = enmascarar(v) if isinstance(v, str) else v
        try:
            with self._lock, open(self.ruta_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # si no se puede escribir el log, la app debe seguir funcionando

    def guardar_frase_para_aprender(self, texto: str, intencion_cruda: str, confianza: float):
        """Igual que en el Avance 2: lo que el bot no entendió se guarda para
        revisarlo y etiquetarlo a mano (aprendizaje continuo con humano en el ciclo)."""
        ruta = config.RUTA_FRASES_APRENDER
        nueva = not ruta.exists()
        try:
            with self._lock, open(ruta, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if nueva:
                    w.writerow(["fecha", "texto", "intencion_sugerida", "confianza",
                                "intencion_correcta"])
                w.writerow([dt.datetime.now().isoformat(timespec="seconds"), enmascarar(texto),
                            intencion_cruda, confianza, ""])
        except OSError:
            pass

    # ------------------------------------------------------------ resumen
    @staticmethod
    def _stats(valores):
        if not valores:
            return {"n": 0, "promedio": None, "p50": None, "p95": None, "max": None}
        arr = np.array(valores, dtype=float)
        return {"n": int(arr.size), "promedio": round(float(arr.mean()), 2),
                "p50": round(float(np.percentile(arr, 50)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "max": round(float(arr.max()), 2)}

    def resumen(self) -> dict:
        with self._lock:
            total = sum(self.peticiones.values())
            err4 = sum(v for k, v in self.codigos.items() if k.startswith("4"))
            err5 = sum(v for k, v in self.codigos.items() if k.startswith("5"))
            datos = {
                "uptime_segundos": round(time.time() - self.inicio, 1),
                "peticiones_totales": total,
                "peticiones_por_ruta": dict(self.peticiones),
                "codigos_http": dict(self.codigos),
                "tasa_error_4xx": round(err4 / total, 4) if total else 0.0,
                "tasa_error_5xx": round(err5 / total, 4) if total else 0.0,
                "latencia_ms": self._stats(list(self.latencias)),
                "latencia_ms_por_ruta": {r: self._stats(list(v))
                                         for r, v in self.latencias_por_ruta.items()},
                "confianza_texto": self._stats(list(self.conf_texto)),
                "confianza_vision": self._stats(list(self.conf_vision)),
                "intenciones": dict(self.intenciones.most_common()),
                "clases_visuales": dict(self.clases_visuales),
                "capas_agente": dict(self.capas),
                "contadores": dict(self.contadores),
            }
        try:
            import psutil
            proc = psutil.Process()
            datos["recursos"] = {"cpu_porcentaje": psutil.cpu_percent(interval=None),
                                 "ram_proceso_mb": round(proc.memory_info().rss / 2**20, 1),
                                 "ram_sistema_porcentaje": psutil.virtual_memory().percent}
        except Exception:  # psutil es opcional
            datos["recursos"] = None
        return datos
