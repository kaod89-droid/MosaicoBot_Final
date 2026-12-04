# -*- coding: utf-8 -*-
"""
Módulo de visión por computadora de MosaicoBot.

Usa el mismo modelo ResNet50 con transfer learning del Avance 2
(mosaico_vision_v2.keras, 3 clases: crema, mantequilla, queso).

Problema que encontré al integrar: el archivo .keras pesa 177 MB y GitHub no
acepta archivos de más de 100 MB. La solución fue cuantizar el modelo a
float16 con TensorFlow Lite (Tema 14: "Modelo -> Cuantización -> Reduce
memoria"). El .tflite pesa ~48 MB, cabe en GitHub y da las mismas
predicciones (lo comprobé con las 23 imágenes del dataset, ver reports/).

Al probarlo descubrí que el modelo del Avance 2 predecía "crema" para todo,
por un error de preprocesamiento (ver entrenar_vision.py). Lo reentrené como
versión 3. El preprocesamiento debe ser IDÉNTICO al del entrenamiento.
"""
import io
import threading
import time

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class ErrorImagen(ValueError):
    """Error controlado: la imagen no es válida (formato, tamaño, corrupta)."""


def validar_y_cargar(datos: bytes, nombre: str = "imagen") -> Image.Image:
    """Valida la imagen antes de mandarla al modelo (prevención de errores, Tema 13)."""
    if not datos:
        raise ErrorImagen("No se recibió ninguna imagen.")
    mb = len(datos) / (1024 * 1024)
    if mb > config.MAX_MB_IMAGEN:
        raise ErrorImagen(f"La imagen pesa {mb:.1f} MB; el máximo es {config.MAX_MB_IMAGEN} MB.")
    ext = nombre.rsplit(".", 1)[-1].lower() if "." in nombre else ""
    if ext and ext not in config.EXTENSIONES_IMAGEN:
        raise ErrorImagen(f"Formato .{ext} no permitido. Usa: "
                          f"{', '.join(sorted(config.EXTENSIONES_IMAGEN))}.")
    try:
        img = Image.open(io.BytesIO(datos))
        img.verify()                       # detecta archivos corruptos o disfrazados
        img = Image.open(io.BytesIO(datos))  # verify() deja la imagen inutilizable, la reabro
        img = ImageOps.exif_transpose(img)   # fotos de celular giradas (igual que en el entrenamiento)
        img.thumbnail((640, 640))            # mismo tamaño intermedio que en el entrenamiento
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ErrorImagen("El archivo no es una imagen válida o está dañado.") from e


def preprocesar(img: Image.Image, escalar_01: bool = False) -> np.ndarray:
    """RGB 224x224. El modelo v3 recibe 0-255 (su preprocess_input va adentro);
    el modelo v2 del Avance 2 se entrenó con valores 0-1 (rescale=1/255)."""
    img = img.resize(config.TAMANO_IMAGEN)
    x = np.asarray(img, dtype=np.float32)
    if escalar_01:
        x = x / 255.0
    return np.expand_dims(x, axis=0)


class ClasificadorVisual:
    """Carga perezosa: el modelo se carga una sola vez y se reutiliza."""

    def __init__(self):
        self.backend = None
        self._interprete = None
        self._modelo = None
        self.error_carga = None
        # El intérprete de TFLite NO es seguro entre hilos: con waitress (4 hilos)
        # dos fotos al mismo tiempo lo pueden romper, así que lo protejo con un candado.
        self._lock = threading.Lock()
        self._cargar()

    @staticmethod
    def _interprete_tflite():
        """Busca un intérprete de TFLite, del más ligero al más pesado.

        - ai-edge-litert (LiteRT): runtime oficial de Google, unos 30 MB. Lo uso
          en Streamlit Community Cloud para correr la visión SIN TensorFlow
          completo (que pesa cientos de MB y no cabe cómodo en la nube gratuita).
        - tflite-runtime: el nombre anterior del mismo runtime.
        - tensorflow: el que ya usaba la API en mi computadora.
        Regresa (clase Interpreter, nombre) o (None, None).
        """
        try:
            from ai_edge_litert.interpreter import Interpreter
            return Interpreter, "litert"
        except ImportError:
            pass
        try:
            from tflite_runtime.interpreter import Interpreter
            return Interpreter, "tflite-runtime"
        except ImportError:
            pass
        try:
            import tensorflow as tf
            return tf.lite.Interpreter, "tensorflow"
        except ImportError:
            return None, None

    def _cargar(self):
        if config.RUTA_MODELO_VISION_TFLITE.exists():
            Interprete, nombre = self._interprete_tflite()
            if Interprete is None:
                self.error_carga = ("No hay runtime de TFLite instalado "
                                    "(instala ai-edge-litert o tensorflow).")
                return
            self._interprete = Interprete(model_path=str(config.RUTA_MODELO_VISION_TFLITE))
            self._interprete.allocate_tensors()
            self._entrada = self._interprete.get_input_details()[0]["index"]
            self._salida = self._interprete.get_output_details()[0]["index"]
            self.backend = ("tflite-fp16-v3" if nombre == "tensorflow"
                            else f"tflite-fp16-v3 ({nombre})")
            return
        if config.RUTA_MODELO_VISION_KERAS.exists():
            try:
                import tensorflow as tf
            except ImportError:
                self.error_carga = "TensorFlow no está instalado en este entorno."
                return
            self._modelo = tf.keras.models.load_model(config.RUTA_MODELO_VISION_KERAS)
            self.backend = "keras-v2"
            return
        self.error_carga = ("No encontré el modelo de visión en models/. "
                            "Revisa models/README.md.")

    @property
    def disponible(self) -> bool:
        return self.backend is not None

    def _probabilidades(self, x: np.ndarray) -> np.ndarray:
        if self._interprete is not None:
            with self._lock:
                self._interprete.set_tensor(self._entrada, x)
                self._interprete.invoke()
                return self._interprete.get_tensor(self._salida)[0].copy()
        return self._modelo.predict(x, verbose=0)[0]

    def predecir(self, img: Image.Image) -> dict:
        if not self.disponible:
            raise RuntimeError(self.error_carga or "Modelo de visión no disponible.")
        inicio = time.perf_counter()
        probs = self._probabilidades(preprocesar(img, escalar_01=(self.backend == "keras-v2")))
        ms = (time.perf_counter() - inicio) * 1000
        idx = int(np.argmax(probs))
        confianza = float(probs[idx])
        return {
            "clase": config.CLASES_VISION[idx] if confianza >= config.UMBRAL_IMAGEN else None,
            "clase_cruda": config.CLASES_VISION[idx],
            "confianza": round(confianza, 4),
            "probabilidades": {c: round(float(p), 4) for c, p in zip(config.CLASES_VISION, probs)},
            "latencia_ms": round(ms, 1),
            "backend": self.backend,
        }
