# Modelos

| Archivo | Qué es | Tamaño | ¿En GitHub? |
|---|---|---|---|
| `modelo_texto.joblib` | TF-IDF + LinearSVC calibrado (23 intenciones) | ~0.9 MB | Sí |
| `mosaico_vision_v3_fp16.tflite` | ResNet50 (extractor) + regresión logística, cuantizado a float16 | ~47 MB | Sí |
| `mosaico_vision_v2.keras` | Modelo del Avance 2 (histórico, tenía un error de preprocesamiento) | ~177 MB | **No** (GitHub rechaza archivos >100 MB) |

Para regenerarlos:
```
python entrenar_texto.py
python entrenar_vision.py --carpeta Imagenes_productos
```
Si algún día necesito subir el `.keras`, la opción es adjuntarlo como *Release asset* en GitHub (permite hasta 2 GB por archivo) o usar Git LFS.
