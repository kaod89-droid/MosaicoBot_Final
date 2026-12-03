# 🧀 MosaicoBot v3 — Proyecto Final

Aplicación web inteligente para **Casa Mosaico** (distribuidora B2B de lácteos). Integra:

- **NLP**: clasificador de 23 intenciones (TF-IDF + LinearSVC calibrado).
- **Visión por computadora**: clasifica fotos en crema / mantequilla / queso (ResNet50 + regresión logística, exportado a TFLite float16).
- **Agente híbrido**: capa reactiva (reglas) + capa deliberativa (memoria de sesión y uso de herramientas: catálogo, carrito, PDF, asesor humano).
- **API REST Flask** + **interfaz Streamlit** + **monitoreo** (latencia, errores, confianza).

Maestría en Inteligencia Artificial · Universidad Tecmilenio · Desarrollo de aplicaciones con inteligencia artificial.
Autor: Kenny Alejandro Ortega Domínguez.

## Enlaces
- App pública (Streamlit Cloud): `PEGA_AQUI_TU_URL`
- Video de demostración: `PEGA_AQUI_TU_URL`

## Arquitectura
```
Cliente ──HTTPS──> Streamlit Cloud (app_streamlit.py)
                        │ requests (JSON / multipart)
                        ▼
                 Cloudflare Tunnel (URL *.trycloudflare.com)
                        │
                        ▼
              API Flask en mi PC (api.py, puerto 5000)
                        │
              Agente híbrido (mosaicobot/agente.py)
     ┌──────────┬───────────┼─────────┬───────────┐
   NLP      Visión TFLite  Catálogo  Carrito/PDF  Asesor humano
```
![Arquitectura](reports/figuras/arquitectura_mosaicobot.png)

## Estructura
```
api.py                  API REST Flask
app_streamlit.py        Interfaz web
mosaicobot/             Paquete: config, nlp, vision, catalogo, agente, monitoreo
entrenar_texto.py       Limpia el dataset, evalúa (CV 5-fold) y guarda models/modelo_texto.joblib
entrenar_vision.py      Reentrena visión v3 (leave-one-image-out) y exporta el .tflite
evaluar_vision.py       Evalúa un modelo de visión con las fotos (y compara .keras vs .tflite)
evaluar_agente.py       Compara NLP solo vs. agente híbrido
pruebas_funcionales.py  20 casos de punta a punta + prueba de carga -> reports/evidencia_pruebas.md
tests/                  Pruebas automáticas (pytest)
data/                   Catálogo (71 SKU), dataset de intenciones, stopwords
models/                 modelo_texto.joblib (0.9 MB) y mosaico_vision_v3_fp16.tflite (47 MB)
reports/                Métricas (JSON), figuras y capturas
```

## Correr en local (Windows, PowerShell)
> TensorFlow todavía no tiene versión para Python 3.14: usa **Python 3.12 o 3.13** para la API.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
python api.py                         # terminal 1 -> http://localhost:5000/health
streamlit run app_streamlit.py        # terminal 2 -> http://localhost:8501
python -m pytest -q                   # pruebas automáticas
python pruebas_funcionales.py         # evidencia de pruebas (con la API encendida)
```

## Publicar
1. `cloudflared tunnel --url http://localhost:5000` → copia la URL `https://….trycloudflare.com`.
2. En Streamlit Community Cloud: *Create app* → repo → `app_streamlit.py` → *Advanced settings*: Python 3.12 y en **Secrets** `MOSAICO_API_URL = "https://….trycloudflare.com"`.
3. Si la API está apagada, la app entra en **modo respaldo** (solo texto).

## Resultados principales
| Componente | Métrica | Valor |
|---|---|---|
| NLP (721 frases, 23 intenciones) | Accuracy CV 5-fold | 0.728 ± 0.037 |
| NLP | F1-macro CV 5-fold | 0.741 ± 0.037 |
| Agente híbrido (reglas + NLP), hold-out | F1-macro | 0.793 (vs 0.752 solo NLP) |
| Visión v3 (23 fotos) | Accuracy leave-one-image-out | 0.70 |
| Visión v2 (Avance 2) | Accuracy con las mismas fotos | 0.09 (predecía "crema" siempre) |
| API | Latencia /chat p50 / p95 | ~17 ms / ~119 ms |
| API | Latencia /predict-image | ~100–130 ms |
| Pruebas funcionales | Casos que pasan | 18/20 (2 limitaciones documentadas) |

## Uso de IA
Este proyecto se desarrolló con apoyo de Claude (Anthropic) como asistente de programación y redacción. Las decisiones, la validación y la responsabilidad del resultado son del autor.
