# 🧀 MosaicoBot v3 — Proyecto Final

Aplicación web inteligente para **Casa Mosaico** (distribuidora B2B de lácteos). Integra:

- **NLP**: clasificador de 23 intenciones (TF-IDF + LinearSVC calibrado).
- **Visión por computadora**: clasifica fotos en crema / mantequilla / queso (ResNet50 + regresión logística, exportado a TFLite float16).
- **Agente híbrido**: capa reactiva (reglas) + capa deliberativa (memoria de sesión y uso de herramientas: catálogo, carrito, PDF, asesor humano).
- **API REST Flask** + **interfaz Streamlit** + **monitoreo** (latencia, errores, confianza).

Maestría en Inteligencia Artificial · Universidad Tecmilenio · Desarrollo de aplicaciones con inteligencia artificial.
Autor: Kenny Alejandro Ortega Domínguez.

## Enlaces
- Repositorio: https://github.com/kaod89-droid/MosaicoBot_Final
- App pública (Streamlit Community Cloud): https://mosaicobotfinal.streamlit.app/
- Video de demostración: _(enlace pendiente)_

## Arquitectura
La app tiene **dos modos**:

- **Modo integrado (el que está publicado):** Streamlit Cloud carga el mismo agente
  (`mosaicobot/agente.py`) dentro de la app. La visión corre con **LiteRT** (`ai-edge-litert`),
  el runtime ligero oficial de TFLite, así que no hace falta TensorFlow completo ni la API local.
  En pruebas locales: ~200 MB de RAM para el modelo y ~80–110 ms por foto.
- **Modo API (desarrollo / pruebas locales):** frontend y backend separados; Streamlit le pide todo
  a la API Flask (`api.py`), que puede exponerse con Cloudflare Tunnel.

Si la API no responde, la app cambia sola al modo integrado.

```
Cliente ──HTTPS──> Streamlit Cloud (app_streamlit.py)
                        │  modo integrado: agente + NLP + visión LiteRT en el mismo proceso
                        │  modo API ↓
                        │ requests (JSON / multipart)
                        ▼
                 Cloudflare Tunnel (URL *.trycloudflare.com)
                        │
                        ▼
              API Flask local (api.py, puerto 5000)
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
> TensorFlow todavía no tiene versión para Python 3.14, por eso la API se corre con **Python 3.12 o 3.13**.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
python api.py                         # terminal 1 -> http://localhost:5000/health
streamlit run app_streamlit.py        # terminal 2 -> http://localhost:8501
python -m pytest -q                   # pruebas automáticas
python pruebas_funcionales.py         # evidencia de pruebas (con la API encendida)
```

## Despliegue
- **Streamlit Community Cloud** (Python 3.12) instala `requirements.txt`, que incluye `ai-edge-litert`.
  En *Secrets* se define `MOSAICO_MODO = "integrado"`, así la app no depende de la API local.
  La barra lateral muestra **Modo integrado** y el motor de visión `tflite-fp16-v3 (litert)`.
- **Modo API (opcional):** `cloudflared tunnel --url http://localhost:5000` publica la API local y su URL
  se define en *Secrets* como `MOSAICO_API_URL` (sin `MOSAICO_MODO`).
- Limitación conocida: la versión gratuita de Streamlit Cloud suspende la app tras ~12 horas sin
  visitas; al abrirla se reactiva en alrededor de un minuto.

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

