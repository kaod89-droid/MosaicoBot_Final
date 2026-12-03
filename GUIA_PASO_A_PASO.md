# Guía paso a paso — MosaicoBot Proyecto Final

Esta guía es para correr, publicar y entregar el proyecto desde **Windows** con **Visual Studio Code**. Síguela en orden. Cada bloque gris es un comando que se copia y pega en la terminal de VS Code (PowerShell).

> ⏰ Fecha límite: **7 de diciembre, 23:59**. Deja el video y la URL listos al menos un día antes.

---

## 0. Lo que vas a necesitar (instalar una sola vez)

| Programa | Para qué | Cómo |
|---|---|---|
| **Python 3.12** | TensorFlow todavía no funciona con Python 3.14 (el que tienes ahora) | `winget install Python.Python.3.12` o descárgalo de python.org (marca "Add to PATH") |
| **Git** | Subir el código a GitHub | `winget install Git.Git` |
| **cloudflared** | Publicar la API con una URL pública | `winget install --id Cloudflare.cloudflared` |
| **VS Code** + extensión **Python** | Editor | Ya lo tienes |
| Cuenta de **GitHub** | Repositorio | Ya la tienes (kaod89-droid) |

Después de instalar, **cierra y vuelve a abrir VS Code** para que reconozca los programas nuevos. Comprueba:
```powershell
py -3.12 --version
git --version
cloudflared --version
```

---

## 1. Poner la carpeta del proyecto en su lugar

1. La carpeta nueva se llama **`MosaicoBot_Final`**. Te la dejé dentro de `Avance_proyecto_1\MosaicoBot_Proyecto\`. **Muévela fuera** (por ejemplo a `C:\Users\kaod_\Documents\MosaicoBot_Final`), porque `MosaicoBot_Proyecto` ya es un repositorio de git y no conviene meter uno dentro de otro.
2. Copia tu carpeta **`Imagenes_productos`** dentro de `MosaicoBot_Final` (solo para las pruebas; no se sube a GitHub, ya está en `.gitignore`).
3. (Opcional) Copia `mosaico_vision_v2.keras` a `MosaicoBot_Final\models\` si quieres repetir la comparación con el modelo del Avance 2. Tampoco se sube.
4. En VS Code: **File → Open Folder…** y elige `MosaicoBot_Final`.
5. **Unir el modelo de visión** (solo si la carpeta te llegó directo a tu computadora: el archivo de 47 MB viajó partido en dos). Abre una terminal en VS Code y corre:
```powershell
cd models
cmd /c copy /b mosaico_vision_v3_fp16.tflite.parte00+mosaico_vision_v3_fp16.tflite.parte01 mosaico_vision_v3_fp16.tflite
Get-FileHash mosaico_vision_v3_fp16.tflite
del mosaico_vision_v3_fp16.tflite.parte0*
cd ..
```
   El hash debe empezar con **4115B3E4DEAE3C73**. Si coincide, el modelo quedó perfecto.

---

## 2. Crear el entorno virtual e instalar librerías

Abre la terminal en VS Code: **Terminal → New Terminal** (o `` Ctrl+` ``).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-api.txt
```

- Si sale un error rojo de "ejecución de scripts deshabilitada", corre una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y repite la línea `Activate.ps1`.
- Sabrás que el entorno está activo porque la línea empieza con `(.venv)`.
- En VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → elige el que dice `.venv`.
- La instalación tarda varios minutos (TensorFlow pesa ~400 MB).

---

## 3. Correr la API Flask (terminal 1)

```powershell
python api.py
```
Debe decir: `MosaicoBot API v3.0.0 en http://localhost:5000 (waitress, 4 hilos)`.

Prueba en el navegador: <http://localhost:5000/health> → debes ver `"ok": true` y `"backend_vision": "tflite-fp16-v3"`.

📸 **Captura 1**: la terminal con la API corriendo + el navegador con `/health`.

> Esta terminal se queda abierta todo el tiempo. Si la cierras, la API se apaga.

---

## 4. Correr la interfaz Streamlit en local (terminal 2)

Abre otra terminal con el **+** de VS Code (se activa sola la `.venv`; si no, repite `.\.venv\Scripts\Activate.ps1`).
```powershell
streamlit run app_streamlit.py
```
Se abre <http://localhost:8501>. En la barra lateral debe decir **"API en línea"**.

Prueba: "Hola", "¿cuánto cuesta la mantequilla?", "quiero P003", "4", "ver mi pedido", "confirmar pedido". Luego adjunta una foto y escribe "¿cuánto cuesta esto?".

📸 **Captura 2**: el chat funcionando. **Captura 3**: la pestaña Identificar producto con una foto.

---

## 5. Correr las pruebas (terminal 2, con la API encendida)

```powershell
python -m pytest -q
python pruebas_funcionales.py --carga 300 --hilos 8
```
- La primera debe decir `11 passed`.
- La segunda genera `reports\evidencia_pruebas.md`. A mí me dio **18/20**: las 2 fallas (F11 "clima" y F16 "cuadro azul") son limitaciones reales que expliqué en el documento. Para la prueba de carga arranca la API con el límite desactivado: en la terminal 1, `Ctrl+C` y luego `$env:MOSAICO_LIMITE_POR_MINUTO=100000; python api.py`.

📸 **Captura 4**: la terminal con `11 passed` y el resumen de pruebas funcionales.

(Opcional, solo si quieres regenerar métricas: `python entrenar_texto.py`, `python evaluar_agente.py`, `python entrenar_vision.py --carpeta Imagenes_productos` — este último tarda ~10 min.)

---

## 6. Subir el código a GitHub

### Opción fácil (desde VS Code)
1. Ícono **Source Control** (barra izquierda, `Ctrl+Shift+G`) → **Publish to GitHub**.
2. Inicia sesión con GitHub si te lo pide.
3. Elige **Public repository** y ponle nombre: `MosaicoBot-ProyectoFinal`.
4. Revisa que en la lista **no** aparezcan `.venv`, `Imagenes_productos` ni archivos `.keras` (el `.gitignore` ya los excluye) → OK.

### Opción con comandos
1. Crea el repo vacío en <https://github.com/new> (nombre `MosaicoBot-ProyectoFinal`, público, **sin** README).
2. En la terminal:
```powershell
git init
git add .
git commit -m "MosaicoBot v3: agente híbrido, API Flask, Streamlit y monitoreo"
git branch -M main
git remote add origin https://github.com/kaod89-droid/MosaicoBot-ProyectoFinal.git
git push -u origin main
```
El archivo `mosaico_vision_v3_fp16.tflite` pesa 47 MB: GitHub lo acepta (el límite es 100 MB); puede salir un aviso amarillo, es normal.

### Cuando cambies algo después
```powershell
git add .
git commit -m "Describe aquí el cambio"
git push
```
(o en VS Code: escribe el mensaje en Source Control → **Commit** → **Sync Changes**). Streamlit Cloud se actualiza solo con cada push.

📸 **Captura 5**: la página del repositorio en GitHub.

---

## 7. Publicar la API con Cloudflare Tunnel (terminal 3)

Con la API corriendo en la terminal 1, abre una tercera terminal:
```powershell
cloudflared tunnel --url http://localhost:5000
```
Busca en el texto un recuadro con una URL así: `https://palabras-raras-123.trycloudflare.com`. **Cópiala.**

Pruébala en el navegador agregando `/health` al final. Si ves `"ok": true`, tu API ya es pública.

⚠️ Importante:
- Esa URL **cambia cada vez** que vuelves a correr `cloudflared`, y deja de funcionar si cierras la terminal o apagas la computadora.
- Mientras grabas el video y mientras la maestra revisa, deja **encendidas** la terminal 1 (API) y la 3 (túnel) y la computadora sin suspender (Configuración → Sistema → Energía → "Nunca" suspender).
- Si la URL cambió, actualízala en Streamlit Cloud (paso 8.3).

📸 **Captura 6**: la terminal con la URL de trycloudflare.

---

## 8. Desplegar la interfaz en Streamlit Community Cloud

### 8.1 Crear la app
1. Entra a <https://share.streamlit.io> → **Continue with GitHub** y autoriza.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository: `kaod89-droid/MosaicoBot-ProyectoFinal` · Branch: `main` · Main file path: `app_streamlit.py`.
4. App URL (opcional): algo como `mosaicobot-casamosaico`.

### 8.2 Advanced settings (¡no te lo saltes!)
- **Python version: 3.12** (el modelo de texto se guardó con scikit-learn 1.9.1; así evitamos problemas con la versión por defecto).
- **Secrets**: pega esto con TU URL del paso 7:
```toml
MOSAICO_API_URL = "https://palabras-raras-123.trycloudflare.com"
```
- **Deploy**. La primera vez tarda 3–5 minutos.

### 8.3 Si cambió la URL del túnel
En <https://share.streamlit.io> → los tres puntos de tu app → **Settings → Secrets** → pega la URL nueva → **Save**. La app se reinicia sola en ~1 minuto.

### 8.4 Comprobar
Abre tu URL `https://….streamlit.app`. La barra lateral debe decir **"API en línea"**. Si dice **"Modo respaldo"**, la URL del secreto está mal o el túnel/API están apagados (el chat sigue funcionando solo con texto).

📸 **Captura 7**: la app en la URL pública `.streamlit.app` con "API en línea". **Captura 8**: la pestaña Monitoreo después de usarla un rato.

Pega tu URL pública y la del repo en el `README.md` y en el documento (sección 9).

---

## 9. Lista de capturas para el documento y las evidencias

Ya te dejé 10 capturas en `reports\capturas\` (tomadas en mi entorno). Además toma tú estas, que solo existen en tu computadora y en la nube:

1. API corriendo + `/health` (paso 3)
2. Pruebas `11 passed` + resumen 18/20 (paso 5)
3. Repositorio en GitHub (paso 6)
4. Terminal de cloudflared con la URL (paso 7)
5. Streamlit Cloud: pantalla de "Your app is in the oven"/despliegue y la app pública funcionando (paso 8)
6. Panel de Secrets (tapa la URL si quieres)
7. La app desde tu celular (abre la URL `.streamlit.app` en el teléfono)

Pégalas en el documento donde está la marca amarilla de la sección 9.

---

## 10. Grabar el video (5 a 10 minutos)

### Herramienta recomendada
- **OBS Studio** (gratis, obsproject.com): graba toda la pantalla y tu cámara en una esquina. Fuente "Captura de pantalla" + "Dispositivo de captura de video" (webcam) + micrófono. Formato mp4, 1080p.
- Alternativa rápida: **Xbox Game Bar** (`Win + Alt + R` para iniciar/detener). Ojo: graba solo una ventana a la vez, no el escritorio.
- Para recortar errores: **Clipchamp** (viene en Windows 11): importa el video, corta con la tijera, exporta 1080p.

### Antes de grabar
- API, túnel y app pública funcionando. Cierra WhatsApp y notificaciones (`Win + N` → No molestar).
- Ten a la mano 2 fotos: una de queso y una de mantequilla.
- Haz la lista de puntos (como dijo la maestra) para "vender" el producto.

### Guion sugerido (~8 min)

| Tiempo | Qué mostrar | Qué decir (en tus palabras) |
|---|---|---|
| 0:00–0:45 | Tú en cámara + portada | Quién eres, Casa Mosaico, el problema (WhatsApp, preguntas repetidas, fotos sin nombre) |
| 0:45–1:45 | Diagrama de arquitectura | Streamlit → Cloudflare → Flask → agente híbrido → NLP, visión, catálogo, asesor |
| 1:45–3:30 | App pública: Chat | Saludo, precio con error de dedo ("mantequiya"), pedido P003 + 4, ver carrito, confirmar con folio. Abre "¿Cómo decidió el agente?" |
| 3:30–4:45 | Foto + "¿cuánto cuesta esto?" y pestaña Identificar producto | Coordinación multimodal; confianza y probabilidades |
| 4:45–5:30 | Reglas reactivas | Número de tarjeta → advertencia; "quiero hablar con una persona" → escala |
| 5:30–6:30 | Pestaña Monitoreo + terminal de la API | Latencia, errores, confianza; la API y el túnel corriendo |
| 6:30–7:30 | Métricas y el error del Avance 2 | 0.73 CV en texto; visión de 0.09 a 0.70 al corregir el preprocesamiento; las 2 fallas honestas |
| 7:30–8:15 | Ética y mejoras | Privacidad, humano en el ciclo, plan de mejoras; cierre |

### Dónde subirlo
GitHub no acepta archivos de más de 100 MB, así que sube el video a **YouTube como "No listado"** o a **Google Drive** con "Cualquier persona con el enlace puede ver". Pega el enlace en el README y en el documento.

---

## 11. Antes de entregar (checklist)

- [ ] Reemplacé todas las marcas amarillas **[Espacio para tu parafraseo y reflexión…]** con mis propias palabras (y les quité el resaltado).
- [ ] Puse las URL de GitHub, app pública y video en el documento (sección 9) y en el README.
- [ ] Pegué mis capturas (sección 9 del documento y anexo).
- [ ] Actualicé el índice en Word (clic derecho → Actualizar campo → Actualizar toda la tabla) y exporté a PDF (**Archivo → Guardar como → PDF**).
- [ ] Revisé que los enlaces de las referencias abran.
- [ ] Mantengo la **declaración de uso de IA** en la portada y en referencias.
- [ ] API + túnel encendidos durante la revisión (o aviso a la maestra que la parte de fotos depende de mi PC; el chat sigue en modo respaldo).

---

## 12. Problemas comunes

| Síntoma | Solución |
|---|---|
| `pip install` falla con tensorflow | Estás en Python 3.14. Borra `.venv` y créalo con `py -3.12 -m venv .venv` |
| `Activate.ps1 no se puede cargar` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `/health` dice `modelo_vision: false` | Falta `models\mosaico_vision_v3_fp16.tflite` o TensorFlow no se instaló |
| Streamlit dice "Modo respaldo" | La API o el túnel están apagados, o el secreto tiene la URL vieja (paso 8.3) |
| `Address already in use` / puerto 5000 ocupado | Ya hay otra API corriendo; ciérrala o usa `$env:PORT=5001; python api.py` (y el túnel a 5001) |
| Streamlit Cloud: error al instalar dependencias | En Settings revisa que Python sea 3.12; mira los logs ("Manage app") |
| Aviso `InconsistentVersionWarning` de scikit-learn | Usa exactamente `scikit-learn==1.9.1` (ya está en requirements.txt) |
| La foto dice "No estoy seguro" | La confianza fue menor a 50 %; prueba con una foto más cercana y con buena luz |
