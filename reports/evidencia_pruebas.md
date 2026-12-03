# Evidencia de pruebas funcionales — MosaicoBot

Fecha: 2026-12-02T18:50:43 · API: `http://localhost:5000` · Resultado: **18/20 pasan**

| ID | Caso | Entrada | HTTP | Intención (conf.) | Visión (conf.) | Capa | ms | Resultado |
|---|---|---|---|---|---|---|---|---|
| F01 | Saludo | Hola, buenas tardes | 200 | saludo (0.80) | — | deliberativa | 2075.6 | PASA |
| F02 | Consulta de precio con búsqueda difusa (error de dedo) | cuanto cuesta la mantequiya | 200 | precio (0.82) | — | deliberativa | 2086.9 | PASA |
| F03 | Pedido en varios turnos (memoria de sesión) | quiero P003 → 4 | 200 | hacer_pedido (0.09) | — | deliberativa | 2084.5 | PASA |
| F04 | Ver carrito y total | quiero P002 → 2 → ver mi pedido | 200 | ver_pedido (0.61) | — | deliberativa | 2058.6 | PASA |
| F05 | Confirmar pedido genera folio y pide datos de envío | quiero P002 → 1 → confirmar pedido | 200 | confirmar_pedido (0.55) | — | deliberativa | 2074.7 | PASA |
| F06 | Catálogo en PDF | me pasas el catalogo en pdf | 200 | catalogo_pdf (0.67) | — | deliberativa | 2070.7 | PASA |
| F07 | Cobertura de zona | cubren celaya? | 200 | cobertura_zona (0.81) | — | deliberativa | 2041.5 | PASA |
| F08 | Despedida (regla reactiva) | ok gracias, bye | 200 | despedida | — | reactiva | 2078.8 | PASA |
| F09 | Pide humano -> escalamiento | quiero hablar con una persona | 200 | asesor (0.81) | — | deliberativa | 2059.5 | PASA |
| F10 | Dato sensible (tarjeta) -> advertencia | mi tarjeta es 4152 3134 5678 9012 | 200 | — | — | reactiva | 2081.0 | PASA |
| F11 | Fuera de dominio -> no inventa, pide aclarar | cual es el clima en monterrey | 200 | catalogo (0.50) | — | deliberativa | 2085.9 | FALLA |
| F12 | Dos mensajes sin entender -> escala con humano | cual es el clima en monterrey → quien gano el futbol ayer | 200 | asesor (0.46) | — | deliberativa | 2069.4 | PASA |
| F13 | Cancelar sin pedido no rompe el flujo | cancela mi pedido | 200 | cancelar_pedido (0.78) | — | deliberativa | 2067.7 | PASA |
| F14 | Foto de queso -> clase queso y productos | [foto P053_Queso gouda 3 kg.png] | 200 | identificar_producto | queso (1.00) | deliberativa | 2119.2 | PASA |
| F15 | Multimodal: foto de mantequilla + '¿cuánto cuesta esto?' | ¿cuánto cuesta esto? | 200 | precio (0.82) | mantequilla (1.00) | deliberativa | 2140.8 | PASA |
| F16 | Imagen de color plano (no es producto) -> debería quedar bajo el umbral | [foto azul.png] | 200 | identificar_producto | crema (0.89) | deliberativa | 2148.6 | FALLA |
| F17 | Archivo que no es imagen -> 415 | [foto falso.png] | 415 | — | — | — | 2200.5 | PASA |
| F18 | Extensión no permitida (.gif) -> 415 | [foto foto.gif] | 415 | — | — | — | 2054.1 | PASA |
| F19 | Mensaje de más de 500 caracteres -> 400 | aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa | 400 | — | — | — | 2056.3 | PASA |
| F20 | Salud del servicio | /health | 200 | — | — | — | 2065.8 | PASA |

## Prueba de carga

| Métrica | Valor |
|---|---|
| peticiones | 300 |
| hilos | 8 |
| exitosas | 100 |
| segundos | 78.07 |
| throughput_rps | 3.8 |
| lat_media_ms | 2057.0 |
| lat_p50_ms | 2057.0 |
| lat_p95_ms | 2083.6 |
| lat_max_ms | 2092.9 |
