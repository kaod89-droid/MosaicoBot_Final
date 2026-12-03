// Genera el Documento técnico final (Word). Uso: node generar_documento.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, TableOfContents, Footer,
  Header, PageNumber, TabStopType,
} = require("docx");

const RAIZ = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(RAIZ, "reports", f);
const AZUL = "214072";
const FONT = "Arial";
const ANCHO = 9360; // 6.5 in útiles (Letter, márgenes 1 in)

// --------------------------------------------------------------- helpers
function runs(texto, base = {}) {
  // **negritas** y *cursivas* sencillas
  const partes = texto.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean);
  return partes.map((p) => {
    if (p.startsWith("**")) return new TextRun({ text: p.slice(2, -2), bold: true, ...base });
    if (p.startsWith("*")) return new TextRun({ text: p.slice(1, -1), italics: true, ...base });
    return new TextRun({ text: p, ...base });
  });
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 300 },
  alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t) => new Paragraph({ children: runs(t), numbering: { reference: "vinetas", level: 0 },
  spacing: { after: 60, line: 290 } });
const N = (t) => new Paragraph({ children: runs(t), numbering: { reference: "numeros", level: 0 },
  spacing: { after: 60, line: 290 } });
const MARCA = (t) => new Paragraph({
  children: [new TextRun({ text: `[Espacio para tu parafraseo y reflexión: ${t}]`, italics: true,
    color: "7A4B00", highlight: "yellow" })],
  spacing: { before: 60, after: 160 } });
const SALTO = () => new Paragraph({ children: [new PageBreak()] });

let nFig = 0, nTab = 0;
function FIGURA(archivo, anchoIn, alto, ancho, pie) {
  nFig += 1;
  const w = anchoIn * 96, h = Math.round(w * alto / ancho);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG(archivo)),
        transformation: { width: w, height: h }, altText: { title: pie, description: pie, name: archivo } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figura ${nFig}. `, bold: true, size: 18 }),
        new TextRun({ text: pie, italics: true, size: 18 })] }),
  ];
}
const borde = { style: BorderStyle.SINGLE, size: 4, color: "BFC8D6" };
function TABLA(titulo, filas, anchos) {
  nTab += 1;
  const total = anchos.reduce((a, b) => a + b, 0);
  const tabla = new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: anchos,
    rows: filas.map((f, i) => new TableRow({ tableHeader: i === 0, children: f.map((c, j) => new TableCell({
      width: { size: anchos[j], type: WidthType.DXA },
      borders: { top: borde, bottom: borde, left: borde, right: borde },
      shading: i === 0 ? { fill: AZUL, type: ShadingType.CLEAR, color: "auto" }
        : (i % 2 === 0 ? { fill: "F2F5FA", type: ShadingType.CLEAR, color: "auto" } : undefined),
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ children: runs(String(c), { size: 18, color: i === 0 ? "FFFFFF" : "1F2633",
        bold: i === 0 }) })] })) })) });
  return [new Paragraph({ keepNext: true, spacing: { before: 160, after: 60 },
    children: [new TextRun({ text: `Tabla ${nTab}. `, bold: true, size: 18 }),
      new TextRun({ text: titulo, italics: true, size: 18 })] }), tabla,
    new Paragraph({ spacing: { after: 120 }, children: [] })];
}
const CODIGO = (lineas) => lineas.map((l) => new Paragraph({ spacing: { after: 0 },
  shading: { fill: "F4F6FA", type: ShadingType.CLEAR, color: "auto" },
  children: [new TextRun({ text: l || " ", font: "Consolas", size: 17 })] }));

// --------------------------------------------------------------- contenido
const c = [];

// Portada
c.push(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 120 },
    children: [new TextRun({ text: "Universidad Tecmilenio", bold: true, size: 32, color: AZUL })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Maestría en Inteligencia Artificial", size: 26 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 },
    children: [new TextRun({ text: "Desarrollo de aplicaciones con inteligencia artificial", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Proyecto Final — Documento técnico", size: 28, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 },
    children: [new TextRun({ text: "MosaicoBot: aplicación web inteligente multimodal para la atención comercial B2B de Casa Mosaico",
      size: 34, bold: true, color: AZUL })] }),
  ...["Alumno: Kenny Alejandro Ortega Domínguez", "Matrícula: AL02850326",
    "Profesora: Alma Eliza Guerrero Sánchez", "Diciembre de 2026"].map((t) =>
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: t, size: 24 })] })),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 700 }, children: [
    new TextRun({ text: "Declaración de uso de IA: ", bold: true, size: 18 }),
    new TextRun({ text: "en este proyecto utilicé Claude (Anthropic) como asistente para depurar código, " +
      "organizar la arquitectura y revisar la redacción. Los datos, las pruebas, la validación de resultados " +
      "y las decisiones finales son míos, y declaro esa ayuda en la sección de referencias.", size: 18, italics: true })] }),
  SALTO(),
  new Paragraph({ children: [new TextRun({ text: "Índice", bold: true, size: 30, color: AZUL, font: FONT })],
    spacing: { after: 200 } }),
  new TableOfContents("Índice", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new TextRun({ text: "(Si el índice aparece vacío: clic derecho sobre él → Actualizar campo → Actualizar toda la tabla.)",
    italics: true, size: 16, color: "6B7280" })] }),
  SALTO(),
);

// 1. Introducción
c.push(H1("1. Introducción"),
  P("En Casa Mosaico, la distribuidora de lácteos donde trabajo como gerente comercial, la mayor parte de la atención a clientes pasa por WhatsApp: panaderías, restaurantes y distribuidores preguntan precios, piden el catálogo, mandan fotos de un producto que vieron en otro lado y arman pedidos a cualquier hora. Durante el semestre fui construyendo **MosaicoBot** por partes: en el Avance 1 definí el problema y el chatbot de reglas; en el Avance 2 entrené un clasificador de intenciones y un clasificador de imágenes. Este documento cierra el ciclo: integro todo en una aplicación web que se puede usar desde una URL pública."),
  P("El objetivo del Proyecto Final no era solo que los modelos funcionaran por separado, sino que trabajaran juntos dentro de un **agente inteligente**, expuestos mediante una **API REST con Flask**, con una **interfaz en Streamlit**, con **monitoreo**, con **manejo de errores** y desplegados en la nube. Al integrarlos descubrí algo que no había visto en el Avance 2: el modelo de visión predecía “crema” para todas las fotos. Corregir ese error me enseñó más que cualquier métrica bonita, y lo documento con honestidad en la sección 5."),
  P("El documento sigue la estructura pedida: descripción del problema, arquitectura general, módulos de NLP y visión, arquitectura del agente, desarrollo web, API REST, despliegue, resultados, consideraciones éticas, plan de mejoras y conclusiones. Todas las métricas que reporto salen de scripts que se pueden volver a correr en el repositorio (carpeta reports/)."),
  MARCA("cuenta con tus palabras por qué este proyecto te importa como gerente comercial y qué esperabas lograr al inicio del semestre"),
);

// 2. Problema
c.push(H1("2. Descripción del problema"),
  H2("2.1 Problema"),
  P("La atención comercial de Casa Mosaico depende de pocas personas. Muchas preguntas son repetitivas (precio, cobertura, formas de pago, catálogo), llegan fuera de horario y se responden tarde, lo que se traduce en ventas perdidas. Además, varios clientes no saben el nombre exacto del producto: mandan una foto o escriben con errores (“mantequiya”, “gauda”). El catálogo tiene 71 productos en 8 categorías y los precios cambian, así que una respuesta equivocada tiene costo real."),
  H2("2.2 Objetivo general"),
  P("Implementar, desplegar y validar una aplicación web inteligente que combine procesamiento de lenguaje natural, visión por computadora y un agente híbrido para atender consultas B2B de Casa Mosaico (precios, catálogo, identificación de producto por foto y pre-pedidos), con supervisión humana cuando el sistema no está seguro."),
  H2("2.3 Objetivos específicos"),
  B("Clasificar 23 intenciones comerciales con un modelo evaluado con validación cruzada y umbral de confianza."),
  B("Clasificar fotos en tres familias (crema, mantequilla, queso) y usar esa clase para filtrar el catálogo."),
  B("Diseñar un agente híbrido que coordine ambos clasificadores con memoria de sesión y escalamiento a un asesor."),
  B("Exponer el agente mediante una API REST con validación, límites y monitoreo; y una interfaz web en Streamlit."),
  B("Publicar la aplicación con GitHub, Streamlit Community Cloud y Cloudflare Tunnel, y documentar pruebas funcionales."),
  H2("2.4 Usuarios"),
  P("**Clientes B2B** (dueños o compradores de panaderías, restaurantes, cafeterías y distribuidores) que necesitan cotizar rápido; **asesores comerciales** de Casa Mosaico, que reciben los casos escalados y las pre-órdenes; y **yo como administrador**, que reviso las métricas y las frases que el bot no entendió para reentrenarlo."),
  H2("2.5 Alcance y límites"),
  P("Dentro del alcance: consultas de precio y catálogo, PDF de catálogo, identificación de la familia del producto por foto, carrito y pre-orden con folio, escalamiento a humano y tablero de monitoreo. Fuera del alcance: cobro en línea, facturación, confirmación de inventario en tiempo real (eso lo hace el ERP) e identificación del SKU exacto desde la foto (con 23 imágenes no es realista). Todo pedido es una **pre-orden** que un asesor confirma."),
  MARCA("relaciona el problema con algún indicador real que conozcas de tu área comercial (tiempo de respuesta, pedidos fuera de horario, etc.), sin inventar cifras"),
);

// 3. Arquitectura
c.push(H1("3. Arquitectura general"),
  P("Separé la aplicación en **frontend** (Streamlit) y **backend** (Flask), como se recomienda en el Tema 14 para escalar cada parte por separado. La razón práctica fue el tamaño: TensorFlow y el modelo de visión no caben cómodamente en Streamlit Community Cloud, así que la interfaz en la nube solo lleva lo ligero y le pide a la API el trabajo pesado. La API corre en mi computadora y se publica con un túnel de Cloudflare, que entrega una URL HTTPS sin abrir puertos del router."),
  ...FIGURA("figuras/arquitectura_mosaicobot.png", 6.4, 1108, 1746, "Arquitectura general de MosaicoBot v3 (elaboración propia)."),
  ...TABLA("Componentes y responsabilidades", [
    ["Componente", "Archivo", "Responsabilidad"],
    ["Interfaz web", "app_streamlit.py", "Chat, carga de fotos, catálogo, monitoreo; modo respaldo si la API cae"],
    ["API REST", "api.py", "Endpoints, validación, rate limit, API key opcional, manejo de errores"],
    ["Agente híbrido", "mosaicobot/agente.py", "Capa reactiva + deliberativa, memoria y traza de decisiones"],
    ["NLP", "mosaicobot/nlp.py", "Preprocesamiento, TF-IDF + LinearSVC calibrado, umbral adaptativo"],
    ["Visión", "mosaicobot/vision.py", "Validación de imagen, inferencia TFLite float16"],
    ["Catálogo", "mosaicobot/catalogo.py", "71 SKU desde CSV, búsqueda difusa, filtro por clase visual, PDF"],
    ["Monitoreo", "mosaicobot/monitoreo.py", "Latencia, errores, confianza, logs JSONL con datos enmascarados"],
    ["Configuración", "mosaicobot/config.py", "Rutas, umbrales y límites en un solo lugar"],
  ], [1900, 2500, 4960]),
  H2("3.1 Flujo de coordinación"),
  P("Cada mensaje sigue el mismo recorrido: (1) Streamlit envía texto y/o foto a /agent con el identificador de sesión; (2) la API valida tamaño, tipo y longitud; (3) el agente aplica sus reglas reactivas; (4) si ninguna aplica, consulta el clasificador visual (si hay foto) y el de intenciones; (5) combina ambos con la memoria de la sesión, elige herramientas (catálogo, carrito, PDF o asesor) y responde; (6) el monitor registra latencia, confianza e intención. La respuesta incluye la traza de decisión, que la interfaz muestra en “¿Cómo decidió el agente esta respuesta?”."),
  ...FIGURA("figuras/flujo_agente.png", 6.2, 903, 1615, "Flujo de coordinación del agente en un turno de conversación."),
  MARCA("explica con tus palabras por qué elegiste separar frontend y backend y qué ventaja/desventaja tiene depender de tu computadora para la API"),
);

// 4. NLP
c.push(H1("4. Módulo de NLP"),
  H2("4.1 Proceso"),
  P("Conservé el pipeline del Avance 2 porque ya lo entendía y funcionaba: normalización (minúsculas y sin acentos, respetando la ñ), tokenización, eliminación de stopwords **sin quitar negaciones ni interrogativos** (“no quiero crema” no es lo mismo que “quiero crema”), stemming Snowball en español, TF-IDF con unigramas y bigramas, y un **LinearSVC** con pesos balanceados envuelto en CalibratedClassifierCV para obtener probabilidades. Hice dos cambios por estabilidad en la nube: las stopwords ya no se descargan de NLTK al arrancar (las guardé en data/stopwords_es.txt) y tokenizo con una expresión regular en lugar de punkt. Además, el modelo se entrena una sola vez y se guarda con joblib (0.9 MB), así la API y Streamlit no reentrenan cada vez que inician."),
  H2("4.2 Limpieza del dataset"),
  P("Al revisar el dataset de 742 frases encontré 15 duplicados exactos y **6 frases etiquetadas al mismo tiempo como catalogo y catalogo_pdf** (por ejemplo, “tienes un pdf con el catálogo”). Eso le enseñaba al modelo que la misma frase eran dos cosas distintas. Las resolví con una regla explícita (si pide PDF, archivo o catálogo “completo”, es catalogo_pdf) y quedaron **721 frases y 23 intenciones**. La clase más grande tiene 52 ejemplos y la más chica 23, así que el desbalance es moderado."),
  H2("4.3 Evaluación"),
  P("En el Avance 2 reporté valores estimados; aquí los sustituyo por métricas medidas. Usé **validación cruzada estratificada de 5 particiones** para el número global y un **hold-out de 20 %** (145 frases que el modelo no vio) para el detalle por clase."),
  ...TABLA("Métricas del clasificador de intenciones (datos reales, reports/metricas_texto.json)", [
    ["Evaluación", "Accuracy", "F1-macro", "F1-ponderado"],
    ["Validación cruzada 5-fold (media ± desv.)", "0.728 ± 0.037", "0.741 ± 0.037", "0.724 ± 0.041"],
    ["Hold-out 20 % (n = 145)", "0.745", "0.752", "0.73"],
    ["Agente híbrido (reglas + NLP), mismo hold-out", "0.772", "0.793", "—"],
  ], [3960, 1800, 1800, 1800]),
  ...FIGURA("figuras/f1_por_intencion.png", 4.6, 980, 1120, "F1-score por intención en el hold-out de 20 %."),
  P("Las intenciones con vocabulario propio (catalogo_pdf, muestra, pago_factura, promocion) alcanzan F1 de 1.0. Las más débiles son **despedida (0.00)**, precio e info_producto (0.50) y catalogo (0.55). La matriz de confusión explica el caso de despedida: frases como “ok ya quedamos, adiós” se confunden con confirmar_pedido y “gracias, chau” con agradecimiento, porque comparten casi todas sus palabras. Esto me llevó a resolver la despedida con una regla en la capa reactiva del agente (sección 6)."),
  H2("4.4 Umbral adaptativo"),
  P("Mantuve los umbrales del Avance 2: 0.40 para mensajes de 3 o más palabras y 0.25 para mensajes de 1–2 palabras (“sí”, “asesor”), porque los mensajes cortos tienen menos evidencia. En el hold-out el modelo acepta el **81.4 %** de los mensajes; en esos acierta **82.2 %**, mientras que en los rechazados solo habría acertado 40.7 %. Es decir, el umbral sí separa las respuestas confiables de las dudosas, y en lugar de inventar una respuesta el agente pide aclaración."),
  MARCA("interpreta qué significa para un cliente real que el bot acierte ~3 de cada 4 mensajes y qué harías primero para subir precio e info_producto"),
);

// 5. Visión
c.push(H1("5. Módulo de visión por computadora"),
  H2("5.1 El error que encontré al integrar"),
  P("En el Avance 2 entrené una ResNet50 con transfer learning (mosaico_vision_v2.keras, 177 MB). Al conectarla a la API y probarla con las 23 fotos, **predijo “crema” en todas** (accuracy de 0.09 en todas las fotos y 0.17 en validación). La curva de validación del Avance 2 ya lo avisaba: se quedó plana en 16.7 % (1 de 6) durante las 12 épocas, pero en ese momento no lo interpreté bien."),
  P("La causa principal fue el **preprocesamiento**. Los pesos de ResNet50 de ImageNet esperan el preprocess_input de Keras (convertir RGB a BGR y restar la media de cada canal sobre valores 0–255), pero yo entrené con rescale=1/255. La red recibía imágenes que para ella eran casi negras y las características que extraía no distinguían nada. A eso se sumó entrenar capas con BatchNormalization y Dropout sobre solo 17 imágenes de entrenamiento."),
  H2("5.2 Versión 3: extractor de características + regresión logística"),
  P("Con 23 fotos, entrenar la red completa no tiene sentido. En la versión 3 uso ResNet50 **congelada como extractor** (2048 características por imagen, con el preprocesamiento correcto), genero 30 variaciones por foto (recortes, giros de ±20°, espejo, brillo y contraste, para simular fotos de celular) y entreno una **regresión logística multinomial** con class_weight=balanced. Después armo un solo modelo Keras (conversión a BGR + resta de la media + ResNet50 + capa softmax con los pesos de la regresión) y verifiqué que da lo mismo que scikit-learn (diferencia máxima 1.2 × 10⁻⁷)."),
  H2("5.3 Evaluación honesta: leave-one-image-out"),
  P("Para no engañarme, evalué dejando fuera **una foto completa y todas sus variaciones** en cada vuelta (23 vueltas). Si dejara variaciones de la misma foto en entrenamiento y prueba, el resultado saldría inflado."),
  ...TABLA("Métricas del clasificador visual (reports/metricas_vision_v3.json)", [
    ["Modelo / clase", "Precisión", "Recall", "F1", "Soporte"],
    ["v2 Avance 2 (todas las fotos)", "—", "—", "accuracy 0.09", "23"],
    ["v3 crema", "0.00", "0.00", "0.00", "2"],
    ["v3 mantequilla", "1.00", "0.50", "0.67", "4"],
    ["v3 queso", "0.88", "0.82", "0.85", "17"],
    ["v3 global (LOO)", "accuracy 0.70", "—", "F1-macro 0.51", "23"],
  ], [3160, 1500, 1300, 1900, 1500]),
  ...FIGURA("figuras/matriz_confusion_vision_v3.png", 3.4, 675, 825, "Matriz de confusión de visión v3 con validación leave-one-image-out."),
  P("El modelo es útil para quesos (17 fotos) y aceptable para mantequilla, pero **no reconoce crema**: solo hay 2 fotos de crema y, al dejar una fuera, queda una sola para aprender. También confunde productos con empaque parecido (la caja de queso crema y el queso de cabra con ceniza se van a “crema”). Por eso la interfaz muestra la confianza, permite corregir la categoría y la visión solo filtra el catálogo; nunca decide sola un pedido."),
  H2("5.4 Cuantización para GitHub"),
  P("El archivo .keras pesaba 177 MB y GitHub rechaza archivos de más de 100 MB. Siguiendo la idea de cuantización del Tema 14, exporté el modelo a **TensorFlow Lite en float16**: pesa **47.1 MB**, cabe en el repositorio y carga más rápido. Con el modelo v2 comprobé que la versión cuantizada da las mismas predicciones que la original (23/23 coincidencias, diferencia máxima de confianza 0.0034) y fue más rápida (139 ms contra 222 ms por imagen en CPU)."),
  MARCA("describe qué sentiste al descubrir que el modelo del Avance 2 no funcionaba y qué aprendiste sobre validar con datos reales antes de confiar en una métrica"),
);

// 6. Agente
c.push(H1("6. Arquitectura del agente inteligente"),
  H2("6.1 ¿Por qué híbrido?"),
  P("En el Tema 11 vimos que un agente **reactivo** responde con reglas condición–acción, es rápido y predecible, pero no recuerda; y que uno **deliberativo** mantiene un modelo interno, planea y usa herramientas, pero es más lento y complejo (Masterman et al., 2024; Wang et al., 2024). MosaicoBot necesita las dos cosas: hay situaciones donde la respuesta debe ser inmediata y no depender de un modelo estadístico (un número de tarjeta en el chat, un cliente que pide hablar con una persona), y hay otras donde hay que recordar el contexto (qué producto está cotizando, cuántas piezas lleva). Por eso elegí una arquitectura **híbrida en capas**: primero la reactiva y, si ninguna regla aplica, la deliberativa."),
  ...TABLA("Reglas de la capa reactiva", [
    ["Regla", "Condición", "Acción"],
    ["R0", "Mensaje vacío sin foto", "Pide un mensaje o una foto"],
    ["R1", "Más de 500 caracteres", "Pide resumir (prevención de abuso)"],
    ["R2", "Secuencia de 13–19 dígitos (tarjeta)", "Advierte, no guarda el número, sugiere canal oficial"],
    ["R3", "Pide asesor, humano, persona, queja", "Escala con un asesor (supervisión humana)"],
    ["R4", "Despedida (adiós, bye, nos vemos…) en ≤ 8 palabras", "Se despide y cierra el flujo"],
  ], [900, 4060, 4400]),
  H2("6.2 Capa deliberativa: memoria, plan y herramientas"),
  P("La capa deliberativa tiene una **memoria de sesión** por cliente (estado del flujo, SKU en proceso, carrito, última clase visual, mensajes no entendidos seguidos) que expira a los 30 minutos sin actividad. Con esa memoria ajusta la intención que dice el modelo: si estaba esperando una cantidad y el cliente escribe “4”, aunque el clasificador no lo entienda, el agente sabe que es parte del pedido. Esto es lo que en el Avance 2 eran “parches” de la máquina de estados; ahora quedaron ordenados en una sola función."),
  P("Las **herramientas** que puede usar son: clasificador de intenciones, clasificador visual, catálogo (búsqueda difusa con thefuzz), carrito, generador de PDF y asesor humano. La coordinación multimodal es la parte que más me gusta: si el cliente manda la foto de una mantequilla y pregunta “¿cuánto cuesta esto?”, el texto no menciona ningún producto, pero el agente usa la clase visual para filtrar el catálogo y responde con las mantequillas y sus precios. Si el modelo no entiende dos mensajes seguidos, escala con un asesor en lugar de seguir adivinando."),
  H2("6.3 ¿La capa reactiva ayuda?"),
  P("Comparé el NLP solo contra el agente híbrido en el mismo hold-out (evaluar_agente.py). La regla de despedida corrigió 4 frases y el **F1-macro subió de 0.752 a 0.793** (F1 de despedida de 0.00 a 0.73). Debo ser transparente: diseñé esa regla después de ver la matriz de confusión, así que esta comparación es algo optimista; lo correcto sería medirla con frases nuevas de clientes reales."),
  MARCA("da un ejemplo de tu día a día en Casa Mosaico donde una regla fija sea mejor que un modelo, y otro donde se necesite memoria del contexto"),
);

// 7. Desarrollo web
c.push(H1("7. Desarrollo web e interfaz"),
  P("La interfaz está hecha en Streamlit y tiene cinco pestañas: **Chat** (con opción de adjuntar foto), **Identificar producto** (foto → clase, probabilidades y productos relacionados), **Catálogo** (filtro, búsqueda tolerante a errores y descarga en PDF), **Monitoreo** (métricas en vivo de la API) y **Acerca de** (cómo funciona y límites). Usé st.session_state para el historial y el identificador de sesión, y st.cache_resource / st.cache_data para no recargar modelos ni saturar la API (Streamlit, 2025a, 2025b)."),
  ...FIGURA("capturas/04_chat_multimodal.png", 6.2, 1800, 2732, "Chat: carrito con explicación de la decisión y consulta multimodal (foto + “¿cuánto cuesta esto?”)."),
  ...TABLA("Principios de experiencia de usuario aplicados (Tema 13)", [
    ["Principio", "Cómo lo apliqué"],
    ["Claridad", "Mensajes cortos, listas con SKU, precio y unidad; sugerencias de qué preguntar"],
    ["Retroalimentación", "Spinner mientras piensa, estado de la API en la barra lateral, botones 👍/👎"],
    ["Transparencia", "Aviso de que es un asistente automático; confianza visible en fotos"],
    ["Explicabilidad", "Panel “¿Cómo decidió el agente?” con intención, confianza, capa, herramientas y traza"],
    ["Control del usuario", "Botón para borrar la conversación; puede pedir asesor en cualquier momento"],
    ["Prevención de errores", "Límite de 500 caracteres y 20 MB, tipos de archivo permitidos, validación de imagen"],
    ["Privacidad", "Aviso de privacidad, enmascarado de números y correos en logs, fotos no se guardan"],
    ["Accesibilidad", "Diseño adaptable a celular, contraste alto, texto alternativo en imágenes"],
  ], [2200, 7160]),
  ...FIGURA("capturas/06_identificar_producto.png", 6.0, 1800, 2732, "Pestaña “Identificar producto”: clase, probabilidades, latencia y productos sugeridos."),
  P("Si la API no responde, la aplicación no se cae: entra en **modo respaldo**, carga solo el modelo de texto (que es ligero) y sigue atendiendo el chat, avisando que el análisis de fotos no está disponible. Esto lo pensé porque mi computadora no siempre va a estar encendida."),
  MARCA("comenta qué cambiarías de la interfaz pensando en un cliente real de panadería que la usa desde el celular"),
);

// 8. API
c.push(H1("8. API REST"),
  P("La API está hecha con Flask y se sirve con **waitress** (funciona en Windows y atiende varias peticiones con hilos). Los modelos se cargan una sola vez al arrancar."),
  ...TABLA("Endpoints de la API", [
    ["Método y ruta", "Entrada", "Salida / uso"],
    ["GET /health", "—", "Estado del servicio y de los modelos"],
    ["POST /chat", "JSON {mensaje, session_id}", "Respuesta del agente, intención, confianza, traza"],
    ["POST /predict-image", "multipart imagen", "Clase, confianza, probabilidades, productos sugeridos"],
    ["POST /agent", "multipart mensaje + imagen + session_id", "Respuesta multimodal del agente"],
    ["GET /catalogo", "?q= o ?categoria=", "Productos del catálogo"],
    ["GET /catalogo/pdf", "—", "Archivo PDF del catálogo"],
    ["POST /feedback", "JSON {util, comentario}", "Registra la opinión del usuario"],
    ["DELETE /session/<id>", "—", "Borra la memoria de la conversación"],
    ["GET /metrics", "—", "Latencia p50/p95, errores, confianza, intenciones, CPU/RAM"],
  ], [2400, 3200, 3760]),
  H2("8.1 Seguridad y manejo de errores"),
  P("En clase la maestra comentó que “toda API es una ventana” y habló de confidencialidad, integridad y disponibilidad. Con eso en mente agregué: límite de tamaño de archivo (413), validación del tipo y del contenido real de la imagen con Pillow (415 si es un archivo disfrazado), límite de caracteres (400), **API key opcional** en el encabezado X-API-Key, **límite de 60 peticiones por minuto por IP** (429) y manejadores que siempre responden JSON sin exponer el detalle interno (500). El intérprete de TFLite no es seguro entre hilos, así que lo protegí con un candado."),
  ...CODIGO([
    "POST /agent   (mensaje='¿cuánto cuesta esto?', imagen=P003_Mantequilla.png)",
    "{ \"intencion\": \"precio\", \"confianza_texto\": 0.82, \"capa\": \"deliberativa\",",
    "  \"vision\": {\"clase\": \"mantequilla\", \"confianza\": 0.9998, \"latencia_ms\": 104},",
    "  \"herramientas\": [\"clasificador_visual\", \"clasificador_texto\", \"catalogo\"],",
    "  \"traza\": [\"Visión: mantequilla (100%)\", \"NLP: precio (82%, umbral 0.40)\",",
    "            \"Sin coincidencias de texto -> uso la clase visual 'mantequilla'\"] }",
  ]),
  new Paragraph({ spacing: { after: 120 }, children: [] }),
);

// 9. Despliegue
c.push(H1("9. Despliegue en la nube"),
  P("El despliegue combina tres servicios gratuitos, como se vio en clase:"),
  N("**GitHub** guarda el código, el modelo de texto (0.9 MB) y el modelo de visión cuantizado (47 MB). El .keras original queda fuera con .gitignore por el límite de 100 MB."),
  N("**Cloudflare Tunnel** publica la API que corre en mi computadora con el comando cloudflared tunnel --url http://localhost:5000, que entrega una URL HTTPS aleatoria en trycloudflare.com sin crear cuenta ni abrir puertos (Cloudflare, s. f.)."),
  N("**Streamlit Community Cloud** despliega app_streamlit.py desde el repositorio; la URL del túnel se guarda en Secrets como MOSAICO_API_URL (Streamlit, s. f.)."),
  P("Tuve que resolver dos detalles de versiones: TensorFlow todavía no publica paquetes para Python 3.14, que es lo que tengo instalado, así que la API se corre en un entorno virtual con Python 3.12; y en Streamlit Cloud elegí Python 3.12 en Advanced settings para que coincida con la versión de scikit-learn con la que guardé el modelo. Las limitaciones del túnel rápido son claras: la URL cambia cada vez que lo reinicio y deja de funcionar si apago la computadora, por lo que es adecuado para una demostración académica pero no para producción."),
  ...FIGURA("capturas/08_monitoreo.png", 6.0, 1800, 2732, "Pestaña de monitoreo con métricas en vivo de la API."),
  MARCA("agrega aquí tus propias capturas: la URL pública en Streamlit Cloud, la terminal con cloudflared y el repositorio en GitHub (ver guía paso a paso)"),
  P("**Enlaces del proyecto:** repositorio GitHub: [pega aquí tu URL] · aplicación pública: [pega aquí tu URL] · video de demostración: [pega aquí tu URL]."),
);

// 10. Resultados
c.push(H1("10. Resultados"),
  H2("10.1 Pruebas"),
  P("Hice tres niveles de prueba. **Pruebas automáticas** con pytest (tests/test_api.py): 11 de 11 pasan (salud, chat, validaciones, memoria del pedido, dato sensible, imagen inválida, extensión no permitida, imagen válida, catálogo, PDF, feedback, borrado de sesión y métricas). **Pruebas funcionales de punta a punta** (pruebas_funcionales.py) con 20 escenarios contra la API encendida: **18 de 20 pasan**. Y una **prueba de carga**."),
  ...TABLA("Resumen de pruebas funcionales (reports/evidencia_pruebas.md)", [
    ["Grupo", "Casos", "Resultado"],
    ["Conversación (saludo, precio con error de dedo, cobertura, PDF)", "F01, F02, F06, F07", "Pasan"],
    ["Pedido con memoria (agregar, ver carrito, confirmar con folio)", "F03–F05", "Pasan"],
    ["Reglas reactivas (despedida, humano, tarjeta, cancelar sin pedido)", "F08–F10, F13", "Pasan"],
    ["Escalamiento tras dos mensajes no entendidos", "F12", "Pasa"],
    ["Visión y multimodal (foto de queso; mantequilla + “¿cuánto cuesta esto?”)", "F14, F15", "Pasan"],
    ["Validaciones (no es imagen, .gif, > 500 caracteres) y /health", "F17–F20", "Pasan"],
    ["Fuera de dominio: “cuál es el clima en Monterrey”", "F11", "Falla: catalogo (0.50)"],
    ["Imagen sin producto (cuadro azul)", "F16", "Falla: crema (0.89)"],
  ], [5260, 1700, 2400]),
  P("Las dos fallas son reales y las dejo documentadas porque muestran el límite de un clasificador de **conjunto cerrado**: el modelo siempre tiene que escoger una de sus clases, aunque la entrada no tenga nada que ver. El modelo de texto le dio 0.50 a “catálogo” y pasó el umbral; el de visión le dio 0.89 a “crema” a un cuadro azul. Ambos casos van al plan de mejoras."),
  ...TABLA("Desempeño medido (API local, CPU, 4 hilos de waitress)", [
    ["Métrica", "Valor"],
    ["Latencia /chat p50 / p95", "≈ 17 ms / 119 ms"],
    ["Latencia de inferencia visual (TFLite fp16)", "≈ 100–130 ms por imagen"],
    ["Prueba de carga: 300 peticiones /chat, 8 hilos", "300/300 exitosas, 96 pet./s, p95 163 ms"],
    ["Con el límite activo (60 pet./min por IP)", "las peticiones excedentes reciben 429"],
    ["Memoria del proceso de la API", "≈ 1.0–1.3 GB (TensorFlow + ResNet50)"],
  ], [5160, 4200]),
  H2("10.2 Escalabilidad y mantenibilidad"),
  P("Para escalar ya están aplicadas varias estrategias del Tema 14: caché de recursos en Streamlit, frontend y backend separados, modelo cuantizado, imágenes reducidas antes de inferir, varios hilos en el servidor y límite de peticiones. El cuello de botella es la memoria de TensorFlow (más de 1 GB), así que el siguiente paso sería un servidor en la nube con contenedor y réplicas. En mantenibilidad, toda la configuración está en config.py, los precios en un CSV (cambiar un precio no requiere tocar código), el código está separado en módulos con una sola responsabilidad, y los scripts de entrenamiento y evaluación son reproducibles con semilla fija."),
  MARCA("analiza si estos tiempos de respuesta serían aceptables para tus clientes y qué pasaría en un día de mucha demanda"),
);

// 11. Ética
c.push(H1("11. Consideraciones éticas"),
  P("Revisé el proyecto con las funciones del NIST AI RMF (gobernar, mapear, medir y gestionar) y con los riesgos que vimos en el Tema 12 para comercio: manipulación, uso invasivo de datos y discriminación de precios (National Institute of Standards and Technology, 2023)."),
  B("**Privacidad y datos personales.** El bot pide solo lo necesario para entregar (negocio, ciudad, C.P.). Detecta números de tarjeta y no los guarda; los logs enmascaran números largos y correos; las fotos no se almacenan; las sesiones expiran a los 30 minutos y el usuario puede borrarlas. Esto va en línea con la legislación mexicana de protección de datos personales en posesión de particulares."),
  B("**Transparencia.** El usuario sabe que habla con un asistente automático, ve la confianza del modelo y puede abrir la explicación de cada respuesta."),
  B("**No manipulación ni discriminación de precios.** Todos los clientes ven el mismo precio del CSV oficial; el agente no personaliza precios por perfil ni presiona la compra. Los descuentos por volumen los decide un asesor humano."),
  B("**Supervisión humana.** Escala cuando el cliente lo pide, cuando no entiende dos veces seguidas y en mayoreo; todo pedido es una pre-orden que un asesor confirma."),
  B("**Sesgos y límites.** El dataset de texto viene de mis conversaciones con clientes, con español coloquial del Bajío; puede funcionar peor con otras formas de escribir. El modelo de visión tiene muy pocas fotos de crema. Lo declaro en la interfaz en lugar de ocultarlo."),
  B("**Confidencialidad, integridad y disponibilidad.** API key opcional, validación de entradas, límites de tamaño y de peticiones, y modo respaldo cuando la API no está disponible."),
  MARCA("reflexiona sobre qué responsabilidad tendrías tú como gerente si el bot da un precio equivocado y cómo lo comunicarías al cliente"),
);

// 12. Plan de mejoras
c.push(H1("12. Plan de mejoras futuras"),
  ...TABLA("Plan de mejoras priorizado", [
    ["Mejora", "Motivo (evidencia)", "Prioridad", "Plazo"],
    ["Clase “fuera de dominio” y umbral por clase", "F11: “clima” pasó como catálogo con 0.50", "Alta", "1 mes"],
    ["Más fotos (≥ 30 por clase, sobre todo crema) y detección de “no es producto”", "Crema F1 0.00; F16: cuadro azul = crema 0.89", "Alta", "1–2 meses"],
    ["Reentrenar con frases_para_aprender.csv etiquetadas por un asesor", "Aprendizaje continuo con humano en el ciclo", "Alta", "Mensual"],
    ["Mejorar precio / info_producto / catálogo con más ejemplos y extracción de entidades", "F1 0.50–0.55 en hold-out", "Media", "1 mes"],
    ["API en servidor en la nube (contenedor) en lugar de túnel rápido", "URL cambia y depende de mi PC", "Media", "2 meses"],
    ["Integración con WhatsApp Business y con el ERP para existencias reales", "Canal real de los clientes", "Media", "3–6 meses"],
    ["Persistir sesiones y métricas en base de datos (SQL) y alertas", "Hoy viven en memoria", "Baja", "3 meses"],
    ["Evaluar un LLM pequeño para redactar respuestas, con las reglas como guardarraíles", "Respuestas más naturales", "Baja", "6 meses"],
  ], [3200, 3260, 1300, 1600]),
  MARCA("elige cuál de estas mejoras harías primero en Casa Mosaico y justifícalo con tu experiencia en Lean Six Sigma (por ejemplo, con un análisis de causa raíz)"),
);

// 13. Conclusiones
c.push(H1("13. Conclusiones"),
  P("El proyecto cumple con el objetivo: MosaicoBot integra un clasificador de intenciones, un clasificador visual y un agente híbrido detrás de una API REST, con una interfaz web, monitoreo, manejo de errores y despliegue con una URL pública. Los resultados no son perfectos y eso es parte del aprendizaje: el texto acierta alrededor de 73–77 % según la evaluación, la visión 70 % con solo 23 fotos, y las pruebas mostraron dos límites claros que ya están en el plan de mejoras."),
  P("Lo más valioso para mí fue entender que **la integración es una forma de evaluación**: el error del modelo de visión del Avance 2 solo apareció cuando lo conecté con el resto del sistema y lo probé con fotos reales. También comprobé que una regla sencilla bien ubicada (la despedida) puede corregir lo que un modelo no aprende, y que el agente debe saber decir “no estoy seguro” y pasar el caso a una persona."),
  MARCA("escribe tu conclusión personal: qué competencias desarrollaste, qué te costó más y cómo aplicarías esto en Casa Mosaico o en EcoFitpack"),
  MARCA("revisa que todos los números de este documento coincidan con los archivos de reports/ si vuelves a entrenar los modelos"),
);

// Referencias
const refs = [
  "Anthropic. (2026). Claude [Modelo de lenguaje de gran tamaño, utilizado como asistente de programación y redacción]. Recuperado de: https://claude.ai",
  "Cloudflare. (s. f.). Quick Tunnels. Recuperado de: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/",
  "GitHub. (s. f.). About large files on GitHub. Recuperado de: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github",
  "Google AI Edge. (s. f.). Post-training float16 quantization. Recuperado de: https://ai.google.dev/edge/litert/models/post_training_float16_quant",
  "Guo, T., Chen, X., Wang, Y., Chang, R., Pei, S., Chawla, N. V., Wiest, O., y Zhang, X. (2024). Large Language Model Based Multi-Agents: A Survey of Progress and Challenges. Recuperado de: https://doi.org/10.24963/ijcai.2024/890",
  "He, K., Zhang, X., Ren, S., y Sun, J. (2016). Deep residual learning for image recognition. Recuperado de: https://arxiv.org/abs/1512.03385",
  "Masterman, T., Besen, S., Sawtell, M., y Chao, A. (2024). The Landscape of Emerging AI Agent Architectures for Reasoning, Planning, and Tool Calling: A Survey. Recuperado de: https://arxiv.org/abs/2404.11584",
  "National Institute of Standards and Technology. (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0). Recuperado de: https://www.nist.gov/itl/ai-risk-management-framework",
  "Pallets Projects. (2025). Uploading Files. Recuperado de: https://flask.palletsprojects.com/en/stable/patterns/fileuploads/",
  "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Recuperado de: https://jmlr.org/papers/v12/pedregosa11a.html",
  "Streamlit. (s. f.). Streamlit Community Cloud. Recuperado de: https://docs.streamlit.io/deploy/streamlit-community-cloud",
  "Streamlit. (2025a). Caching overview. Recuperado de: https://docs.streamlit.io/develop/concepts/architecture/caching",
  "Streamlit. (2025b). Session State. Recuperado de: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state",
  "TensorFlow. (s. f.). Install TensorFlow with pip. Recuperado de: https://www.tensorflow.org/install/pip",
  "Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J., Chen, X., Lin, Y., Zhao, W. X., Wei, Z., y Wen, J. R. (2024). A survey on large language model based autonomous agents. Recuperado de: https://doi.org/10.1007/s11704-024-40231-1",
  "Zhao, C., y Xu, W. (2025). Human-AI Interaction Design Standards. Recuperado de: https://arxiv.org/abs/2503.16472",
];
c.push(H1("Referencias"),
  ...refs.map((r) => new Paragraph({ children: [new TextRun({ text: r, size: 20 })], spacing: { after: 100 },
    indent: { left: 567, hanging: 567 } })),
  P("*Nota: también utilicé los materiales de los Temas 11 a 14 del curso (Universidad Tecmilenio, 2026) y lo comentado por la profesora en la sesión de asesoría. Verifica que cada enlace abra correctamente antes de entregar.*"),
);

// Anexo
c.push(SALTO(), H1("Anexo A. Evidencias adicionales"),
  ...FIGURA("capturas/05_reglas_reactivas.png", 6.0, 1800, 2732, "Reglas reactivas: dato sensible (tarjeta) y solicitud de una persona."),
  ...FIGURA("capturas/07_catalogo.png", 6.0, 1800, 2732, "Pestaña de catálogo con búsqueda y descarga en PDF."),
  ...FIGURA("figuras/matriz_confusion_texto_final.png", 5.6, 1470, 1820, "Matriz de confusión normalizada del clasificador de intenciones (hold-out 20 %)."),
  P("Archivos de evidencia en el repositorio: reports/evidencia_pruebas.md (20 casos con entradas, confianza, latencia y resultado), reports/metricas_texto.json, reports/metricas_vision_v3.json, reports/metricas_vision_v2_diagnostico.json, reports/metricas_agente.json y la carpeta reports/capturas/."),
);

// --------------------------------------------------------------- documento
const doc = new Document({
  creator: "Kenny Alejandro Ortega Domínguez",
  title: "MosaicoBot - Documento técnico final",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: AZUL },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2D4A7A" },
        paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "vinetas", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numeros", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 },
      margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "MosaicoBot · Proyecto Final", size: 16, color: "8A94A6" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "6B7280" })] })] }) },
    children: c,
  }],
});

const salida = process.argv[2] || path.join(__dirname, "Documento_Tecnico_MosaicoBot.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(salida, buf); console.log("OK", salida); });
