# Práctica 3 – IA Generativa e IA Agéntica

**Introducción a la Inteligencia Artificial (3010476) – UNAL Medellín**
Grupo 1 · Equipo 6 · Entrega: **10 de diciembre, 9:50 am** (Google Classroom)

---

## 1. Dominio

**Ambientes de aprendizaje: diseño de aulas para el bienestar estudiantil**

El sistema genera propuestas visuales de aulas con FLUX.1, las analiza con un LLM con visión y emite un diagnóstico con recomendaciones para mejorar el bienestar de los estudiantes (iluminación, ventilación, distribución, accesibilidad y ambiente).

### Caso de estudio

> Aula de 5.° de primaria en una institución educativa rural de clima cálido en Antioquia, 35 estudiantes, presupuesto bajo y un estudiante que usa silla de ruedas.

Parámetros para el agente:

```
nivel_educativo        = "5° de primaria, zona rural"
clima                  = "cálido"
num_estudiantes        = 35
presupuesto            = "bajo"
necesidades_especiales = "estudiante en silla de ruedas"
```

---

## 2. Flujo del sistema

```
Usuario (parámetros del aula)
        │
        ▼
Agente único (LangChain 1.0, create_agent + Gemini 3.1 Flash Lite)
        │
        ├─ generar_imagen_flux  ×5   → LLM 1 (Groq gpt-oss-20b) arma el prompt + FLUX.1-schnell local genera la imagen
        ├─ analizar_imagen      ×5   → LLM 2 (Gemini 3.5 Flash, visión) puntúa cada aula
        ├─ calcular_indice_bienestar → índice 0-100 por aula (sin LLM)
        ├─ resolver_problema         → LLM 3 (Groq gpt-oss-20b, rol de asesor) diagnóstico y recomendaciones
        └─ generar_reporte           → reporte del caso + traza en JSON
```

Las tools se pasan **IDs** (`aula_01`, …) y los datos completos quedan en un registro compartido (`REGISTRO`), que también guarda la trazabilidad.

---

## 3. Librerías (solo las del material del curso)

Todo se basa en los notebooks de la carpeta `diapositivas/`:

| Uso | Librería / clase | Notebook de referencia |
|---|---|---|
| Keys en Colab | `from google.colab import userdata` | 10-03, 10-07, 12-01… |
| Gemini en LangChain | `langchain-google-genai` → `ChatGoogleGenerativeAI` | 12-01 a 12-06 |
| Groq | SDK directo `from groq import Groq` | 10-03 |
| Tools | `from langchain_core.tools import tool` | 12-05, 12-06 |
| Agente | `from langchain.agents import create_agent` + `agent.stream(...)` | 12-05, 12-06 |
| Parseo de salidas | `PydanticOutputParser` + `pydantic.BaseModel` | 12-04 |
| Memoria | `ChatMessageHistory` (`langchain_community`) | 12-03 |
| FLUX.1 | Código del notebook local de clase `11-05_FLUX_Generacion_Imagenes_Local.ipynb` | Diapositiva *IA_Generativa-Imágenes* |

Instalación base:

```
!pip install -q "langchain>=1,<2" langchain-core langchain-community langchain-google-genai groq
```

**Lo único que no está en el material:** el envío de imágenes a Gemini para analizarlas. El enunciado lo exige, así que se hace con el mismo `ChatGoogleGenerativeAI`, enviando la imagen en base64 dentro de un `HumanMessage`.

**Bloque 1 – librerías fuera del material:** `diffusers` (la librería oficial de Hugging Face para FLUX.1; la diapositiva de difusores ya usa su `StableDiffusionPipeline`) y `bitsandbytes` (cuantización a 4 bits para que FLUX quepa en la T4). Ninguna está prohibida por el enunciado. Si el notebook `11-05` carga FLUX sin `bitsandbytes`, se cambia `cargar_pipeline_flux()` por ese código.

> ⚠️ Falta subir al repo el notebook `11-05` de FLUX para adaptar la tool del Bloque 1 con ese mismo código.

---

## 4. Contrato de las tools

El archivo [`contrato_tools.py`](contrato_tools.py) define la firma, la salida y los esquemas Pydantic de cada tool. Cada tool trae una versión de prueba (`MOCK`) para que todos puedan avanzar en paralelo.

**Regla del grupo: nadie cambia las firmas ni la estructura de salida sin avisar a todos.**

| Tool | Tipo | Entrada | Salida principal | Responsable |
|---|---|---|---|---|
| `generar_imagen_flux` | Fija | `variacion`, `nivel_educativo`, `clima`, `num_estudiantes`, `presupuesto`, `necesidades_especiales` | `id_imagen`, `prompt`, `ruta`, `modelo`, `semilla` | Bloque 1 |
| `analizar_imagen` | Fija | `id_imagen` | `puntajes` (1-5 por criterio), `observaciones`, `fortalezas`, `problemas` | Bloque 2 |
| `resolver_problema` | Fija | `ids_imagenes` | `diagnostico_general`, `aula_recomendada`, `ranking`, `recomendaciones` | Bloque 2 |
| `calcular_indice_bienestar` | Extra 1 | `ids_imagenes` | `resultados` (índice 0-100 y nivel), `mejor_aula` | Bloque 3 |
| `generar_reporte` | Extra 2 | `titulo_caso` | `ruta_reporte`, `ruta_traza` | Bloque 3 |

Convenciones:
- Toda tool retorna un string JSON; si falla, retorna `{"error": "..."}`.
- Las salidas de los LLMs se validan con `PydanticOutputParser` usando los esquemas `AnalisisImagen` y `Diagnostico` del contrato.
- Toda tool registra su ejecución con `registrar_traza()`.

### Criterios y pesos del índice

| Criterio | Peso |
|---|---|
| Iluminación | 0.25 |
| Ventilación | 0.20 |
| Distribución | 0.20 |
| Accesibilidad | 0.20 |
| Ambiente y color | 0.15 |

Nivel: bajo (< 50), medio (50-74), alto (≥ 75).

### Enfoques de las 5 imágenes (prompt engineering)

1. Aula tradicional en filas
2. Énfasis en iluminación y ventilación natural
3. Distribución flexible y colaborativa por grupos
4. Aula inclusiva y accesible
5. Adecuación de bajo presupuesto

---

## 5. Modelos y entorno

| Rol | Modelo | Proveedor |
|---|---|---|
| Orquestador del agente | `gemini-3.1-flash-lite` | Gemini |
| Generación de imágenes | `black-forest-labs/FLUX.1-schnell` (local) | Hugging Face |
| LLM 1 – prompts para FLUX | `openai/gpt-oss-20b` | Groq |
| LLM 2 – análisis de imágenes | `gemini-3.5-flash` | Gemini |
| LLM 3 – diagnóstico | `openai/gpt-oss-20b` (con rol y prompt propios) | Groq |

- **Entorno:** Google Colab con GPU T4.
- **FLUX en la T4:** se usa el código del notebook de clase `11-05`. FLUX.1 es pesado para 15 GB de memoria de video, así que hay que usar las mismas optimizaciones de ese notebook (por ejemplo, *offload* a CPU) y pocos pasos de inferencia.

### API keys (una por proveedor para todo el grupo)

| Key | Quién la crea | La usan |
|---|---|---|
| `GROQ_API_KEY` | Un integrante del Bloque 1 o 2 | Bloques 1, 2 y 3 |
| `GOOGLE_API_KEY` | Un integrante del Bloque 2 | Bloques 2 y 3 |
| `HF_TOKEN` | Un integrante del Bloque 1 | Bloques 1 y 3 |

- Se comparten **solo por mensaje privado**. Nunca en el repo, el informe ni el video.
- Cada integrante las guarda en los **Secrets de Colab** con esos nombres exactos y las lee con `userdata.get("...")`.
- **Cuidado con los límites gratuitos:** hacer pruebas cortas (1 o 2 imágenes) y, si aparece un error 429, esperar un minuto. Dejar cupo para la corrida final y el video.

---

## 6. Plan de trabajo (4 bloques)

### Bloque 1 – Generación de imágenes
- Plantilla de prompt que el LLM de Groq llena con los parámetros del usuario (estilo fijo, restricciones y los 5 enfoques).
- Implementar `generar_imagen_flux()`: Groq → prompt → FLUX.1 local (código del notebook `11-05`) → imagen en `imagenes/`, con semilla fija.
- **Entrega:** tool funcionando, con prompts e imágenes guardados.
- **Estado:** implementada en `contrato_tools.py`. El Bloque 3 debe llamar `cargar_pipeline_flux()` una vez antes de crear el agente. Prueba en `practica-3.ipynb`.

### Bloque 2 – Análisis y diagnóstico
- `analizar_imagen()`: Gemini 3.5 Flash con la imagen en el mensaje, rúbrica de 1 a 5 por criterio y parseo con `PydanticOutputParser(AnalisisImagen)`.
- `resolver_problema()`: Groq con rol de asesor y parseo con `PydanticOutputParser(Diagnostico)`.
- `temperature` baja (0 a 0.3).
- **Entrega:** las 2 tools con salidas validadas.
- **Estado:** implementadas en `contrato_tools.py` (rúbrica en `RUBRICA`, prompts en `PLANTILLA_ANALISIS` y `PLANTILLA_DIAGNOSTICO`, reintento si el JSON no es válido o hay error 429). `resolver_problema` usa el mismo cliente de Groq del Bloque 1. El Bloque 3 debe guardar los parámetros del usuario en `REGISTRO["contexto_usuario"]` antes de analizar. Prueba en `practica-3.ipynb` (secciones 10 a 14).

### Bloque 3 – Agente e integración
- Agente único con `create_agent(model=ChatGoogleGenerativeAI(...), tools=TOOLS, system_prompt=...)`, como en el notebook 12-06.
- System prompt con el **orden obligatorio del flujo** y la instrucción de pedir los parámetros al usuario.
- **Memoria:** guardar la conversación en un `ChatMessageHistory` (notebook 12-03) y pasarle ese historial al agente en cada turno.
- **Trazabilidad:** `REGISTRO["traza"]` más los mensajes del agente obtenidos con `agent.stream(...)`, guardados en `logs/traza.json`.
- Tools extra `calcular_indice_bienestar()` (ya implementada) y `generar_reporte()`.
- Todas las tools deben invocarse por *tool calling* dentro del agente, nunca con llamadas directas.
- **Entrega:** notebook completo que ejecuta el caso de estudio de punta a punta.

### Bloque 4 – Documentación y video
- Informe PDF: dominio, justificación, diseño (diagrama del agente), decisiones, caso de estudio con logs y enlace al video.
- Guion del pitch (máx. 5 min, **participan los 4 integrantes**) y subida a YouTube.
- Armar el ZIP final.

### ¿Cómo se coordinan?
Gracias a los `MOCK`, **los 4 bloques trabajan en paralelo**. Solo hay dos puntos de dependencia:
1. **Integración:** los bloques 1 y 2 entregan sus tools reales al bloque 3.
2. **Caso de estudio:** el bloque 4 necesita las 5 imágenes, la traza y el reporte de la corrida real.

### Cronograma

| Fecha | Actividad |
|---|---|
| 8 dic | Contrato acordado; bloques 1 y 2 avanzados; bloque 3 con el agente usando los MOCK; bloque 4 empieza el informe |
| 9 dic (antes del mediodía) | Integración y corrida del caso de estudio |
| 9 dic (tarde y noche) | Grabación del video, cierre del informe, armado y subida del ZIP |
| 10 dic (antes de 9:50) | Plazo límite de entrega |

---

## 7. Decisiones pendientes

- [ ] Confirmar con el profesor que usar `gpt-oss-20b` de Groq para el LLM 1 y el LLM 3 (con roles distintos) cuenta como "tercer LLM". Si no, usar Gemini para el diagnóstico.
- [ ] Subir al repo el notebook `11-05` de FLUX.
- [ ] Confirmar criterios y pesos del índice.
- [ ] Asignar un integrante a cada bloque (el bloque 3, a quien tenga más experiencia con LangChain).

| Bloque | Integrante |
|---|---|
| 1 – Generación | José Luis Sánchez |
| 2 – Análisis y diagnóstico | _por definir_ |
| 3 – Agente e integración | _por definir_ |
| 4 – Documentación y video | _por definir_ |

---

## 8. Entregables

ZIP en Google Classroom: **`practica3-grupo-1–equipo-6.zip`** (con el guion largo, igual que en el enunciado).

- [ ] Código fuente en Python, comentado por función, con la explicación del flujo general
- [ ] Carpeta `imagenes/` con las 5 imágenes del caso de estudio
- [ ] Informe PDF (diseño, justificación de decisiones, caso de estudio con logs, enlace al video y a las imágenes)
- [ ] Video pitch en YouTube (máx. 5 min, los 4 integrantes)

> El código del ZIP debe ser **el mismo** que se muestra en el video y se explica en el informe.

---

## 9. Estructura del repositorio

```
├── README.md
├── contrato_tools.py      # contrato de las tools (versión MOCK + esquemas Pydantic)
├── practica-3.ipynb  # pruebas en Colab de los bloques 1 y 2
├── enunciado/             # enunciado de la práctica
└── diapositivas/          # material de clase (PDFs, notebooks 10-xx y 12-xx, Chinook.db)
```
