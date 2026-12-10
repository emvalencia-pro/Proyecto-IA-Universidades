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
        ├─ generar_imagen_flux  ×5   → LLM 1 (Groq gpt-oss-20b) arma el prompt + FLUX.1-schnell (Space oficial en Hugging Face) genera la imagen
        ├─ analizar_imagen      ×5   → LLM 2 (Gemini 3.5 Flash, visión) puntúa cada aula
        ├─ calcular_indice_bienestar → índice 0-100 por aula (sin LLM)
        ├─ resolver_problema         → LLM 3 (Gemini 3.6 Flash, rol de asesor) diagnóstico y recomendaciones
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
| FLUX.1 | `gradio_client` (Space oficial `black-forest-labs/FLUX.1-schnell`) | Diapositiva *IA_Generativa-Imágenes* |

Instalación base:

```
!pip install -q "langchain>=1,<2" langchain-core langchain-community langchain-google-genai groq gradio_client
```

**Lo único que no está en el material:** el envío de imágenes a Gemini para analizarlas. El enunciado lo exige, así que se hace con el mismo `ChatGoogleGenerativeAI`, enviando la imagen en base64 dentro de un `HumanMessage`.

**Bloque 1 – librería fuera del material:** `gradio_client`, para usar FLUX.1-schnell en el Space oficial de Black Forest Labs en Hugging Face (gratis, con la cuota diaria de GPU de la cuenta del `HF_TOKEN`). La carga local con `diffusers` agotó la RAM de Colab y la Inference API respondió 402 (sin créditos); esos modos siguen disponibles con `MODO_FLUX = "local"` o `"api"`.


---

## 4. Tools del sistema

El archivo [`tools_aulas.py`](tools_aulas.py) define la firma, la salida y los esquemas Pydantic de cada tool. Las tools de los bloques 1 y 2 ya están implementadas y probadas en Colab; `generar_reporte` todavía no escribe los archivos (Bloque 3).

**Regla del grupo: nadie cambia las firmas ni la estructura de salida sin avisar a todos.**

> El notebook `practica-3.ipynb` no clona el repo: trae una copia de `tools_aulas.py` en la celda `%%writefile` de la sección 3. Si se modifica `tools_aulas.py`, hay que actualizar también esa celda (y viceversa).

| Tool | Tipo | Entrada | Salida principal | Responsable |
|---|---|---|---|---|
| `generar_imagen_flux` | Fija | `variacion`, `nivel_educativo`, `clima`, `num_estudiantes`, `presupuesto`, `necesidades_especiales` | `id_imagen`, `prompt`, `ruta`, `modelo`, `semilla` | Bloque 1 |
| `analizar_imagen` | Fija | `id_imagen` | `puntajes` (1-5 por criterio), `observaciones`, `fortalezas`, `problemas` | Bloque 2 |
| `resolver_problema` | Fija | `ids_imagenes` | `diagnostico_general`, `aula_recomendada`, `ranking`, `recomendaciones` | Bloque 2 |
| `calcular_indice_bienestar` | Extra 1 | `ids_imagenes` | `resultados` (índice 0-100 y nivel), `mejor_aula` | Bloque 3 |
| `generar_reporte` | Extra 2 | `titulo_caso` | `ruta_reporte`, `ruta_traza` | Bloque 3 |

Convenciones:
- Toda tool retorna un string JSON; si falla, retorna `{"error": "..."}`.
- Las salidas de los LLMs se validan con `PydanticOutputParser` usando los esquemas `AnalisisImagen` y `Diagnostico`.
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
| Generación de imágenes | `black-forest-labs/FLUX.1-schnell` (Space oficial) | Hugging Face |
| LLM 1 – prompts para FLUX | `openai/gpt-oss-20b` | Groq |
| LLM 2 – análisis de imágenes | `gemini-3.5-flash` | Gemini |
| LLM 3 – diagnóstico | `gemini-3.6-flash` (con rol y prompt propios) | Gemini |

- **Entorno:** Google Colab (no hace falta GPU: FLUX y los LLMs corren por API).
- **FLUX en el Space oficial:** se usa el Space `black-forest-labs/FLUX.1-schnell` con `gradio_client`. Las cuentas gratis tienen una cuota diaria de GPU: generar solo las imágenes necesarias. Si se agota, se puede usar el `HF_TOKEN` de otro integrante.

### API keys (una por proveedor para todo el grupo)

| Key | Quién la crea | La usan |
|---|---|---|
| `GROQ_API_KEY` | Un integrante del Bloque 1 | Bloques 1 y 3 |
| `GOOGLE_API_KEY` | Un integrante del Bloque 2 | Bloques 2 y 3 |
| `HF_TOKEN` | Un integrante del Bloque 1 | Bloques 1 y 3 |

- Se comparten **solo por mensaje privado**. Nunca en el repo, el informe ni el video.
- Cada integrante las guarda en los **Secrets de Colab** con esos nombres exactos y las lee con `userdata.get("...")`.
- **Cuidado con los límites gratuitos:** hacer pruebas cortas (1 o 2 imágenes) y, si aparece un error 429, esperar un minuto. Dejar cupo para la corrida final y el video.

---

## 6. Plan de trabajo (4 bloques)

### Bloque 1 – Generación de imágenes
- Plantilla de prompt que el LLM de Groq llena con los parámetros del usuario (estilo fijo, restricciones y los 5 enfoques).
- Implementar `generar_imagen_flux()`: Groq → prompt → FLUX.1-schnell en el Space oficial → imagen en `imagenes/`, con semilla fija.
- **Entrega:** tool funcionando, con prompts e imágenes guardados.
- **Estado:** ✅ implementada en `tools_aulas.py` y **probada en Colab** (secciones 4 a 8 del notebook). El Bloque 3 debe llamar `cargar_pipeline_flux()` una vez antes de crear el agente.

### Bloque 2 – Análisis y diagnóstico
- `analizar_imagen()`: Gemini 3.5 Flash con la imagen en el mensaje, rúbrica de 1 a 5 por criterio y parseo con `PydanticOutputParser(AnalisisImagen)`.
- `resolver_problema()`: Gemini 3.6 Flash con rol de asesor y parseo con `PydanticOutputParser(Diagnostico)`.
- `temperature` 1.0, la recomendada para Gemini 3.
- **Entrega:** las 2 tools con salidas validadas.
- **Estado:** ✅ implementadas en `tools_aulas.py` y **probadas en Colab** (rúbrica en `RUBRICA`, prompts en `PLANTILLA_ANALISIS` y `PLANTILLA_DIAGNOSTICO`, reintento si el JSON no es válido o hay error 429). `resolver_problema` usa la misma `GOOGLE_API_KEY` del análisis. El Bloque 3 debe guardar los parámetros del usuario en `REGISTRO["contexto_usuario"]` antes de analizar. Prueba en `practica-3.ipynb` (secciones 9 a 13).

### Bloque 3 – Agente e integración
- Agente único con `create_agent(model=ChatGoogleGenerativeAI(...), tools=TOOLS, system_prompt=...)`, como en el notebook 12-06.
- System prompt con el **orden obligatorio del flujo** y la instrucción de pedir los parámetros al usuario.
- **Memoria:** guardar la conversación en un `ChatMessageHistory` (notebook 12-03) y pasarle ese historial al agente en cada turno.
- **Trazabilidad:** `REGISTRO["traza"]` más los mensajes del agente obtenidos con `agent.stream(...)`, guardados en `logs/traza.json`.
- Tools extra `calcular_indice_bienestar()` (ya implementada) y `generar_reporte()`.
- **Estado:** implementado en las secciones 14 a 19 de `practica-3.ipynb`. `generar_reporte` escribe `reportes/reporte_caso.md` y `logs/traza.json`; `reiniciar_registro()` y `guardar_traza()` están en `tools_aulas.py`. Probado en seco con un modelo falso; falta la corrida real en Colab.
- Todas las tools deben invocarse por *tool calling* dentro del agente, nunca con llamadas directas.
- **Entrega:** notebook completo que ejecuta el caso de estudio de punta a punta.

### Bloque 4 – Documentación y video
- Informe PDF: dominio, justificación, diseño (diagrama del agente), decisiones, caso de estudio con logs y enlace al video.
- Guion del pitch (máx. 5 min, **participan los 4 integrantes**) y subida a YouTube.
- Armar el ZIP final.
- **Tools solo por el agente:** el enunciado no acepta tools ejecutadas "mediante llamadas directas fuera del flujo agéntico". En el notebook, las secciones 6 a 13 son **pruebas unitarias** marcadas como tales y desactivadas por defecto (`EJECUTAR_PRUEBAS = False`). La traza final (`logs/traza.json`) solo tiene llamadas del agente, porque la sección 14 reinicia el registro. **En el video, el demo es solo el del agente (secciones 14 a 19)**, y en el informe los logs que se muestran son los de esa corrida.

### Estado actual (9 dic)

| Bloque | Estado | Pendiente |
|---|---|---|
| 1 – Generación | ✅ Probado en Colab | Descargar las 5 imágenes de la corrida final (`imagenes/`); preparar su parte del video |
| 2 – Análisis y diagnóstico | ✅ Probado en Colab | Pasar al Bloque 4 la rúbrica, los prompts y la elección de modelos; preparar su parte del video |
| 3 – Agente e integración | ⏳ Código listo, falta probar en Colab | Agente, memoria, trazabilidad y `generar_reporte` en las secciones 14 a 19 del notebook; falta la corrida final |
| 4 – Documentación y video | ⏳ En curso | Informe PDF, video pitch, ZIP |

**Dependencias que quedan:**
1. El Bloque 3 integra las tools en el agente (importar `tools_aulas`, llamar `cargar_pipeline_flux()` y guardar los parámetros del usuario en `REGISTRO["contexto_usuario"]`).
2. El Bloque 4 necesita las 5 imágenes, la traza y el reporte de la corrida final del agente.

### Cronograma

| Fecha | Actividad |
|---|---|
| 8 dic | Contrato acordado; bloques 1 y 2 avanzados; bloque 3 con el agente usando los MOCK; bloque 4 empieza el informe |
| 9 dic (antes del mediodía) | Integración y corrida del caso de estudio |
| 9 dic (tarde y noche) | Grabación del video, cierre del informe, armado y subida del ZIP |
| 10 dic (antes de 9:50) | Plazo límite de entrega |

---

## 7. Decisiones pendientes

- [x] Tercer LLM: el diagnóstico usa Gemini 3.6 Flash, distinto de Groq (LLM 1) y de Gemini 3.5 Flash (LLM 2).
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
├── tools_aulas.py         # las 5 tools del agente, esquemas Pydantic y registro
├── practica-3.ipynb       # notebook de Colab; incluye el código de tools_aulas.py (celda %%writefile)
├── enunciado/             # enunciado de la práctica
└── diapositivas/          # material de clase (PDFs, notebooks 10-xx y 12-xx, Chinook.db)
```
