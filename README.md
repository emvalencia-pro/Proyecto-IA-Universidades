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
necesidades_especiales = "estudiante en silla de ruedas"   # propuesto, falta agregarlo al contrato
```

---

## 2. Flujo del sistema

```
Usuario (parámetros del aula)
        │
        ▼
Agente único (LangChain 1.0)
        │
        ├─ generar_imagen_flux  ×5   → LLM 1 (Groq) arma el prompt + FLUX.1-schnell genera la imagen
        ├─ analizar_imagen      ×5   → LLM 2 (Gemini, visión) puntúa cada aula
        ├─ calcular_indice_bienestar → índice 0-100 por aula (sin LLM)
        ├─ resolver_problema         → LLM 3 (Groq) diagnóstico y recomendaciones
        └─ generar_reporte           → reporte del caso + traza en JSON
```

Las tools se pasan **IDs** (`aula_01`, …) y los datos completos quedan en un registro compartido (`REGISTRO`), que también guarda la trazabilidad.

---

## 3. Contrato de las tools

El archivo `contrato_tools.py` define la firma y el JSON de salida de cada tool. Cada tool trae una versión de prueba (`MOCK`) para que todos puedan avanzar en paralelo.

**Regla del grupo: nadie cambia las firmas ni la estructura del JSON sin avisar a todos.**

| Tool | Tipo | Entrada | Salida principal | Responsable |
|---|---|---|---|---|
| `generar_imagen_flux` | Fija | `variacion`, `nivel_educativo`, `clima`, `num_estudiantes`, `presupuesto` | `id_imagen`, `prompt`, `ruta`, `modelo`, `semilla` | Bloque 1 |
| `analizar_imagen` | Fija | `id_imagen` | `puntajes` (1-5 por criterio), `observaciones`, `fortalezas`, `problemas` | Bloque 2 |
| `resolver_problema` | Fija | `ids_imagenes` | `diagnostico_general`, `aula_recomendada`, `ranking`, `recomendaciones` | Bloque 2 |
| `calcular_indice_bienestar` | Extra 1 | `ids_imagenes` | `resultados` (índice 0-100 y nivel), `mejor_aula` | Bloque 3 |
| `generar_reporte` | Extra 2 | `titulo_caso` | `ruta_reporte`, `ruta_traza` | Bloque 3 |

Convenciones:
- Toda tool retorna un string JSON; si falla, retorna `{"error": "..."}`.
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

## 4. Modelos y entorno

| Rol | Modelo propuesto |
|---|---|
| Generación de imágenes | `black-forest-labs/FLUX.1-schnell` vía API de Hugging Face |
| LLM 1 – prompts | Groq `llama-3.3-70b-versatile` |
| LLM 2 – visión | Gemini `gemini-2.5-flash` |
| LLM 3 – diagnóstico | Groq `openai/gpt-oss-120b` |

- **Entorno:** Google Colab (GPU T4).
- **¿Por qué FLUX por API?** FLUX.1 necesita unos 24 GB de memoria de video y la T4 tiene 15 GB. La API sigue usando un modelo FLUX.1 de Hugging Face (cumple el enunciado) y no depende de la GPU.

### API keys

| Bloque | Keys |
|---|---|
| 1 – Generación | `HF_TOKEN`, `GROQ_API_KEY` |
| 2 – Análisis y diagnóstico | `GOOGLE_API_KEY`, `GROQ_API_KEY` |
| 3 – Agente | Las tres |
| 4 – Documentación | Ninguna |

- Durante el desarrollo cada integrante usa **sus propias keys**, para no agotar los límites gratuitos.
- En la corrida final las keys van en los **Secrets de Colab**. **Nunca** se escriben en el código.

---

## 5. Plan de trabajo (4 bloques)

### Bloque 1 – Generación de imágenes
- Plantilla de prompt que el LLM llena con los parámetros del usuario (estilo fijo, restricciones y los 5 enfoques).
- Implementar `generar_imagen_flux()`: LLM 1 → prompt → FLUX.1 → imagen guardada en `imagenes/`.
- **Entrega:** tool funcionando, con prompts e imágenes guardados.

### Bloque 2 – Análisis y diagnóstico
- `analizar_imagen()`: LLM con visión que devuelve JSON con puntajes por criterio.
- `resolver_problema()`: LLM 3 que usa análisis, índices y contexto para el diagnóstico.
- **Entrega:** las 2 tools con prompts que siempre devuelvan JSON parseable.

### Bloque 3 – Agente e integración
- Agente único con `create_agent` de LangChain 1.0 y system prompt que define el orden del flujo.
- Tools extra `calcular_indice_bienestar()` (ya implementada) y `generar_reporte()`.
- Memoria, interacción con el usuario y trazabilidad (`logs/traza.json`).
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
| 8 dic | Contrato acordado; bloques 1 y 2 avanzados; bloque 4 empieza el informe |
| 9 dic | Integración, corrida del caso de estudio, grabación del video, cierre del informe |
| 10 dic (antes de 9:50) | Revisión y entrega |

---

## 6. Decisiones pendientes

- [ ] Confirmar los modelos de la sección 4.
- [ ] Confirmar con el profesor que usar dos modelos de Groq cuenta como "tercer LLM".
- [ ] Confirmar criterios y pesos del índice.
- [ ] Agregar `necesidades_especiales` al contrato.
- [ ] Asignar un integrante a cada bloque (el bloque 3, a quien tenga más experiencia con LangChain).

| Bloque | Integrante |
|---|---|
| 1 – Generación | _por definir_ |
| 2 – Análisis y diagnóstico | _por definir_ |
| 3 – Agente e integración | _por definir_ |
| 4 – Documentación y video | _por definir_ |

---

## 7. Entregables

ZIP en Google Classroom: **`practica3-grupo-1–equipo-6.zip`** (con el guion largo, igual que en el enunciado).

- [ ] Código fuente en Python, comentado por función, con la explicación del flujo general
- [ ] Carpeta `imagenes/` con las 5 imágenes del caso de estudio
- [ ] Informe PDF (diseño, justificación de decisiones, caso de estudio con logs, enlace al video y a las imágenes)
- [ ] Video pitch en YouTube (máx. 5 min, los 4 integrantes)

> El código del ZIP debe ser **el mismo** que se muestra en el video y se explica en el informe.

---

## 8. Estructura del repositorio

```
├── README.md
├── contrato_tools.py      # contrato de las tools (versión MOCK) – pendiente de subir
├── enunciado/             # enunciado de la práctica
└── diapositivas/          # material de clase
```
