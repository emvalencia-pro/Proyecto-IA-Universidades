"""
Tools del sistema agéntico - Práctica 3 (Introducción a la IA, UNAL Medellín)
Dominio: Ambientes de aprendizaje - diseño de aulas para el bienestar estudiantil

Contenido:
- Configuración: modelos, criterios de evaluación y enfoques de diseño.
- Esquemas Pydantic de las salidas de los LLMs (para PydanticOutputParser).
- REGISTRO: memoria compartida donde las tools guardan sus resultados y la traza.
- Las 5 tools que usa el agente mediante tool calling.

Flujo general del agente:
  generar_imagen_flux x5 -> analizar_imagen x5 -> calcular_indice_bienestar
  -> resolver_problema -> generar_reporte

Convenciones:
- Toda tool retorna un string JSON; si algo falla, retorna {"error": "..."}.
- Las tools se pasan IDs (ej. "aula_01"); los datos completos están en REGISTRO.
- Toda tool registra su ejecución con registrar_traza().
- Las claves de API se leen de los Secrets de Colab (GROQ_API_KEY,
  GOOGLE_API_KEY y HF_TOKEN).
"""

import json
import threading
from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
MODELO_FLUX = "black-forest-labs/FLUX.1-schnell"   # modelo de difusión

LLM_AGENTE = "gemini-3.1-flash-lite"       # orquesta el agente
LLM_PROMPTS = "openai/gpt-oss-20b"         # Groq: construye los prompts para FLUX
LLM_VISION = "gemini-3.5-flash"            # Gemini: analiza las imágenes
LLM_DIAGNOSTICO = "gemini-3.6-flash"       # Gemini: emite el diagnóstico

CARPETA_IMAGENES = "imagenes"
CARPETA_REPORTES = "reportes"
RUTA_TRAZA = "logs/traza.json"

# Criterios de evaluación y pesos del índice (deben sumar 1.0)
CRITERIOS = {
    "iluminacion": 0.25,
    "ventilacion": 0.20,
    "distribucion": 0.20,
    "accesibilidad": 0.20,
    "ambiente_color": 0.15,
}

# Enfoque de diseño de cada una de las 5 variaciones
ENFOQUES = {
    1: "aula tradicional en filas",
    2: "énfasis en iluminación y ventilación natural",
    3: "distribución flexible y colaborativa por grupos",
    4: "aula inclusiva y accesible",
    5: "adecuación de bajo presupuesto",
}


# ---------------------------------------------------------------------------
# ESQUEMAS DE SALIDA (Pydantic) - validan las respuestas de los LLMs
# ---------------------------------------------------------------------------
class Puntajes(BaseModel):
    iluminacion: int = Field(ge=1, le=5, description="Luz natural y artificial")
    ventilacion: int = Field(ge=1, le=5, description="Ventanas, flujo de aire, ventiladores")
    distribucion: int = Field(ge=1, le=5, description="Organización del mobiliario y circulación")
    accesibilidad: int = Field(ge=1, le=5, description="Acceso para silla de ruedas, espacios libres")
    ambiente_color: int = Field(ge=1, le=5, description="Colores, orden y sensación general")


class AnalisisImagen(BaseModel):
    """Salida del LLM de visión (analizar_imagen)."""
    puntajes: Puntajes
    observaciones: dict = Field(description="Un texto corto por cada criterio")
    fortalezas: List[str]
    problemas: List[str]
    coincide_con_prompt: bool = Field(description="¿La imagen muestra lo que pedía el prompt?")


class Recomendacion(BaseModel):
    aspecto: str
    accion: str
    prioridad: Literal["alta", "media", "baja"]
    costo: Literal["bajo", "medio", "alto"]


class Diagnostico(BaseModel):
    """Salida del LLM de diagnóstico (resolver_problema)."""
    diagnostico_general: str
    aula_recomendada: str
    ranking: List[str]
    recomendaciones: List[Recomendacion]
    justificacion: str


# ---------------------------------------------------------------------------
# REGISTRO (memoria compartida) Y TRAZABILIDAD
# ---------------------------------------------------------------------------
REGISTRO = {
    "contexto_usuario": {},   # parámetros recogidos del usuario
    "imagenes": {},           # id_imagen -> salida de generar_imagen_flux
    "analisis": {},           # id_imagen -> salida de analizar_imagen
    "indices": None,          # salida de calcular_indice_bienestar
    "diagnostico": None,      # salida de resolver_problema
    "traza": [],              # lista de eventos
    "mensajes_agente": [],    # mensajes de la conversación con el agente
}


def reiniciar_registro() -> None:
    """Deja el REGISTRO vacío antes de una corrida nueva del agente, para que
    la traza no se mezcle con pruebas anteriores. Se modifica el mismo
    diccionario (no se crea otro) porque las tools lo usan directamente."""
    REGISTRO.update({
        "contexto_usuario": {}, "imagenes": {}, "analisis": {},
        "indices": None, "diagnostico": None,
        "traza": [], "mensajes_agente": [],
    })


def registrar_traza(tool_name: str, entrada: dict, salida: dict) -> None:
    """Guarda un evento de trazabilidad (tool, entrada, salida, hora)."""
    REGISTRO["traza"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tool": tool_name,
        "entrada": entrada,
        "salida": salida,
    })


def _ok(tool_name: str, entrada: dict, salida: dict) -> str:
    """Registra la ejecución exitosa de una tool y retorna su salida en JSON."""
    registrar_traza(tool_name, entrada, salida)
    return json.dumps(salida, ensure_ascii=False)


def mensaje_a_dict(mensaje) -> dict:
    """Convierte un mensaje del agente (usuario, agente o tool) en un dict
    para guardarlo en la traza: tipo, texto y, si aplica, las tools pedidas."""
    datos = {"tipo": mensaje.type, "contenido": _texto_respuesta(mensaje)}
    if getattr(mensaje, "tool_calls", None):
        datos["tool_calls"] = [{"tool": tc["name"], "argumentos": tc["args"]}
                               for tc in mensaje.tool_calls]
    if mensaje.type == "tool":
        datos["tool"] = mensaje.name
    return datos


def guardar_traza() -> str:
    """Escribe en RUTA_TRAZA el caso, los modelos usados, la traza de las tools
    y los mensajes del agente. Retorna la ruta del archivo."""
    import os
    os.makedirs(os.path.dirname(RUTA_TRAZA), exist_ok=True)
    datos = {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "modelos": {
            "agente": LLM_AGENTE, "prompts": LLM_PROMPTS, "imagenes": MODELO_FLUX,
            "vision": LLM_VISION, "diagnostico": LLM_DIAGNOSTICO,
        },
        "contexto_usuario": REGISTRO["contexto_usuario"],
        "traza_tools": REGISTRO["traza"],
        "mensajes_agente": REGISTRO["mensajes_agente"],
    }
    with open(RUTA_TRAZA, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2, default=str)
    return RUTA_TRAZA


# ---------------------------------------------------------------------------
# TOOL 1 - generar_imagen_flux
# ---------------------------------------------------------------------------
# Parámetros de generación de FLUX.1-schnell (pocos pasos, resolución moderada)
FLUX_PASOS = 4            # schnell está destilado para generar en ~4 pasos
FLUX_ANCHO = 768          # formato horizontal: plano general del aula
FLUX_ALTO = 512
SEMILLA_BASE = 42         # aula_01 -> 42, aula_02 -> 43, ... (reproducible)
MAX_PALABRAS_PROMPT = 70

# Ejecución de FLUX.1-schnell:
# - "space": Space oficial de Black Forest Labs en Hugging Face (gradio_client).
#            Gratis, con la cuota diaria de GPU de la cuenta del HF_TOKEN.
# - "api":   Inference API de Hugging Face (InferenceClient). Requiere créditos.
# - "local": diffusers en GPU, cuantizado a 4 bits (requiere más de 12 GB de RAM).
MODO_FLUX = "space"
ESPACIO_FLUX = "black-forest-labs/FLUX.1-schnell"

# Clientes que se crean una sola vez, fuera de la tool.
PIPE_FLUX = None
# El agente puede pedir varias imágenes a la vez (llamadas en paralelo). Este candado
# hace que FLUX genere una por una: en paralelo, cada petición reserva cuota de GPU
# del Space al mismo tiempo y la cuota gratuita se agota.
CANDADO_FLUX = threading.Lock()
CLIENTE_GROQ = None

# Plantilla del prompt que recibe el LLM 1 (Groq). Estrategia de prompt engineering:
# - rol fijo (experto en prompts para modelos de difusión),
# - contexto del caso (parámetros del usuario),
# - un ENFOQUE distinto por variación para que las 5 aulas sean diferentes,
# - estilo y restricciones fijos para que las 5 sean comparables entre sí,
# - formato de salida estricto (solo el prompt, en inglés, <= 70 palabras).
SYSTEM_PROMPT_FLUX = (
    "You are an expert prompt engineer for text-to-image diffusion models "
    "(FLUX.1). You write precise, visual, concrete prompts in English. "
    "You answer ONLY with the final prompt: no titles, no quotes, no explanations."
)

PLANTILLA_PROMPT_FLUX = """Write ONE prompt for FLUX.1 that shows a classroom design proposal.

Case (parameters given by the user, in Spanish):
- Educational level: {nivel_educativo}
- Climate: {clima}
- Number of students: {num_estudiantes} (show that many desks/seats)
- Budget: {presupuesto}
- Special needs: {necesidades_especiales}

Design focus of this variation ({variacion} of 5): {enfoque}
{detalle_enfoque}

Fixed style (always include): realistic photograph, wide-angle general shot of
the whole classroom, natural daylight, eye-level camera, sharp details.

Restrictions (always include): no text, letters or signs in the image; no
people in the foreground; the entire classroom must be visible.

Rules: describe concrete visible elements (furniture layout, windows, fans,
lighting, colors, floor, accessibility features). Make the design focus
clearly visible. Return only the prompt, in English, maximum {max_palabras} words."""

# Detalle visual de cada enfoque, para que la diferencia se note en la imagen
DETALLE_ENFOQUES = {
    1: "Desks aligned in straight rows facing the board; conventional layout.",
    2: "Large open windows on both sides, cross ventilation, ceiling fans, "
       "bright natural light, light-colored walls.",
    3: "Tables grouped in clusters of 4-6 students, flexible furniture, "
       "wide aisles between groups, collaborative corners.",
    4: "Fully accessible: an entrance ramp, wide circulation paths, an "
       "adapted desk for a wheelchair user and free turning space.",
    5: "Low-cost improvements: recycled or simple wooden furniture, painted "
       "walls, handmade decorations, plants, simple fans.",
}


def cargar_pipeline_flux():
    """Prepara FLUX.1-schnell una sola vez y lo deja en PIPE_FLUX.
    Se ejecuta antes de crear el agente.

    - MODO_FLUX = "space": se conecta al Space oficial de FLUX.1-schnell en
      Hugging Face con gradio_client y el HF_TOKEN.
    - MODO_FLUX = "api": crea el cliente de la Inference API de Hugging Face
      con el HF_TOKEN.
    - MODO_FLUX = "local": carga el pipeline en la GPU, con el transformer y
      el codificador T5-XXL cuantizados a 4 bits (NF4) y offload a CPU.
    """
    global PIPE_FLUX
    if PIPE_FLUX is not None:
        return PIPE_FLUX
    if MODO_FLUX in ("space", "api"):
        import os
        if not os.environ.get("HF_TOKEN"):
            from google.colab import userdata
            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    if MODO_FLUX == "space":
        import inspect
        from gradio_client import Client
        # el parámetro del token cambió de nombre entre versiones de gradio_client
        nombre = "token" if "token" in inspect.signature(Client.__init__).parameters else "hf_token"
        PIPE_FLUX = Client(ESPACIO_FLUX, **{nombre: os.environ["HF_TOKEN"]})
        return PIPE_FLUX
    if MODO_FLUX == "api":
        from huggingface_hub import InferenceClient
        PIPE_FLUX = InferenceClient(provider="auto", api_key=os.environ["HF_TOKEN"])
        return PIPE_FLUX
    import torch
    from diffusers import FluxPipeline, PipelineQuantizationConfig

    cuantizacion = PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.bfloat16,
        },
        components_to_quantize=["transformer", "text_encoder_2"],
    )
    pipe = FluxPipeline.from_pretrained(
        MODELO_FLUX,
        quantization_config=cuantizacion,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()
    PIPE_FLUX = pipe
    return PIPE_FLUX


def obtener_cliente_groq():
    """Crea (una vez) el cliente de Groq. La key se lee de los Secrets de
    Colab con userdata.get("GROQ_API_KEY") o de la variable de entorno."""
    global CLIENTE_GROQ
    if CLIENTE_GROQ is None:
        import os
        from groq import Groq
        if not os.environ.get("GROQ_API_KEY"):
            from google.colab import userdata
            os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
        CLIENTE_GROQ = Groq()
    return CLIENTE_GROQ


def construir_prompt_flux(variacion: int, nivel_educativo: str, clima: str,
                          num_estudiantes: int, presupuesto: str,
                          necesidades_especiales: str) -> str:
    """LLM 1: llena la plantilla con los parámetros del usuario y el enfoque
    de la variación, y le pide a Groq el prompt para FLUX.
    Si la API responde 429 (límite de uso), espera un minuto y reintenta."""
    import time
    mensaje = PLANTILLA_PROMPT_FLUX.format(
        nivel_educativo=nivel_educativo, clima=clima,
        num_estudiantes=num_estudiantes, presupuesto=presupuesto,
        necesidades_especiales=necesidades_especiales, variacion=variacion,
        enfoque=ENFOQUES[variacion], detalle_enfoque=DETALLE_ENFOQUES[variacion],
        max_palabras=MAX_PALABRAS_PROMPT,
    )
    cliente = obtener_cliente_groq()
    for intento in range(2):
        try:
            respuesta = cliente.chat.completions.create(
                model=LLM_PROMPTS,
                messages=[{"role": "system", "content": SYSTEM_PROMPT_FLUX},
                          {"role": "user", "content": mensaje}],
                temperature=0.7,
                max_completion_tokens=1024,   # incluye tokens de razonamiento
                reasoning_effort="low",
            )
            break
        except Exception as e:
            if "429" in str(e) and intento == 0:
                time.sleep(60)
            else:
                raise
    prompt = (respuesta.choices[0].message.content or "").strip().strip('"')
    if not prompt:
        raise ValueError("Groq devolvió un prompt vacío")
    # Recorte de seguridad: FLUX pierde detalle con prompts muy largos
    palabras = prompt.split()
    if len(palabras) > MAX_PALABRAS_PROMPT + 15:
        prompt = " ".join(palabras[:MAX_PALABRAS_PROMPT + 15])
    return prompt


def generar_con_flux(prompt: str, semilla: int, ruta: str) -> None:
    """Genera la imagen con FLUX.1-schnell y la guarda en `ruta`.
    Usa una semilla fija para que el resultado sea reproducible."""
    import os
    if PIPE_FLUX is None:
        raise RuntimeError("FLUX no está cargado: ejecutar cargar_pipeline_flux() antes")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    if MODO_FLUX == "space":
        from PIL import Image
        # Entradas del Space: prompt, seed, randomize_seed, width, height, pasos
        resultado, _ = PIPE_FLUX.predict(
            prompt, semilla, False, FLUX_ANCHO, FLUX_ALTO, FLUX_PASOS,
            api_name="/infer",
        )
        archivo = resultado if isinstance(resultado, str) else resultado["path"]
        Image.open(archivo).convert("RGB").save(ruta)
        return
    if MODO_FLUX == "api":
        imagen = PIPE_FLUX.text_to_image(
            prompt,
            model=MODELO_FLUX,
            num_inference_steps=FLUX_PASOS,
            width=FLUX_ANCHO,
            height=FLUX_ALTO,
            seed=semilla,
        )
        imagen.save(ruta)
        return
    import torch
    generador = torch.Generator("cpu").manual_seed(semilla)
    imagen = PIPE_FLUX(
        prompt=prompt,
        num_inference_steps=FLUX_PASOS,
        guidance_scale=0.0,          # schnell no usa guidance
        max_sequence_length=256,     # límite de tokens de T5 para schnell
        width=FLUX_ANCHO,
        height=FLUX_ALTO,
        generator=generador,
    ).images[0]
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    imagen.save(ruta)


@tool
def generar_imagen_flux(variacion: int, nivel_educativo: str, clima: str,
                        num_estudiantes: int, presupuesto: str,
                        necesidades_especiales: str = "ninguna") -> str:
    """Genera UNA imagen de un aula con FLUX.1. El prompt lo construye un LLM
    de Groq (LLM_PROMPTS) a partir de los parámetros del usuario y del enfoque
    de la variación (1 a 5). Llamar una vez por cada variación.

    - Prompt: Groq (LLM_PROMPTS) con PLANTILLA_PROMPT_FLUX.
    - Imagen: FLUX.1-schnell, preparado antes con cargar_pipeline_flux().

    Salida JSON:
    {
      "id_imagen": "aula_01",
      "variacion": 1,
      "enfoque": "aula tradicional en filas",
      "prompt": "<prompt en inglés generado por el LLM>",
      "ruta": "imagenes/aula_01.png",
      "modelo": "black-forest-labs/FLUX.1-schnell",
      "semilla": 42
    }
    """
    entrada = locals().copy()
    if variacion not in ENFOQUES:
        return json.dumps({"error": f"variacion debe estar entre 1 y 5 (llegó {variacion})"})
    id_imagen = f"aula_{variacion:02d}"
    ruta = f"{CARPETA_IMAGENES}/{id_imagen}.png"
    semilla = SEMILLA_BASE + variacion - 1
    # Los parámetros que el agente recogió del usuario quedan guardados para
    # las tools de análisis y diagnóstico
    REGISTRO["contexto_usuario"] = {
        "nivel_educativo": nivel_educativo, "clima": clima,
        "num_estudiantes": num_estudiantes, "presupuesto": presupuesto,
        "necesidades_especiales": necesidades_especiales,
    }
    if PIPE_FLUX is None:  # se revisa antes de llamar a Groq
        error = {"error": "FLUX no está cargado: ejecutar cargar_pipeline_flux() antes del agente"}
        registrar_traza("generar_imagen_flux", entrada, error)
        return json.dumps(error, ensure_ascii=False)

    # 1) LLM 1 (Groq) construye el prompt
    try:
        prompt = construir_prompt_flux(variacion, nivel_educativo, clima,
                                       num_estudiantes, presupuesto,
                                       necesidades_especiales)
    except Exception as e:
        error = {"error": f"Fallo de Groq al crear el prompt: {e}"}
        registrar_traza("generar_imagen_flux", entrada, error)
        return json.dumps(error, ensure_ascii=False)

    # 2) FLUX.1-schnell genera y guarda la imagen
    try:
        with CANDADO_FLUX:   # una imagen a la vez
            generar_con_flux(prompt, semilla, ruta)
    except Exception as e:
        try:  # en modo local, liberar la memoria de la GPU
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        error = {"error": f"Fallo de FLUX al generar la imagen: {e}", "prompt": prompt}
        registrar_traza("generar_imagen_flux", entrada, error)
        return json.dumps(error, ensure_ascii=False)

    salida = {
        "id_imagen": id_imagen,
        "variacion": variacion,
        "enfoque": ENFOQUES[variacion],
        "prompt": prompt,
        "ruta": ruta,
        "modelo": MODELO_FLUX,
        "semilla": semilla,
    }
    REGISTRO["imagenes"][id_imagen] = salida
    return _ok("generar_imagen_flux", entrada, salida)


# ---------------------------------------------------------------------------
# ANÁLISIS Y DIAGNÓSTICO - utilidades de analizar_imagen y resolver_problema
# ---------------------------------------------------------------------------
MODELO_GEMINI_VISION = None   # se crea una sola vez con obtener_gemini_vision()
CANDADO_GEMINI = threading.Lock()   # los análisis se hacen uno por uno

# Temperatura recomendada para Gemini 3; la consistencia la dan la rúbrica,
# el parser de Pydantic y el reintento.
TEMPERATURA_VISION = 1.0
TEMPERATURA_DIAGNOSTICO = 1.0
MODELO_GEMINI_DIAGNOSTICO = None   # se crea una sola vez con obtener_gemini_diagnostico()

# Rúbrica de 1 a 5 por criterio, para que todas las aulas se evalúen igual.
RUBRICA = {
    "iluminacion": {
        1: "aula oscura, sin ventanas visibles ni luz artificial suficiente",
        3: "luz aceptable pero con zonas oscuras o reflejos sobre el tablero",
        5: "luz natural abundante y pareja en todos los puestos, más luz artificial de apoyo",
    },
    "ventilacion": {
        1: "sin ventanas que se abran ni ventiladores; sensación de encierro",
        3: "algunas ventanas o un ventilador, sin ventilación cruzada",
        5: "ventilación cruzada (ventanas en lados opuestos) y ventiladores; apta para clima cálido",
    },
    "distribucion": {
        1: "puestos amontonados, pasillos bloqueados, no caben los estudiantes",
        3: "orden funcional pero rígido o con poco espacio de circulación",
        5: "mobiliario ordenado y flexible, pasillos amplios, todos ven el tablero",
    },
    "accesibilidad": {
        1: "escalones o barreras; una silla de ruedas no podría entrar ni moverse",
        3: "se puede entrar, pero la circulación o el puesto adaptado son limitados",
        5: "rampa o acceso a nivel, pasillos anchos, giro libre y puesto adaptado",
    },
    "ambiente_color": {
        1: "aula descuidada, desordenada o con colores oscuros y pesados",
        3: "aula limpia pero neutra, sin elementos que la hagan agradable",
        5: "colores claros y cálidos, orden, plantas o material pedagógico; ambiente acogedor",
    },
}

SYSTEM_ANALISIS = (
    "Eres un experto en diseño de ambientes de aprendizaje y bienestar estudiantil. "
    "Evalúas fotografías de aulas de forma objetiva, basándote solo en lo que se ve "
    "en la imagen. Respondes únicamente con el JSON pedido, en español."
)

PLANTILLA_ANALISIS = """Evalúa el aula de la imagen para este caso:
{contexto}

La imagen se generó con este prompt (enfoque "{enfoque}"):
"{prompt}"

Puntúa cada criterio de 1 (muy malo) a 5 (excelente) con esta rúbrica
(2 y 4 son puntos intermedios):
{rubrica}

Además:
- "observaciones": un objeto con UNA frase corta por cada criterio
  (claves: {claves}), explicando qué ves que justifica el puntaje.
- "fortalezas" y "problemas": de 2 a 4 frases cortas cada uno, pensando en el caso.
- "coincide_con_prompt": true si la imagen muestra lo principal que pedía el prompt.

{formato}"""

SYSTEM_DIAGNOSTICO = (
    "Eres un asesor en diseño de ambientes de aprendizaje para instituciones "
    "educativas públicas de Colombia. Con base en evaluaciones de varias propuestas "
    "de aula, emites un diagnóstico claro y recomendaciones realistas y priorizadas. "
    "Respondes únicamente con el JSON pedido, en español."
)

PLANTILLA_DIAGNOSTICO = """Caso del usuario:
{contexto}

Se evaluaron {n} propuestas de aula. Para cada una tienes su enfoque, los puntajes
(1 a 5), el Índice de Bienestar (0-100), las fortalezas y los problemas:

{evaluaciones}

Tareas:
1. "diagnostico_general": 3 a 5 frases sobre qué tan bien responden las propuestas
   al caso y cuáles son las carencias comunes.
2. "aula_recomendada": el id de la mejor opción para ESTE caso (no solo la de mayor
   índice: considera el presupuesto y las necesidades especiales).
3. "ranking": TODOS estos ids ordenados de mejor a peor: {ids}.
4. "recomendaciones": de 4 a 6 acciones concretas para mejorar el aula recomendada,
   realistas para un presupuesto {presupuesto}. "aspecto" debe ser uno de: {claves}.
   "prioridad": alta, media o baja; "costo": bajo, medio o alto.
5. "justificacion": por qué elegiste esa aula y ese orden, citando puntajes o índices.

{formato}"""


def _texto_respuesta(respuesta) -> str:
    """Saca el texto de la respuesta de un chat model de LangChain.
    Gemini 3 puede devolver el contenido como lista de bloques en vez de str."""
    contenido = respuesta.content
    if isinstance(contenido, str):
        return contenido
    partes = []
    for bloque in contenido:
        if isinstance(bloque, str):
            partes.append(bloque)
        elif isinstance(bloque, dict) and bloque.get("type") == "text":
            partes.append(bloque.get("text", ""))
    return "".join(partes)


def _contexto_caso() -> str:
    """Texto con los parámetros del usuario guardados en REGISTRO."""
    ctx = REGISTRO.get("contexto_usuario") or {}
    if not ctx:
        return "- (sin parámetros registrados del usuario)"
    return "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in ctx.items())


def obtener_gemini_vision():
    """Crea (una vez) el modelo de visión de Gemini con ChatGoogleGenerativeAI.
    La clave se lee de los Secrets de Colab o de la variable de entorno."""
    global MODELO_GEMINI_VISION
    if MODELO_GEMINI_VISION is None:
        import os
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not os.environ.get("GOOGLE_API_KEY"):
            from google.colab import userdata
            os.environ["GOOGLE_API_KEY"] = userdata.get("GOOGLE_API_KEY")
        MODELO_GEMINI_VISION = ChatGoogleGenerativeAI(
            model=LLM_VISION,
            temperature=TEMPERATURA_VISION,
            google_api_key=os.environ["GOOGLE_API_KEY"],
        )
    return MODELO_GEMINI_VISION


def _con_reintento_429(funcion):
    """Ejecuta `funcion`; si la API responde 429 (límite de uso), espera
    un minuto y reintenta una sola vez."""
    import time
    try:
        return funcion()
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            time.sleep(60)
            return funcion()
        raise


def analizar_con_gemini(id_imagen: str) -> AnalisisImagen:
    """LLM 2: envía la imagen (base64) y el prompt de análisis a Gemini y
    valida la respuesta con PydanticOutputParser.
    Si la respuesta no cumple el formato, reintenta una vez indicándole el error."""
    import base64
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.output_parsers import PydanticOutputParser

    datos_imagen = REGISTRO["imagenes"][id_imagen]
    with open(datos_imagen["ruta"], "rb") as f:
        imagen_b64 = base64.b64encode(f.read()).decode("utf-8")

    parser = PydanticOutputParser(pydantic_object=AnalisisImagen)
    rubrica = "\n".join(
        f"- {c}: " + "; ".join(f"{p} = {d}" for p, d in niveles.items())
        for c, niveles in RUBRICA.items()
    )
    texto = PLANTILLA_ANALISIS.format(
        contexto=_contexto_caso(),
        enfoque=datos_imagen.get("enfoque", ""),
        prompt=datos_imagen.get("prompt", ""),
        rubrica=rubrica,
        claves=", ".join(CRITERIOS),
        formato=parser.get_format_instructions(),
    )
    mensajes = [
        SystemMessage(content=SYSTEM_ANALISIS),
        HumanMessage(content=[
            {"type": "text", "text": texto},
            {"type": "image_url", "image_url": f"data:image/png;base64,{imagen_b64}"},
        ]),
    ]
    modelo = obtener_gemini_vision()
    ultimo_error = None
    for _ in range(2):
        respuesta = _con_reintento_429(lambda: modelo.invoke(mensajes))
        texto_resp = _texto_respuesta(respuesta)
        try:
            return parser.parse(texto_resp)
        except Exception as e:
            ultimo_error = e
            mensajes = mensajes + [
                respuesta,
                HumanMessage(content=f"Tu respuesta no cumplió el formato ({e}). "
                                     "Responde de nuevo SOLO con el JSON válido."),
            ]
    raise ValueError(f"Gemini no devolvió un JSON válido: {ultimo_error}")


def obtener_gemini_diagnostico():
    """Crea (una vez) el modelo de diagnóstico (LLM 3) con ChatGoogleGenerativeAI.
    Usa la misma GOOGLE_API_KEY que el modelo de visión."""
    global MODELO_GEMINI_DIAGNOSTICO
    if MODELO_GEMINI_DIAGNOSTICO is None:
        import os
        from langchain_google_genai import ChatGoogleGenerativeAI
        obtener_gemini_vision()   # asegura que la key esté cargada
        MODELO_GEMINI_DIAGNOSTICO = ChatGoogleGenerativeAI(
            model=LLM_DIAGNOSTICO,
            temperature=TEMPERATURA_DIAGNOSTICO,
            google_api_key=os.environ["GOOGLE_API_KEY"],
        )
    return MODELO_GEMINI_DIAGNOSTICO


def diagnosticar_con_gemini(ids_imagenes: List[str]) -> Diagnostico:
    """LLM 3: arma el resumen de las evaluaciones y pide el diagnóstico a
    Gemini (LLM_DIAGNOSTICO) con un rol propio de asesor. Valida con
    PydanticOutputParser y revisa que los ids devueltos existan."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.output_parsers import PydanticOutputParser

    parser = PydanticOutputParser(pydantic_object=Diagnostico)
    indices = {r["id_imagen"]: r for r in REGISTRO["indices"]["resultados"]}
    bloques = []
    for i in ids_imagenes:
        a = REGISTRO["analisis"][i]
        enfoque = REGISTRO["imagenes"].get(i, {}).get("enfoque", "")
        bloques.append(
            f"[{i}] enfoque: {enfoque}\n"
            f"  puntajes: {json.dumps(a['puntajes'], ensure_ascii=False)}\n"
            f"  índice: {indices[i]['indice']} ({indices[i]['nivel']})\n"
            f"  fortalezas: {'; '.join(a['fortalezas'])}\n"
            f"  problemas: {'; '.join(a['problemas'])}"
        )
    presupuesto = (REGISTRO.get("contexto_usuario") or {}).get("presupuesto", "dado")
    texto = PLANTILLA_DIAGNOSTICO.format(
        contexto=_contexto_caso(),
        n=len(ids_imagenes),
        evaluaciones="\n\n".join(bloques),
        ids=", ".join(ids_imagenes),
        presupuesto=presupuesto,
        claves=", ".join(CRITERIOS),
        formato=parser.get_format_instructions(),
    )
    mensajes = [SystemMessage(content=SYSTEM_DIAGNOSTICO), HumanMessage(content=texto)]
    modelo = obtener_gemini_diagnostico()
    ultimo_error = None
    for _ in range(2):
        respuesta = _con_reintento_429(lambda: modelo.invoke(mensajes))
        texto_resp = _texto_respuesta(respuesta)
        try:
            diagnostico = parser.parse(texto_resp)
            if diagnostico.aula_recomendada not in ids_imagenes:
                raise ValueError(f"aula_recomendada '{diagnostico.aula_recomendada}' no es un id válido")
            if sorted(diagnostico.ranking) != sorted(ids_imagenes):
                raise ValueError(f"el ranking debe tener exactamente estos ids: {ids_imagenes}")
            return diagnostico
        except Exception as e:
            ultimo_error = e
            mensajes = mensajes + [
                respuesta,
                HumanMessage(content=f"Tu respuesta no cumplió el formato ({e}). "
                                     "Responde de nuevo SOLO con el JSON válido."),
            ]
    raise ValueError(f"Gemini no devolvió un diagnóstico válido: {ultimo_error}")


# ---------------------------------------------------------------------------
# TOOL 2 - analizar_imagen
# ---------------------------------------------------------------------------
@tool
def analizar_imagen(id_imagen: str) -> str:
    """Analiza una imagen ya generada con Gemini (LLM_VISION).
    Puntúa cada criterio de CRITERIOS de 1 (muy malo) a 5 (excelente).

    - ChatGoogleGenerativeAI(model=LLM_VISION), enviando la imagen en base64
      dentro de un HumanMessage (contenido tipo "image_url"), con RUBRICA.
    - Parseo con PydanticOutputParser(pydantic_object=AnalisisImagen).

    Salida JSON:
    {
      "id_imagen": "aula_01",
      "puntajes": {"iluminacion": 4, "ventilacion": 3, "distribucion": 2,
                   "accesibilidad": 3, "ambiente_color": 4},
      "observaciones": {"iluminacion": "<texto>", ...},
      "fortalezas": ["<texto>", ...],
      "problemas": ["<texto>", ...],
      "coincide_con_prompt": true
    }
    """
    entrada = {"id_imagen": id_imagen}
    if id_imagen not in REGISTRO["imagenes"]:
        error = {"error": f"No existe la imagen {id_imagen}"}
        registrar_traza("analizar_imagen", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    try:
        with CANDADO_GEMINI:   # un análisis a la vez, para no exceder el límite por minuto
            analisis = analizar_con_gemini(id_imagen)
    except Exception as e:
        error = {"error": f"Fallo de Gemini al analizar {id_imagen}: {e}"}
        registrar_traza("analizar_imagen", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    salida = {"id_imagen": id_imagen, "modelo": LLM_VISION, **analisis.model_dump()}
    REGISTRO["analisis"][id_imagen] = salida
    return _ok("analizar_imagen", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 3 - calcular_indice_bienestar (tool adicional 1)
# ---------------------------------------------------------------------------
@tool
def calcular_indice_bienestar(ids_imagenes: List[str]) -> str:
    """Calcula el Índice de Bienestar (0-100) de cada aula ya analizada,
    ponderando los puntajes con los pesos de CRITERIOS. No usa LLM.

    Salida JSON:
    {
      "pesos": {...},
      "resultados": [{"id_imagen": "aula_01", "indice": 68.0, "nivel": "medio"}, ...],
      "mejor_aula": "aula_03"
    }
    nivel: bajo (<50), medio (50-74), alto (>=75)
    """
    entrada = {"ids_imagenes": ids_imagenes}
    if not ids_imagenes:
        error = {"error": "La lista de ids está vacía"}
        registrar_traza("calcular_indice_bienestar", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    resultados = []
    for i in ids_imagenes:
        a = REGISTRO["analisis"].get(i)
        if a is None:
            error = {"error": f"Falta analizar {i}"}
            registrar_traza("calcular_indice_bienestar", entrada, error)
            return json.dumps(error, ensure_ascii=False)
        prom = sum(a["puntajes"][c] * w for c, w in CRITERIOS.items())  # 1..5
        indice = round((prom - 1) / 4 * 100, 1)
        nivel = "alto" if indice >= 75 else "medio" if indice >= 50 else "bajo"
        resultados.append({"id_imagen": i, "indice": indice, "nivel": nivel})
    mejor = max(resultados, key=lambda r: r["indice"])["id_imagen"]
    salida = {"pesos": CRITERIOS, "resultados": resultados, "mejor_aula": mejor}
    REGISTRO["indices"] = salida
    return _ok("calcular_indice_bienestar", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 4 - resolver_problema
# ---------------------------------------------------------------------------
@tool
def resolver_problema(ids_imagenes: List[str]) -> str:
    """Emite el diagnóstico final con Gemini (LLM_DIAGNOSTICO) usando los
    análisis, los índices y el contexto del usuario guardados en REGISTRO.

    - ChatGoogleGenerativeAI(model=LLM_DIAGNOSTICO) con un rol propio
      (SYSTEM_DIAGNOSTICO: "asesor en diseño de ambientes de aprendizaje").
    - Pedir el formato con parser.get_format_instructions() y validar con
      PydanticOutputParser(pydantic_object=Diagnostico).

    Salida JSON:
    {
      "diagnostico_general": "<texto>",
      "aula_recomendada": "aula_03",
      "ranking": ["aula_03", "aula_05", ...],
      "recomendaciones": [
        {"aspecto": "iluminacion", "accion": "<texto>",
         "prioridad": "alta|media|baja", "costo": "bajo|medio|alto"}, ...
      ],
      "justificacion": "<texto>"
    }
    """
    entrada = {"ids_imagenes": ids_imagenes}
    if REGISTRO["indices"] is None:
        error = {"error": "Primero ejecutar calcular_indice_bienestar"}
        registrar_traza("resolver_problema", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    faltan = [i for i in ids_imagenes if i not in REGISTRO["analisis"]]
    if faltan:
        error = {"error": f"Faltan análisis de: {faltan}"}
        registrar_traza("resolver_problema", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    try:
        diagnostico = diagnosticar_con_gemini(list(ids_imagenes))
    except Exception as e:
        error = {"error": f"Fallo de Gemini en el diagnóstico: {e}"}
        registrar_traza("resolver_problema", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    salida = {"modelo": LLM_DIAGNOSTICO, **diagnostico.model_dump()}
    REGISTRO["diagnostico"] = salida
    return _ok("resolver_problema", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 5 - generar_reporte (tool adicional 2)
# ---------------------------------------------------------------------------
def _celda(texto) -> str:
    """Limpia un texto para ponerlo dentro de una tabla de Markdown."""
    return str(texto).replace("|", "/").replace("\n", " ")


def armar_reporte(titulo_caso: str) -> str:
    """Arma el reporte del caso en Markdown con lo que hay en REGISTRO:
    caso, modelos, resumen de índices, detalle de cada aula y diagnóstico.
    Las imágenes se enlazan con rutas relativas (../imagenes/...)."""
    indices = {r["id_imagen"]: r for r in (REGISTRO["indices"] or {}).get("resultados", [])}
    diag = REGISTRO["diagnostico"]
    L = [f"# {titulo_caso}", "",
         f"Generado el {datetime.now():%Y-%m-%d %H:%M}.", "",
         "## 1. Caso del usuario", "", _contexto_caso(), "",
         "## 2. Modelos", "",
         f"- Agente (orquestador): `{LLM_AGENTE}`",
         f"- LLM 1, prompts para FLUX: `{LLM_PROMPTS}`",
         f"- Generación de imágenes: `{MODELO_FLUX}`",
         f"- LLM 2, análisis de imágenes: `{LLM_VISION}`",
         f"- LLM 3, diagnóstico: `{LLM_DIAGNOSTICO}`", "",
         "## 3. Resumen de las propuestas", "",
         "| Aula | Enfoque | Índice de bienestar | Nivel |",
         "|---|---|---|---|"]
    for i, img in REGISTRO["imagenes"].items():
        ind = indices.get(i, {})
        L.append(f"| {i} | {_celda(img['enfoque'])} | {ind.get('indice', '-')} | {ind.get('nivel', '-')} |")

    L += ["", "## 4. Detalle de cada aula", ""]
    for i, img in REGISTRO["imagenes"].items():
        L += [f"### {i}: {img['enfoque']}", "",
              f"![{i}](../{img['ruta']})", "",
              f"**Prompt** (semilla {img['semilla']}): {img['prompt']}", ""]
        a = REGISTRO["analisis"].get(i)
        if a is None:
            L += ["_Esta aula no se analizó._", ""]
            continue
        L += ["| Criterio | Puntaje (1-5) | Observación |", "|---|---|---|"]
        for c in CRITERIOS:
            L.append(f"| {c} | {a['puntajes'][c]} | {_celda(a['observaciones'].get(c, ''))} |")
        L += ["", "**Fortalezas:** " + "; ".join(a["fortalezas"]), "",
              "**Problemas:** " + "; ".join(a["problemas"]), ""]

    L += ["## 5. Diagnóstico", ""]
    if diag is None:
        L += ["_No se ejecutó resolver_problema._", ""]
    else:
        L += [diag["diagnostico_general"], "",
              f"**Aula recomendada:** {diag['aula_recomendada']}", "",
              f"**Ranking:** {' > '.join(diag['ranking'])}", "",
              "| Prioridad | Costo | Aspecto | Acción |", "|---|---|---|---|"]
        for r in diag["recomendaciones"]:
            L.append(f"| {r['prioridad']} | {r['costo']} | {_celda(r['aspecto'])} | {_celda(r['accion'])} |")
        L += ["", f"**Justificación:** {diag['justificacion']}", ""]

    L += ["## 6. Trazabilidad", "",
          f"Se registraron {len(REGISTRO['traza'])} llamadas a tools. "
          f"La traza completa está en `{RUTA_TRAZA}`.", ""]
    return "\n".join(L)


@tool
def generar_reporte(titulo_caso: str) -> str:
    """Genera el reporte del caso (Markdown) con imágenes, prompts, análisis,
    índices y diagnóstico, y guarda la traza completa en RUTA_TRAZA.
    Llamar al final, después de resolver_problema.

    Salida JSON:
    {
      "ruta_reporte": "reportes/reporte_caso.md",
      "ruta_traza": "logs/traza.json",
      "num_imagenes": 5
    }
    """
    import os
    entrada = {"titulo_caso": titulo_caso}
    if not REGISTRO["imagenes"]:
        error = {"error": "No hay imágenes: ejecutar primero generar_imagen_flux"}
        registrar_traza("generar_reporte", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    salida = {
        "ruta_reporte": f"{CARPETA_REPORTES}/reporte_caso.md",
        "ruta_traza": RUTA_TRAZA,
        "num_imagenes": len(REGISTRO["imagenes"]),
    }
    try:
        os.makedirs(CARPETA_REPORTES, exist_ok=True)
        with open(salida["ruta_reporte"], "w", encoding="utf-8") as f:
            f.write(armar_reporte(titulo_caso))
        registrar_traza("generar_reporte", entrada, salida)
        guardar_traza()   # se guarda después de registrar, para incluir este evento
    except Exception as e:
        error = {"error": f"No se pudo escribir el reporte o la traza: {e}"}
        registrar_traza("generar_reporte", entrada, error)
        return json.dumps(error, ensure_ascii=False)
    return json.dumps(salida, ensure_ascii=False)


# Lista de tools que se le entrega al agente
TOOLS = [generar_imagen_flux, analizar_imagen, calcular_indice_bienestar,
         resolver_problema, generar_reporte]
