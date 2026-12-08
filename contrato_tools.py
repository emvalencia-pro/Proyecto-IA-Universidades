"""
CONTRATO DE TOOLS - Práctica 3 (Introducción a la IA, UNAL Medellín)
Grupo 1 · Equipo 6
Dominio: Ambientes de aprendizaje - diseño de aulas para el bienestar estudiantil

Este archivo define la "interfaz" que todos respetan:
- Nombre, parámetros y salida (JSON) de cada tool.
- Modelos Pydantic con la estructura de cada salida (se usan con
  PydanticOutputParser, como en el notebook 12-04 del curso).
- Un registro compartido (REGISTRO) donde las tools guardan y leen resultados.
- Cada tool trae una versión MOCK (datos de prueba con el formato correcto) para
  que el Bloque 3 pueda armar el agente sin esperar a los demás. Cada
  responsable reemplaza el bloque MOCK por su implementación real SIN cambiar
  la firma ni la estructura de salida.

Librerías: solo las del material del curso (carpeta diapositivas/):
- langchain>=1 (create_agent, 12-05/12-06), langchain_core.tools.tool,
  langchain_core.output_parsers.PydanticOutputParser (12-04)
- langchain-google-genai: ChatGoogleGenerativeAI (12-01 a 12-06)
- groq: SDK directo `from groq import Groq` (10-03)
- FLUX.1 local con el notebook de clase 11-05 (diapositiva IA_Generativa-Imágenes)

Reglas generales
1. Toda tool retorna un string JSON (json.dumps(..., ensure_ascii=False)).
2. Si algo falla, retornar {"error": "<descripción>"} en vez de lanzar excepción.
3. Las tools se pasan IDs (ej. "aula_01"), no imágenes ni textos largos.
   Los datos completos viven en REGISTRO.
4. Toda tool llama a registrar_traza() al terminar (trazabilidad).
5. Keys únicas del grupo en los Secrets de Colab, leídas con
   userdata.get("GROQ_API_KEY"), userdata.get("GOOGLE_API_KEY") y
   userdata.get("HF_TOKEN"). Nunca escribirlas en el código.

Flujo esperado del agente:
  generar_imagen_flux x5 -> analizar_imagen x5 -> calcular_indice_bienestar
  -> resolver_problema -> generar_reporte
"""

import json
from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# CONFIGURACIÓN COMPARTIDA (decidir en grupo y no cambiar después)
# ---------------------------------------------------------------------------
MODELO_FLUX = "black-forest-labs/FLUX.1-schnell"   # local, como en el notebook 11-05

# Modelos tomados de los notebooks del curso
LLM_AGENTE = "gemini-3.1-flash-lite"       # orquesta el agente (como en 12-06)
LLM_PROMPTS = "openai/gpt-oss-20b"         # Groq: construye prompts para FLUX (10-03)
LLM_VISION = "gemini-3.5-flash"            # Gemini: analiza las imágenes (10-07/10-08)
LLM_DIAGNOSTICO = "openai/gpt-oss-20b"     # Groq: diagnóstico, con su propio rol y prompt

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

# Enfoques de las 5 variaciones (estrategia de prompt engineering controlada)
ENFOQUES = {
    1: "aula tradicional en filas",
    2: "énfasis en iluminación y ventilación natural",
    3: "distribución flexible y colaborativa por grupos",
    4: "aula inclusiva y accesible",
    5: "adecuación de bajo presupuesto",
}


# ---------------------------------------------------------------------------
# ESQUEMAS DE SALIDA (Pydantic) - usar con PydanticOutputParser (notebook 12-04)
# ---------------------------------------------------------------------------
class Puntajes(BaseModel):
    iluminacion: int = Field(ge=1, le=5, description="Luz natural y artificial")
    ventilacion: int = Field(ge=1, le=5, description="Ventanas, flujo de aire, ventiladores")
    distribucion: int = Field(ge=1, le=5, description="Organización del mobiliario y circulación")
    accesibilidad: int = Field(ge=1, le=5, description="Acceso para silla de ruedas, espacios libres")
    ambiente_color: int = Field(ge=1, le=5, description="Colores, orden y sensación general")


class AnalisisImagen(BaseModel):
    """Salida del LLM de visión (Bloque 2, analizar_imagen)."""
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
    """Salida del LLM de diagnóstico (Bloque 2, resolver_problema)."""
    diagnostico_general: str
    aula_recomendada: str
    ranking: List[str]
    recomendaciones: List[Recomendacion]
    justificacion: str


# ---------------------------------------------------------------------------
# REGISTRO COMPARTIDO + TRAZABILIDAD (responsable: Bloque 3)
# ---------------------------------------------------------------------------
REGISTRO = {
    "contexto_usuario": {},   # parámetros recogidos del usuario
    "imagenes": {},           # id_imagen -> salida de generar_imagen_flux
    "analisis": {},           # id_imagen -> salida de analizar_imagen
    "indices": None,          # salida de calcular_indice_bienestar
    "diagnostico": None,      # salida de resolver_problema
    "traza": [],              # lista de eventos
}


def registrar_traza(tool_name: str, entrada: dict, salida: dict) -> None:
    """Guarda un evento de trazabilidad (tool, entrada, salida, hora)."""
    REGISTRO["traza"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tool": tool_name,
        "entrada": entrada,
        "salida": salida,
    })


def _ok(tool_name: str, entrada: dict, salida: dict) -> str:
    registrar_traza(tool_name, entrada, salida)
    return json.dumps(salida, ensure_ascii=False)


# ---------------------------------------------------------------------------
# TOOL 1 - generar_imagen_flux  (responsable: Bloque 1)
# ---------------------------------------------------------------------------
@tool
def generar_imagen_flux(variacion: int, nivel_educativo: str, clima: str,
                        num_estudiantes: int, presupuesto: str,
                        necesidades_especiales: str = "ninguna") -> str:
    """Genera UNA imagen de un aula con FLUX.1. El prompt lo construye un LLM
    de Groq (LLM_PROMPTS) a partir de los parámetros del usuario y del enfoque
    de la variación (1 a 5). Llamar una vez por cada variación.

    Implementación real (Bloque 1):
    - Prompt: SDK `groq` (notebook 10-03) con LLM_PROMPTS.
    - Imagen: FLUX.1 local, adaptando el código del notebook de clase 11-05.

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
    # --- MOCK: reemplazar por Groq (prompt) + FLUX.1 local (imagen) ---
    id_imagen = f"aula_{variacion:02d}"
    salida = {
        "id_imagen": id_imagen,
        "variacion": variacion,
        "enfoque": ENFOQUES.get(variacion, "libre"),
        "prompt": "MOCK prompt",
        "ruta": f"{CARPETA_IMAGENES}/{id_imagen}.png",
        "modelo": MODELO_FLUX,
        "semilla": 42,
    }
    # --- fin MOCK ---
    REGISTRO["imagenes"][id_imagen] = salida
    return _ok("generar_imagen_flux", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 2 - analizar_imagen  (responsable: Bloque 2)
# ---------------------------------------------------------------------------
@tool
def analizar_imagen(id_imagen: str) -> str:
    """Analiza una imagen ya generada con Gemini (LLM_VISION).
    Puntúa cada criterio de CRITERIOS de 1 (muy malo) a 5 (excelente).

    Implementación real (Bloque 2):
    - ChatGoogleGenerativeAI(model=LLM_VISION), enviando la imagen en base64
      dentro de un HumanMessage (contenido tipo "image_url").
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
        return json.dumps({"error": f"No existe la imagen {id_imagen}"})
    # --- MOCK: reemplazar por Gemini + PydanticOutputParser ---
    analisis = AnalisisImagen(
        puntajes=Puntajes(**{c: 3 for c in CRITERIOS}),
        observaciones={c: "MOCK" for c in CRITERIOS},
        fortalezas=["MOCK"],
        problemas=["MOCK"],
        coincide_con_prompt=True,
    )
    # --- fin MOCK ---
    salida = {"id_imagen": id_imagen, **analisis.model_dump()}
    REGISTRO["analisis"][id_imagen] = salida
    return _ok("analizar_imagen", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 3 - calcular_indice_bienestar  (responsable: Bloque 3, tool extra 1)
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
    resultados = []
    for i in ids_imagenes:
        a = REGISTRO["analisis"].get(i)
        if a is None:
            return json.dumps({"error": f"Falta analizar {i}"})
        prom = sum(a["puntajes"][c] * w for c, w in CRITERIOS.items())  # 1..5
        indice = round((prom - 1) / 4 * 100, 1)
        nivel = "alto" if indice >= 75 else "medio" if indice >= 50 else "bajo"
        resultados.append({"id_imagen": i, "indice": indice, "nivel": nivel})
    mejor = max(resultados, key=lambda r: r["indice"])["id_imagen"]
    salida = {"pesos": CRITERIOS, "resultados": resultados, "mejor_aula": mejor}
    REGISTRO["indices"] = salida
    return _ok("calcular_indice_bienestar", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 4 - resolver_problema  (responsable: Bloque 2)
# ---------------------------------------------------------------------------
@tool
def resolver_problema(ids_imagenes: List[str]) -> str:
    """Emite el diagnóstico final con Groq (LLM_DIAGNOSTICO) usando los
    análisis, los índices y el contexto del usuario guardados en REGISTRO.

    Implementación real (Bloque 2):
    - SDK `groq` (notebook 10-03) con LLM_DIAGNOSTICO y un rol propio
      ("asesor en diseño de ambientes de aprendizaje").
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
        return json.dumps({"error": "Primero ejecutar calcular_indice_bienestar"})
    # --- MOCK: reemplazar por Groq + PydanticOutputParser ---
    diagnostico = Diagnostico(
        diagnostico_general="MOCK",
        aula_recomendada=REGISTRO["indices"]["mejor_aula"],
        ranking=list(ids_imagenes),
        recomendaciones=[Recomendacion(aspecto="iluminacion", accion="MOCK",
                                       prioridad="alta", costo="bajo")],
        justificacion="MOCK",
    )
    # --- fin MOCK ---
    salida = diagnostico.model_dump()
    REGISTRO["diagnostico"] = salida
    return _ok("resolver_problema", entrada, salida)


# ---------------------------------------------------------------------------
# TOOL 5 - generar_reporte  (responsable: Bloque 3, tool extra 2)
# ---------------------------------------------------------------------------
@tool
def generar_reporte(titulo_caso: str) -> str:
    """Genera el reporte del caso (Markdown) con imágenes, prompts, análisis,
    índices y diagnóstico, y guarda la traza completa en RUTA_TRAZA.

    Salida JSON:
    {
      "ruta_reporte": "reportes/reporte_caso.md",
      "ruta_traza": "logs/traza.json",
      "num_imagenes": 5
    }
    """
    entrada = {"titulo_caso": titulo_caso}
    # --- MOCK: reemplazar por escritura real de archivos ---
    salida = {
        "ruta_reporte": f"{CARPETA_REPORTES}/reporte_caso.md",
        "ruta_traza": RUTA_TRAZA,
        "num_imagenes": len(REGISTRO["imagenes"]),
    }
    # --- fin MOCK ---
    return _ok("generar_reporte", entrada, salida)


TOOLS = [generar_imagen_flux, analizar_imagen, calcular_indice_bienestar,
         resolver_problema, generar_reporte]
