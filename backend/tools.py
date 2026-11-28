"""Conectores bibliográficos y herramientas de matriz con estado aislado por revisión."""

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import httpx
import requests
from llama_index.core.tools import FunctionTool

from backend.config import CONTACT_EMAIL, OPENALEX_API_KEY, UMBRALES_MATRIZ


def sin_tildes(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


def similitud_titulos(a: str, b: str) -> float:
    normalizar = lambda texto: re.sub(r"[^a-z0-9 ]", "", (texto or "").lower())
    return round(difflib.SequenceMatcher(None, normalizar(a), normalizar(b)).ratio(), 2)


def buscar_openalex(titulo: str) -> dict[str, Any]:
    params: dict[str, str | int] = {"search": titulo, "per_page": 3}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    try:
        response = requests.get(
            "https://api.openalex.org/works", params=params, timeout=20
        )
        response.raise_for_status()
        obras = response.json().get("results", [])
    except (requests.RequestException, ValueError) as exc:
        return {"error": f"OpenAlex no respondió: {exc}"}

    candidatos = []
    for obra in obras:
        location = obra.get("primary_location") or {}
        source = location.get("source") or {}
        candidatos.append({
            "titulo": obra.get("title"),
            "anio": obra.get("publication_year"),
            "autores": [
                author.get("author", {}).get("display_name")
                for author in obra.get("authorships", [])[:3]
            ],
            "fuente": source.get("display_name"),
            "doi": (obra.get("doi") or "").replace("https://doi.org/", "") or None,
            "similitud": similitud_titulos(titulo, obra.get("title", "")),
        })
    return {"consulta": titulo, "candidatos": candidatos}


def verificar_doi(doi: str) -> dict[str, Any]:
    doi_limpio = doi.strip().removeprefix("https://doi.org/").removeprefix(
        "http://doi.org/"
    ).rstrip(".,;)")
    try:
        response = requests.get(
            f"https://api.crossref.org/works/{doi_limpio}",
            params={"mailto": CONTACT_EMAIL},
            timeout=20,
        )
    except requests.RequestException as exc:
        return {"error": f"Crossref no respondió: {exc}"}

    if response.status_code == 404:
        return {"doi": doi_limpio, "existe": False}
    if not response.ok:
        return {"error": f"Crossref devolvió {response.status_code}"}
    try:
        message = response.json()["message"]
    except (ValueError, KeyError) as exc:
        return {"error": f"Respuesta inválida de Crossref: {exc}"}

    fecha = (message.get("issued") or {}).get("date-parts", [[None]])[0]
    return {
        "doi": doi_limpio,
        "existe": True,
        "titulo": (message.get("title") or [None])[0],
        "anio": fecha[0] if fecha else None,
        "revista": (message.get("container-title") or [None])[0],
        "autores": [
            f"{author.get('family', '')}, {author.get('given', '')}"
            for author in message.get("author", [])[:3]
        ],
    }


def _extraer_campos_bibtex(cuerpo: str) -> dict[str, str]:
    patron = re.compile(
        r"""(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|"[^"]*"|[^,\n]+)\s*,?""",
        re.MULTILINE,
    )
    campos = {}
    for key, raw_value in patron.findall(cuerpo):
        value = raw_value.strip()
        if value.startswith("{") and value.endswith("}"):
            value = value[1:-1]
        elif value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        campos[key.lower()] = re.sub(r"\s+", " ", value)
    return campos


def parsear_bibtex(texto_bib: str) -> list[dict[str, str]]:
    """Parsea entradas BibTeX habituales de Mendeley sin perder sus campos útiles."""
    entradas = []
    inicio = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")
    for match in inicio.finditer(texto_bib or ""):
        cursor = match.end()
        depth = 1
        quoted = False
        escaped = False
        while cursor < len(texto_bib) and depth:
            char = texto_bib[cursor]
            if char == '"' and not escaped:
                quoted = not quoted
            elif not quoted:
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
            cursor += 1
        if depth:
            continue
        body = texto_bib[match.end():cursor - 1]
        entradas.append({
            "clave": match.group(2),
            "tipo": match.group(1).lower(),
            **_extraer_campos_bibtex(body),
        })
    return entradas


async def obtener_biblioteca_mendeley_api(
    access_token: str,
) -> list[dict[str, Any]]:
    """Obtiene documentos Mendeley en modo lectura y los normaliza para el workflow."""
    if not access_token:
        raise ValueError("Se requiere un token de acceso de Mendeley.")

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            "https://api.mendeley.com/documents",
            params={"view": "bib", "limit": 500},
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.mendeley-document.1+json",
            },
        )
        response.raise_for_status()
        try:
            documentos = response.json()
        except ValueError as exc:
            raise ValueError("Mendeley devolvió una respuesta JSON inválida.") from exc

    if not isinstance(documentos, list):
        raise ValueError("Mendeley devolvió una biblioteca con formato inválido.")

    normalizados: list[dict[str, Any]] = []
    for documento in documentos:
        if not isinstance(documento, dict):
            continue
        autores = []
        for autor in documento.get("authors") or []:
            if not isinstance(autor, dict):
                continue
            apellido = str(autor.get("last_name") or "").strip()
            nombre = str(autor.get("first_name") or "").strip()
            nombre_autor = ", ".join(parte for parte in (apellido, nombre) if parte)
            if nombre_autor:
                autores.append(nombre_autor)
        identificadores = documento.get("identifiers")
        if not isinstance(identificadores, dict):
            identificadores = {}
        anio = documento.get("year")
        normalizados.append({
            "clave": str(documento.get("id") or ""),
            "title": str(documento.get("title") or ""),
            "year": str(anio) if anio is not None else None,
            "author": " and ".join(autores),
            "doi": identificadores.get("doi"),
        })
    return normalizados


def buscar_en_biblioteca_local(titulo: str, biblioteca: list[dict]) -> dict[str, Any]:
    if not biblioteca:
        return {"consulta": titulo, "similitud": 0.0, "documento": {}}
    mejor = max(
        biblioteca,
        key=lambda entrada: similitud_titulos(titulo, entrada.get("title", "")),
    )
    return {
        "consulta": titulo,
        "similitud": similitud_titulos(titulo, mejor.get("title", "")),
        "documento": {
            key: mejor.get(key)
            for key in ("clave", "title", "year", "author", "doi")
        },
    }


STOPWORDS = set(sin_tildes("""
el la los las un una unos unas de del al a en y o u que se su sus con por para como mas es son
uso agente tutor basado basada llm estudiantes estudiante primer ciclo universidad lima calculo curso
determinar identificar efecto nivel significativamente mejora mejorar mejoran reduce reducir medida
existe cual cuales 2026 i
""").split())


def extraer_terminos_clave(texto: str) -> set[str]:
    palabras = re.findall(r"[a-zñ]+", sin_tildes(texto.lower()))
    raiz = lambda palabra: (
        re.sub(r"(es|s)$", "", palabra) if len(palabra) > 4 else palabra
    )[:5]
    return {
        raiz(palabra)
        for palabra in palabras
        if palabra not in STOPWORDS and len(palabra) > 2
    }


_PREFIJO_ENCABEZADO = (
    r"(?im)^[ \t\f>*_-]*(?:#{1,6}[ \t]*)?[*_]*[ \t]*"
    r"(?:\d+(?:\.\d+)*\.?[ \t]+)?[*_]*[ \t]*"
)
_ES_ENCABEZADO_MD = re.compile(r"^[ \t]*#{1,6}[ \t]")


def _limpiar_valor(texto: str) -> str:
    texto = re.sub(r"[*_]{1,3}", "", texto)
    return re.sub(r"\s+", " ", texto).strip(" \t\r\n-•·:")


def _buscar_encabezado(texto: str, patron: str) -> re.Match[str] | None:
    """Primer encabezado o etiqueta que coincide, ignorando entradas del índice."""
    for match in re.finditer(_PREFIJO_ENCABEZADO + patron, texto):
        fin = texto.find("\n", match.start())
        linea = texto[match.start():fin if fin != -1 else len(texto)]
        if "](#" in linea or re.search(r"\s\d+\s*$", linea.split(":")[0]):
            continue  # índice: "Objetivo General 23" o enlaces internos
        return match
    return None


def _valor_tras_encabezado(texto: str, match: re.Match[str]) -> str:
    """Texto en la misma línea tras ':' o, si no hay, el párrafo siguiente."""
    fin_linea = texto.find("\n", match.end())
    fin_linea = len(texto) if fin_linea == -1 else fin_linea
    resto_linea = _limpiar_valor(texto[match.end():fin_linea])
    if len(resto_linea) > 15:
        return resto_linea
    for parrafo in re.split(r"\n[ \t]*\n", texto[fin_linea:]):
        if not parrafo.strip():
            continue
        if _ES_ENCABEZADO_MD.match(parrafo):
            return ""
        return _limpiar_valor(parrafo)
    return ""


def _bloque_hasta_siguiente_encabezado(texto: str, inicio: int) -> str:
    siguiente = re.search(r"(?m)^[ \t]*#{1,6}[ \t]", texto[inicio:])
    fin = inicio + siguiente.start() if siguiente else min(len(texto), inicio + 6000)
    return texto[inicio:fin]


def _extraer_items(texto: str, titulo: str, sigla: str) -> dict[str, str]:
    """Extrae OE1.., HE1.. con etiqueta explícita o como lista bajo su título."""
    items: dict[str, str] = {}
    encabezado = _buscar_encabezado(texto, titulo + r"\b[^\n]*$")
    if not encabezado:
        return items
    fin_linea = texto.find("\n", encabezado.start())
    bloque = _bloque_hasta_siguiente_encabezado(
        texto, len(texto) if fin_linea == -1 else fin_linea
    )
    etiquetados = re.finditer(
        rf"(?im)^[ \t>*•·-]*[*_]*[ \t]*{sigla}[ \t]*(\d+)[ \t]*[*_]*[ \t]*[.:)\-–][ \t]*[*_]*"
        r"(.+?)(?=\n[ \t]*\n|\n[ \t>*•·-]*[*_]*[ \t]*[A-Z]{2}[ \t]*\d|\Z)",
        bloque,
        flags=re.S,
    )
    for match in etiquetados:
        items.setdefault(f"{sigla}{match.group(1)}", _limpiar_valor(match.group(2)))
    if items:
        return items
    lista = re.findall(
        r"(?m)^[ \t]*(?:\d+[.)]|[-*•·])[ \t]+(.+)$",
        bloque,
    )
    for indice, valor in enumerate(lista, 1):
        items[f"{sigla}{indice}"] = _limpiar_valor(valor)
    return items


def _reconstruir_matriz_desde_secciones(texto: str) -> dict[str, str]:
    """Respaldo cuando no hay sección 'Matriz de consistencia': usa las secciones del documento."""
    matriz: dict[str, str] = {}

    encabezado_pg = _buscar_encabezado(
        texto,
        r"(?:formulaci[oó]n[ \t]+del[ \t]+problema|problema[ \t]+general|"
        r"pregunta[ \t]+(?:general[ \t]+)?de[ \t]+investigaci[oó]n)\b[^\n]*$",
    )
    if encabezado_pg:
        bloque = texto[encabezado_pg.end():encabezado_pg.end() + 6000]
        corte = re.search(r"(?im)^[^\n]*objetivos?\b", bloque)
        pregunta = re.search(r"¿[^?¿]{20,}\?", bloque[:corte.start()] if corte else bloque)
        if pregunta:
            matriz["PG"] = _limpiar_valor(pregunta.group(0))

    for clave, patron in (
        ("OG", r"objetivo[ \t]+general\b[*_ \t]*:?"),
        ("HG", r"hip[oó]tesis[ \t]+general\b[*_ \t]*:?"),
        ("VI", r"variable[ \t]+independiente\b[*_ \t]*:?"),
        ("VD", r"variable[ \t]+dependiente\b[*_ \t]*:?"),
    ):
        encabezado = _buscar_encabezado(texto, patron)
        if encabezado:
            valor = _valor_tras_encabezado(texto, encabezado)
            if valor:
                matriz[clave] = valor.rstrip(".") if clave in {"VI", "VD"} else valor

    matriz.update(_extraer_items(texto, r"objetivos[ \t]+espec[ií]ficos", "OE"))
    matriz.update(_extraer_items(texto, r"hip[oó]tesis[ \t]+espec[ií]ficas", "HE"))
    return matriz if any(clave.startswith(("OG", "OE")) for clave in matriz) else {}


def leer_matriz_desde_texto(texto: str) -> dict[str, str]:
    encabezado = re.search(
        r"(?im)^[ \t\f]*(?:#{1,6}[ \t]*)?"
        r"(?:\d+(?:\.\d+)*\.?[ \t]+)?"
        r"matriz[ \t]+de[ \t]+consistencia[ \t]*$",
        texto,
    )
    if not encabezado:
        return _reconstruir_matriz_desde_secciones(texto)

    restante = texto[encabezado.end():].replace("\f", "\n")
    siguiente_seccion = re.search(
        r"(?im)^[ \t]*(?:(?:#{1,6}[ \t]*)|(?:\d+(?:\.\d+)*\.?[ \t]+))?"
        r"(?:metodolog[ií]a|marco[ \t]+te[oó]rico|resultados|conclusiones|"
        r"referencias|bibliograf[ií]a|cronograma|presupuesto)\b.*$",
        restante,
    )
    seccion = (
        restante[:siguiente_seccion.start()]
        if siguiente_seccion
        else restante
    )
    seccion = re.sub(r"(?m)^[ \t]*\d+[ \t]*$", " ", seccion)
    seccion = re.sub(r"\s+", " ", seccion).strip()
    matriz: dict[str, str] = {}
    campos = list(re.finditer(
        r"\*{0,2}\s*(Problema general|Objetivo general|Hip[oó]tesis general|"
        r"(?:OE|HE)\s*\d+|Variable independiente|Variable dependiente)"
        r"\s*\*{0,2}\s*:\s*\*{0,2}\s*",
        seccion,
        flags=re.I,
    ))
    for index, campo in enumerate(campos):
        etiqueta = re.sub(r"\s+", " ", campo.group(1)).casefold()
        siguiente = campos[index + 1].start() if index + 1 < len(campos) else len(seccion)
        valor = seccion[campo.end():siguiente].strip(" \t\r\n-•·:")
        if etiqueta == "problema general":
            matriz["PG"] = valor
        elif etiqueta == "objetivo general":
            matriz["OG"] = re.sub(r"\s+Objetivos específicos:?$", "", valor, flags=re.I)
        elif etiqueta.startswith("hip"):
            matriz["HG"] = re.sub(r"\s+Hipótesis específicas:?$", "", valor, flags=re.I)
        elif etiqueta.startswith(("oe", "he")):
            match_id = re.match(r"(OE|HE)\s*(\d+)", etiqueta, flags=re.I)
            if match_id:
                if match_id.group(1).upper() == "HE":
                    valor = re.sub(r"\s+Variables:?$", "", valor, flags=re.I)
                matriz[f"{match_id.group(1).upper()}{match_id.group(2)}"] = valor
        elif etiqueta == "variable independiente":
            matriz["VI"] = valor.rstrip(".")
        elif etiqueta == "variable dependiente":
            dimensions = re.search(r"\(dimensiones:\s*(.+?)\)", valor, flags=re.I)
            matriz["VD"] = re.sub(
                r"\s*\(dimensiones:.+?\)",
                "",
                valor,
                flags=re.I,
            ).rstrip(".")
            for dimension_index, dimension in enumerate(
                dimensions.group(1).split(",") if dimensions else [], 1
            ):
                matriz[f"VD.D{dimension_index}"] = dimension.strip()
    return matriz


@dataclass
class ContextoMatriz:
    """Estado aislado de una revisión HTTP."""

    matriz: dict[str, str]
    revisados: set[str] = field(default_factory=set)
    hallazgos: list[dict[str, str]] = field(default_factory=list)


def construir_herramientas_matriz(
    ctx: ContextoMatriz,
) -> tuple[list[FunctionTool], dict[str, Any]]:
    def ver_matriz() -> dict[str, str]:
        """Devuelve los elementos extraídos de la matriz actual."""
        return ctx.matriz

    def terminos_huerfanos(id_elemento: str) -> dict[str, Any]:
        """Busca términos sin correspondencia entre objetivos, variables y dimensiones."""
        if id_elemento not in ctx.matriz:
            return {"error": f"Id desconocido. Válidos: {list(ctx.matriz)}"}
        variables = " ".join(
            value for key, value in ctx.matriz.items()
            if key.startswith(("VI", "VD"))
        )
        especificos = " ".join(
            value for key, value in ctx.matriz.items()
            if key.startswith(("OE", "HE"))
        )
        ctx.revisados.add(id_elemento)
        if id_elemento.startswith("VD."):
            destino, comparado_con = especificos, "objetivos e hipótesis específicas"
        elif variables.strip():
            destino, comparado_con = variables, "variables y dimensiones"
        else:
            # Sin variables declaradas (p. ej. tesis tecnológicas): usar problema y objetivo general.
            destino = " ".join(ctx.matriz.get(clave, "") for clave in ("PG", "OG", "HG"))
            comparado_con = "problema, objetivo e hipótesis generales"
        terminos = extraer_terminos_clave(ctx.matriz[id_elemento])
        compartidos = terminos & extraer_terminos_clave(destino)
        huerfanos = terminos - compartidos
        cobertura = round(100 * len(compartidos) / max(1, len(terminos)))
        anclado = not huerfanos or (
            len(compartidos) >= UMBRALES_MATRIZ["min_compartidos"]
            and cobertura >= UMBRALES_MATRIZ["min_cobertura_pct"]
        )
        return {
            "id": id_elemento,
            "texto": ctx.matriz[id_elemento],
            "comparado_con": comparado_con,
            "terminos_compartidos": sorted(compartidos),
            "terminos_huerfanos": sorted(huerfanos),
            "cobertura_%": cobertura,
            "anclado": anclado,
        }

    def comparar(id_a: str, id_b: str) -> dict[str, Any]:
        """Compara términos y calcula el solapamiento entre dos elementos."""
        if id_a not in ctx.matriz or id_b not in ctx.matriz:
            return {"error": f"Id desconocido. Válidos: {list(ctx.matriz)}"}
        terminos_a = extraer_terminos_clave(ctx.matriz[id_a])
        terminos_b = extraer_terminos_clave(ctx.matriz[id_b])
        return {
            "compartidos": sorted(terminos_a & terminos_b),
            f"solo_{id_a}": sorted(terminos_a - terminos_b),
            f"solo_{id_b}": sorted(terminos_b - terminos_a),
            "solapamiento_%": round(
                100 * len(terminos_a & terminos_b)
                / max(1, len(terminos_a | terminos_b))
            ),
        }

    def registrar_hallazgo(id_elemento: str, problema: str, evidencia: str) -> str:
        """Registra como máximo un hallazgo por elemento con evidencia proporcionada."""
        if id_elemento not in ctx.matriz:
            return f"Error: id desconocido. Válidos: {list(ctx.matriz)}"
        if not problema.strip() or not evidencia.strip():
            return "Error: el problema y la evidencia son obligatorios."
        if any(hallazgo["id"] == id_elemento for hallazgo in ctx.hallazgos):
            return f"Ya hay un hallazgo para {id_elemento}; no lo repitas."
        ctx.hallazgos.append({
            "id": id_elemento,
            "problema": problema,
            "evidencia": evidencia,
        })
        return f"Hallazgo registrado para {id_elemento}."

    funciones = [ver_matriz, terminos_huerfanos, comparar, registrar_hallazgo]
    return (
        [FunctionTool.from_defaults(function) for function in funciones],
        {function.__name__: function for function in funciones},
    )
