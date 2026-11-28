"""Auditoría de mínimo privilegio, resumen verificado e informe Markdown."""

import datetime as dt
import json
import re
from typing import Any

import pandas as pd
from llama_index.llms.ollama import Ollama

from backend.config import OPENALEX_API_KEY
from backend.tools import sin_tildes

PERMISOS_ESPERADOS = {
    "buscar_openalex": ("lectura", "API pública"),
    "verificar_doi": ("lectura", "API pública"),
    "buscar_en_biblioteca": ("lectura", "archivo .bib"),
    "obtener_biblioteca_mendeley_api": ("lectura", "API Mendeley"),
    "ver_matriz": ("lectura", "memoria"),
    "terminos_huerfanos": ("lectura", "memoria"),
    "comparar": ("lectura", "memoria"),
    "registrar_hallazgo": ("escritura", "lista local de hallazgos"),
}


def auditar_minimo_privilegio() -> list[dict[str, str]]:
    inventario = []
    for nombre, (accion, alcance) in PERMISOS_ESPERADOS.items():
        inventario.append({
            "herramienta": nombre,
            "accion": accion,
            "alcance": alcance,
        })
        if accion != "lectura" and alcance != "lista local de hallazgos":
            raise PermissionError(
                f"Violación de mínimo privilegio en herramienta: {nombre}"
            )
    return inventario


def _ids_con_problema(
    tabla: pd.DataFrame,
    problemas: pd.DataFrame,
    hallazgos: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    ids = [
        (row["id"], re.sub(r"\d{4}$", "", row["id"]))
        for _, row in tabla.iterrows()
        if row["estado"] != "correcta"
    ]
    ids += [
        (
            row["cita"],
            row["cita"].strip("(").split()[0].rstrip(",").lower(),
        )
        for _, row in problemas.iterrows()
    ]
    ids += [(item["id"], item["id"].lower()) for item in hallazgos]
    return ids


def generar_resumen_verificado(
    tabla: pd.DataFrame,
    problemas: pd.DataFrame,
    hallazgos: list[dict[str, Any]],
    llm: Ollama,
) -> str:
    referencias_con_problema = tabla.loc[
        tabla["estado"] != "correcta",
        ["id", "estado", "hallazgos"],
    ]
    prompt = (
        "Eres un asesor de tesis amable y objetivo. Con SOLO esta información, escribe "
        "en español un párrafo claro para explicar qué corregir y por qué. Menciona cada "
        "referencia con problema y cada hallazgo sin agregar información externa.\n\n"
        f"Referencias con problemas:\n{referencias_con_problema.to_string(index=False) if len(referencias_con_problema) else 'ninguna'}\n\n"
        f"Citas en el texto:\n{problemas.to_string(index=False) if len(problemas) else 'sin problemas'}\n\n"
        f"Matriz:\n{pd.DataFrame(hallazgos).to_string(index=False) if hallazgos else 'sin hallazgos'}"
    )
    texto = llm.complete(prompt).text.strip()
    texto_norm = sin_tildes(texto.lower())
    omitidos = [
        mostrar
        for mostrar, palabra in _ids_con_problema(tabla, problemas, hallazgos)
        if palabra and sin_tildes(palabra) not in texto_norm
    ]
    if omitidos:
        texto += (
            "\n\nVerificación automática: el resumen omitió mencionar "
            f"{', '.join(omitidos)}. Revisa el detalle en las tablas."
        )
    return texto


def _id_base(identificador: str) -> str:
    return "VD" if identificador.startswith("VD") else identificador


def construir_informe_markdown(
    tabla: pd.DataFrame,
    problemas: pd.DataFrame,
    hallazgos: list[dict[str, Any]],
    base_codigo: list[dict[str, Any]],
    info_agente: dict[str, Any],
    traza: list[dict[str, Any]],
    resumen: str,
    limitaciones: list[str] | None = None,
) -> str:
    conteo = tabla["estado"].value_counts() if len(tabla) else {}
    ids_agente = {
        _id_base(part)
        for item in hallazgos
        if item.get("origen") != "linea_base"
        for part in item["id"].split("/")
    }
    ids_codigo = {
        _id_base(part)
        for item in base_codigo
        for part in item["id"].split("/")
    }
    lineas = [
        "# Informe de Revisión de Tesis",
        f"*Generado el {dt.date.today().isoformat()} por el Revisor Automático con Agentes.*",
        "",
        "## Resumen Ejecutivo",
        f"- **Referencias analizadas:** {len(tabla)} (✓ {conteo.get('correcta', 0)} "
        f"correctas · ⚠ {conteo.get('error_datos', 0)} con datos erróneos · "
        f"⚠ {conteo.get('error_apa', 0)} con formato APA · "
        f"✗ {conteo.get('inexistente', 0)} no encontradas · "
        f"? {conteo.get('no_verificable', 0)} no verificables)",
        f"- **Citas en el texto con problemas:** {len(problemas)}",
        f"- **Incoherencias en la matriz:** {len(hallazgos)}",
        "",
        resumen,
        "",
        "## 1. Auditoría de Referencias",
        "| Referencia | Estado | Biblioteca | Detalle |",
        "|---|---|---|---|",
    ]
    etiquetas = {
        "correcta": "✓ correcta",
        "error_apa": "⚠ formato APA",
        "error_datos": "⚠ datos erróneos",
        "inexistente": "✗ no encontrada",
        "no_verificable": "? no verificable",
    }
    for _, row in tabla.iterrows():
        lineas.append(
            f"| {row['id']} | {etiquetas.get(row['estado'], row['estado'])} "
            f"| {row['biblioteca']} | {row['hallazgos']} |"
        )
    lineas += ["", "## 2. Citas en el Texto"]
    if len(problemas):
        lineas += [
            f"- **{row['cita']}**: {row['estado']} (biblioteca: {row['biblioteca']})"
            for _, row in problemas.iterrows()
        ]
    else:
        lineas.append("- Sin problemas detectados.")
    hallazgos_agente = [
        item for item in hallazgos if item.get("origen") != "linea_base"
    ]
    lineas += ["", "## 3. Matriz de Consistencia"]
    if hallazgos_agente:
        lineas += [
            f"- **{item['id']}**: {item['problema']}  \n  *Evidencia:* {item['evidencia']}"
            for item in hallazgos_agente
        ]
    else:
        lineas.append("- FunctionAgent no registró hallazgos.")
    lineas += ["", "### Señales de la línea base determinista"]
    if base_codigo:
        lineas += [
            f"- **{item['id']}**: {item['problema']} "
            "(señal heurística; validar metodológicamente)"
            for item in base_codigo
        ]
    else:
        lineas.append("- Sin señales deterministas.")
    cruce = (
        "coinciden."
        if ids_agente == ids_codigo
        else f"código detectó {sorted(ids_codigo - ids_agente) or '—'}; "
        f"agente registró {sorted(ids_agente - ids_codigo) or '—'}."
    )
    lineas += [
        "",
        "## 4. Controles de Calidad y Auditoría",
        f"- **Cobertura del agente:** {info_agente.get('cobertura', 'N/A')}",
        f"- **Verificación cruzada (Agente vs. Código):** {cruce}",
        f"- **Tiempo del agente:** {info_agente.get('segundos', 0)} s · "
        f"**Llamadas a herramientas:** {len(traza)}",
    ]
    if limitaciones:
        lineas += ["", "### Limitaciones de formato"]
        lineas.extend(f"- {limitacion}" for limitacion in limitaciones)
    informe = "\n".join(lineas)
    contenido_auditoria = informe + json.dumps(traza, default=str)
    if OPENALEX_API_KEY and OPENALEX_API_KEY in contenido_auditoria:
        raise RuntimeError(
            "Alerta de seguridad: se detectó una API key en el informe o la traza."
        )
    return informe
