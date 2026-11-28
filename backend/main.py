"""API FastAPI para revisar documentos y servir la interfaz web."""

import logging
import secrets
import time
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from ollama import ResponseError as OllamaResponseError
from starlette.concurrency import run_in_threadpool

from backend.citations_wf import ejecutar_workflow_citas
from backend.config import (
    MAX_UPLOAD_BYTES,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    MENDELEY_CLIENT_ID,
    MENDELEY_CLIENT_SECRET,
    MENDELEY_REDIRECT_URI,
    ROOT_DIR,
    crear_clientes_llm,
)
from backend.ingesta import estandarizar_a_markdown
from backend.matrix_agent import revisar_matriz_con_agente
from backend.security import (
    auditar_minimo_privilegio,
    construir_informe_markdown,
    generar_resumen_verificado,
)
from backend.tools import obtener_biblioteca_mendeley_api, parsear_bibtex

app = FastAPI(
    title="Revisor de Tesis con Agentes (Ollama + LlamaIndex)",
    version="1.0.0",
)
logger = logging.getLogger(__name__)

SESIONES_MENDELEY: dict[str, str] = {}
ESTADOS_OAUTH_PENDIENTES: dict[str, tuple[str, float]] = {}
TIEMPO_ESTADO_OAUTH_S = 600
MAX_ESTADOS_OAUTH_PENDIENTES = 1000
URL_MENDELEY_AUTHORIZE = "https://api.mendeley.com/oauth/authorize"
URL_MENDELEY_TOKEN = "https://api.mendeley.com/oauth/token"


@app.exception_handler(OllamaResponseError)
async def manejar_error_ollama(
    request: Request,
    exc: OllamaResponseError,
) -> JSONResponse:
    if exc.status_code == 404:
        status_code = 503
        detail = (
            f"No se encontró el modelo local '{OLLAMA_MODEL}'. "
            f"Instálalo con `ollama pull {OLLAMA_MODEL}`."
        )
    else:
        status_code = 502
        detail = (
            f"Ollama devolvió un error HTTP {exc.status_code}. "
            "Verifica el estado del modelo local."
        )
    logger.warning(
        "Ollama devolvió HTTP %s durante %s.",
        exc.status_code,
        request.url.path,
    )
    return JSONResponse(status_code=status_code, content={"detail": detail})


@app.exception_handler(httpx.RequestError)
async def manejar_error_conexion_ollama(
    request: Request,
    exc: httpx.RequestError,
) -> JSONResponse:
    logger.warning("No se pudo conectar con Ollama durante %s.", request.url.path)
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                f"No se pudo conectar con Ollama en {OLLAMA_BASE_URL}. "
                "Verifica que Ollama esté activo."
            )
        },
    )


def _normalizar_session_id(session_id: str) -> str | None:
    try:
        return str(UUID(session_id))
    except (ValueError, TypeError, AttributeError):
        return None


def _limpiar_estados_oauth_expirados() -> None:
    ahora = time.time()
    expirados = [
        state
        for state, (_, vence) in ESTADOS_OAUTH_PENDIENTES.items()
        if vence <= ahora
    ]
    for state in expirados:
        ESTADOS_OAUTH_PENDIENTES.pop(state, None)


def _obtener_clientes_llm():
    try:
        return crear_clientes_llm()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/auth/mendeley/status")
def mendeley_status(session_id: str):
    session_key = _normalizar_session_id(session_id)
    if session_key is None:
        raise HTTPException(status_code=400, detail="session_id no es válido.")
    return {
        "oauth_configurado": bool(MENDELEY_CLIENT_ID and MENDELEY_CLIENT_SECRET),
        "vinculado": session_key in SESIONES_MENDELEY,
    }


@app.get("/api/auth/mendeley/login")
def mendeley_login(session_id: str):
    if not MENDELEY_CLIENT_ID or not MENDELEY_CLIENT_SECRET:
        return RedirectResponse(url="/?mendeley_error=not_configured")

    session_key = _normalizar_session_id(session_id)
    if session_key is None:
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    _limpiar_estados_oauth_expirados()
    if len(ESTADOS_OAUTH_PENDIENTES) >= MAX_ESTADOS_OAUTH_PENDIENTES:
        logger.warning("Se alcanzó el límite de autorizaciones Mendeley pendientes.")
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    state = secrets.token_urlsafe(32)
    ESTADOS_OAUTH_PENDIENTES[state] = (
        session_key,
        time.time() + TIEMPO_ESTADO_OAUTH_S,
    )
    query = urlencode({
        "client_id": MENDELEY_CLIENT_ID,
        "redirect_uri": MENDELEY_REDIRECT_URI,
        "response_type": "code",
        "scope": "all",
        "state": state,
    })
    return RedirectResponse(f"{URL_MENDELEY_AUTHORIZE}?{query}")


@app.get("/api/auth/mendeley/callback")
async def mendeley_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if not MENDELEY_CLIENT_ID or not MENDELEY_CLIENT_SECRET:
        return RedirectResponse(url="/?mendeley_error=not_configured")

    _limpiar_estados_oauth_expirados()
    pending = ESTADOS_OAUTH_PENDIENTES.pop(state, None) if state else None
    if error or not code or pending is None:
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    session_key, expires_at = pending
    if expires_at <= time.time():
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                URL_MENDELEY_TOKEN,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": MENDELEY_REDIRECT_URI,
                },
                auth=(MENDELEY_CLIENT_ID, MENDELEY_CLIENT_SECRET),
            )
    except httpx.RequestError:
        logger.warning("No se pudo contactar el servicio OAuth de Mendeley.")
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    if response.status_code != 200:
        logger.warning(
            "Mendeley rechazó el intercambio OAuth (HTTP %s).",
            response.status_code,
        )
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    try:
        token_data = response.json()
    except ValueError:
        logger.warning("Mendeley devolvió una respuesta OAuth inválida.")
        return RedirectResponse(url="/?mendeley_error=auth_failed")
    access_token = (
        token_data.get("access_token") if isinstance(token_data, dict) else None
    )
    if not isinstance(access_token, str) or not access_token:
        logger.warning("Mendeley no devolvió un token de acceso.")
        return RedirectResponse(url="/?mendeley_error=auth_failed")

    SESIONES_MENDELEY[session_key] = access_token
    return RedirectResponse(url="/?mendeley_connected=true")


@app.post("/api/revisar")
async def revisar_tesis_endpoint(
    tesis_file: UploadFile = File(...),
    bib_file: UploadFile | None = File(None),
    session_id: str = Form(...),
):
    session_key = _normalizar_session_id(session_id)
    if session_key is None:
        raise HTTPException(status_code=400, detail="session_id no es válido.")

    inicio = time.perf_counter()
    permisos = auditar_minimo_privilegio()
    extension_tesis = Path(tesis_file.filename or "").suffix.lower()
    verificar_cursiva = extension_tesis not in {".pdf", ".txt"}
    limitaciones_formato = (
        []
        if verificar_cursiva
        else [
            "No se pudo verificar el uso de cursiva APA porque este formato "
            "no conserva de forma fiable el estilo tipográfico."
        ]
    )
    tesis_bytes = await tesis_file.read(MAX_UPLOAD_BYTES + 1)
    if len(tesis_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="La tesis supera el límite de 10 MiB.",
        )
    try:
        texto_tesis = await run_in_threadpool(
            estandarizar_a_markdown,
            tesis_file.filename or "tesis.md",
            tesis_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not texto_tesis.strip():
        raise HTTPException(
            status_code=400,
            detail=(
                "No se pudo extraer texto del documento. "
                "Verifica que el PDF no sea una imagen escaneada."
            ),
        )

    bib_texto: str | None = None
    if bib_file and bib_file.filename:
        if not bib_file.filename.lower().endswith(".bib"):
            raise HTTPException(
                status_code=400,
                detail="El archivo de biblioteca debe tener extensión .bib.",
            )
        bib_bytes = await bib_file.read(MAX_UPLOAD_BYTES + 1)
        if len(bib_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="El archivo .bib supera el límite de 10 MiB.",
            )
        try:
            bib_texto = bib_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="El archivo .bib debe estar codificado en UTF-8.",
            ) from exc

    biblioteca: list[dict] = []
    fuente_biblioteca = "Sin biblioteca vinculada"
    tiene_biblioteca = False
    aviso_mendeley: str | None = None
    access_token = SESIONES_MENDELEY.get(session_key)
    if access_token:
        try:
            biblioteca = await obtener_biblioteca_mendeley_api(access_token)
            fuente_biblioteca = f"Mendeley Vinculado ({len(biblioteca)} documentos)"
            tiene_biblioteca = True
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            aviso_mendeley = f"Mendeley no disponible (HTTP {status_code})."
            if status_code in (401, 403):
                SESIONES_MENDELEY.pop(session_key, None)
            logger.warning(
                "La consulta de biblioteca Mendeley falló con HTTP %s.",
                status_code,
            )
        except httpx.RequestError:
            aviso_mendeley = "Mendeley no disponible por un error de conexión."
            logger.warning("No se pudo consultar la biblioteca Mendeley.")
        except ValueError:
            aviso_mendeley = "Mendeley devolvió una respuesta de biblioteca inválida."
            logger.warning("Mendeley devolvió una respuesta de biblioteca inválida.")

    if not tiene_biblioteca and bib_texto is not None:
        biblioteca = parsear_bibtex(bib_texto)
        fuente_biblioteca = f"Archivo BibTeX ({len(biblioteca)} documentos)"
        tiene_biblioteca = bool(biblioteca)

    if aviso_mendeley:
        if bib_texto is not None:
            fuente_biblioteca += f" · respaldo: {aviso_mendeley}"
        else:
            fuente_biblioteca = f"{aviso_mendeley} Auditoría sin biblioteca."

    llm, llm_json, llm_think = _obtener_clientes_llm()
    tabla_refs, problemas_citas, tiempo_citas = await run_in_threadpool(
        ejecutar_workflow_citas,
        texto_tesis,
        llm_json,
        biblioteca,
        tiene_biblioteca,
        verificar_cursiva=verificar_cursiva,
    )
    resultado_matriz = await revisar_matriz_con_agente(
        texto_tesis=texto_tesis,
        llm_think=llm_think,
    )
    hallazgos_agente = resultado_matriz["hallazgos"]
    base_codigo = resultado_matriz["base_codigo"]
    ids_agente = {
        identificador
        for hallazgo in hallazgos_agente
        for identificador in hallazgo["id"].split("/")
    }
    hallazgos = list(hallazgos_agente)
    for alerta in base_codigo:
        ids_alerta = set(alerta["id"].split("/"))
        if ids_alerta & ids_agente:
            continue
        hallazgos.append({
            **alerta,
            "evidencia": (
                "Señal de la línea base determinista; requiere validación "
                "metodológica."
            ),
            "origen": "linea_base",
        })
    traza = resultado_matriz["traza"]
    info = resultado_matriz["info"]
    resumen = await run_in_threadpool(
        generar_resumen_verificado,
        tabla_refs,
        problemas_citas,
        hallazgos,
        llm,
    )
    informe = construir_informe_markdown(
        tabla=tabla_refs,
        problemas=problemas_citas,
        hallazgos=hallazgos,
        base_codigo=base_codigo,
        info_agente=info,
        traza=traza,
        resumen=resumen,
        limitaciones=limitaciones_formato,
    )
    conteo = tabla_refs["estado"].value_counts().to_dict() if len(tabla_refs) else {}
    return {
        "tiempo_total_s": round(time.perf_counter() - inicio, 1),
        "fuente_biblioteca": fuente_biblioteca,
        "resumen_ia": resumen,
        "metricas": {
            "total_referencias": len(tabla_refs),
            "correctas": int(conteo.get("correcta", 0)),
            "errores_apa_o_datos": int(
                conteo.get("error_apa", 0) + conteo.get("error_datos", 0)
            ),
            "inexistentes": int(conteo.get("inexistente", 0)),
            "citas_con_problema": len(problemas_citas),
            "incoherencias_matriz": len(hallazgos),
            "cobertura_agente": info.get("cobertura", "0/0"),
        },
        "referencias": tabla_refs.to_dict(orient="records"),
        "citas_en_texto": problemas_citas.to_dict(orient="records"),
        "matriz_hallazgos": hallazgos,
        "controles_calidad": {
            "cobertura": info.get("cobertura", "0/0"),
            "tiempo_citas_s": tiempo_citas,
            "tiempo_agente_s": info.get("segundos", 0),
            "llamadas_herramientas": len(traza),
            "inventario_permisos": permisos,
            "errores_agente": info.get("errores", []),
            "limitaciones_formato": limitaciones_formato,
        },
        "traza_agente": traza,
        "informe_markdown": informe,
    }


FRONTEND_DIR = ROOT_DIR / "frontend"
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
