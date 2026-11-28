"""
Capa 0: Estandarización determinista de documentos de entrada (.pdf, .docx, .txt, .md)
hacia un formato Markdown canónico mediante Microsoft MarkItDown.
"""
import io
import os
import tempfile
import zipfile
from pathlib import Path

from markitdown import (
    FileConversionException,
    MarkItDown,
    MarkItDownException,
    StreamInfo,
)

EXTENSIONES_SOPORTADAS = {".pdf", ".docx", ".md", ".txt"}
_CONVERSOR_MD = MarkItDown(enable_plugins=False)


def estandarizar_a_markdown(nombre_archivo: str, contenido_bytes: bytes) -> str:
    """
    Convierte cualquier documento soportado a texto Markdown estándar.
    Si ya es .md o .txt, lo decodifica directamente sin alterar su sintaxis.
    """
    ext = Path(nombre_archivo or "documento.md").suffix.lower()
    if ext not in EXTENSIONES_SOPORTADAS:
        raise ValueError(
            f"Formato '{ext}' no soportado. Sube un archivo "
            f"{', '.join(sorted(EXTENSIONES_SOPORTADAS))}."
        )

    if ext in {".md", ".txt"}:
        try:
            return contenido_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("El archivo debe estar codificado en UTF-8.") from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contenido_bytes)
            tmp_path = tmp.name

        try:
            resultado = _CONVERSOR_MD.convert(tmp_path)
        except FileConversionException:
            if ext != ".docx":
                raise
            from mammoth import convert_to_html

            with open(tmp_path, "rb") as documento:
                html = convert_to_html(documento).value
            resultado = _CONVERSOR_MD.convert_stream(
                io.BytesIO(html.encode("utf-8")),
                stream_info=StreamInfo(extension=".html", mimetype="text/html"),
            )
        return (resultado.text_content or "").strip()
    except (MarkItDownException, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(
            f"No se pudo convertir el archivo {ext}. Verifica que el documento sea válido."
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
