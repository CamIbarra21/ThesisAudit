"""Configuración de entorno, límites y clientes LlamaIndex para Ollama local."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from llama_index.llms.ollama import Ollama

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "asesor@universidad.edu")
MENDELEY_CLIENT_ID = os.getenv("MENDELEY_CLIENT_ID", "")
MENDELEY_CLIENT_SECRET = os.getenv("MENDELEY_CLIENT_SECRET", "")
MENDELEY_REDIRECT_URI = os.getenv(
    "MENDELEY_REDIRECT_URI",
    "http://localhost:8000/api/auth/mendeley/callback",
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
LIMITES_AGENTE = {"max_iterations": 25, "timeout_s": 120}
# Un elemento de la matriz está "anclado" si comparte al menos `min_compartidos` términos
# con su referencia y cubre al menos `min_cobertura_pct` % de sus términos. Los objetivos
# reales son largos y añaden detalle propio, por eso no se exige cero términos huérfanos.
UMBRALES_MATRIZ = {"min_compartidos": 3, "min_cobertura_pct": 10}


@lru_cache(maxsize=1)
def crear_clientes_llm() -> tuple[Ollama, Ollama, Ollama]:
    """Crea tres perfiles del mismo modelo local: rápido, JSON y razonamiento."""
    common = {
        "model": OLLAMA_MODEL,
        "base_url": OLLAMA_BASE_URL,
        "request_timeout": 300,
        "context_window": 8192,
        "temperature": 0.1,
        "additional_kwargs": {"num_predict": 512},
    }
    return (
        Ollama(**common, thinking=False),
        Ollama(
            **{
                **common,
                "temperature": 0.0,
                "additional_kwargs": {"num_predict": 256},
            },
            thinking=False,
            json_mode=True,
        ),
        Ollama(
            **{
                **common,
                "additional_kwargs": {"num_predict": 1024},
            },
            thinking=True,
        ),
    )
