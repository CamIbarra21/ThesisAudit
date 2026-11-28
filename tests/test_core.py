import io
import unittest
import zipfile
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pandas as pd
from ollama import ResponseError as OllamaResponseError
from backend import config, main, security, tools as backend_tools
from backend.citations_wf import (
    clasificar_referencia,
    cruzar_citas_y_referencias,
    extraer_campos_referencia,
    extraer_citas_en_texto,
    revisar_apa7,
    separar_tesis,
)
from backend import ingesta
from backend.ingesta import estandarizar_a_markdown
from backend.tools import (
    ContextoMatriz,
    construir_herramientas_matriz,
    leer_matriz_desde_texto,
    parsear_bibtex,
)
from fastapi.testclient import TestClient
from markitdown import FileConversionException

TEST_SESSION_ID = "f5cf9a0a-5e41-4f80-b311-f640f9d1c9ea"


class BibtexParsingTests(unittest.TestCase):
    def test_parses_nested_title_and_fields(self):
        entries = parsear_bibtex(
            "@article{smith2024,\n"
            "  title = {Learning {with nested, braces}},\n"
            "  year = {2024},\n"
            "  author = {Smith, Jane and Doe, John}\n"
            "}\n"
        )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["clave"], "smith2024")
        self.assertEqual(entries[0]["title"], "Learning {with nested, braces}")
        self.assertEqual(entries[0]["year"], "2024")

    def test_ignores_incomplete_entry(self):
        self.assertEqual(parsear_bibtex("@article{unfinished, title={No close"), [])


class CitationParsingTests(unittest.TestCase):
    def test_separates_references_and_extracts_parenthetical_citation(self):
        body, references = separar_tesis(
            "Texto con (García et al., 2024).\n\n"
            "## Referencias\n\nGarcía, A. (2024). Título."
        )

        self.assertIn("(García et al., 2024)", body)
        self.assertEqual(len(references), 1)
        self.assertEqual(
            extraer_citas_en_texto(body),
            [{"cita": "(García et al., 2024)", "apellido": "García", "anio": 2024}],
        )

    def test_parses_plain_pdf_sections_and_reflows_wrapped_references(self):
        thesis = (
            "Texto con (Condori\n\nHuanca, 2025).\n\n"
            "4\n\fReferencias\n\n"
            "Brown, T., Mann, B.,\n\n"
            "D. (2020). Language models are few-shot learners.\n\n"
            "Condori Huanca, M. (2025). Inteligencia artificial generativa."
        )
        body, reference_texts = separar_tesis(thesis)
        citations = extraer_citas_en_texto(body)
        llm = MagicMock()
        llm.complete.return_value = SimpleNamespace(
            text='{"titulo":"Título","autores":[],"fuente":"Revista"}'
        )
        references = [
            extraer_campos_referencia(reference, llm)
            for reference in reference_texts
        ]
        problems = cruzar_citas_y_referencias(references, citations, [], False)

        self.assertEqual(len(reference_texts), 2)
        self.assertEqual(citations[0]["apellido"], "Condori Huanca")
        self.assertFalse(any(
            problem["estado"] == "falta_en_referencias"
            for problem in problems
        ))

    def test_extracts_json_wrapped_in_markdown_fences(self):
        llm = MagicMock()
        llm.complete.return_value = SimpleNamespace(
            text='```json\n{"titulo":"Título de prueba","autores":["Pérez"],"fuente":"Revista"}\n```'
        )

        reference = extraer_campos_referencia("Pérez, J. (2024). Título", llm)

        self.assertEqual(reference["titulo"], "Título de prueba")
        self.assertEqual(reference["anio"], 2024)

    def test_skips_llm_when_regex_extracts_reference_title(self):
        llm = MagicMock()

        reference = extraer_campos_referencia(
            "Smith, J. (2024). Research title. Journal of Testing, 2(1), 3-4.",
            llm,
        )

        llm.complete.assert_not_called()
        self.assertEqual(reference["titulo"], "Research title")

    def test_skips_llm_for_oversized_unparsed_reference(self):
        llm = MagicMock()
        reference_text = "Smith, J. (2024). " + ("x" * 6001)

        reference = extraer_campos_referencia(reference_text, llm)

        llm.complete.assert_not_called()
        self.assertEqual(reference["anio"], 2024)

    def test_falls_back_when_ollama_returns_invalid_json(self):
        llm = MagicMock()
        llm.complete.return_value = SimpleNamespace(text="not JSON")

        reference = extraer_campos_referencia(
            "Smith, J. (2024). Research title",
            llm,
        )

        self.assertEqual(reference["titulo"], "")
        self.assertEqual(reference["anio"], 2024)

    def test_propagates_ollama_connection_errors(self):
        llm = MagicMock()
        llm.complete.side_effect = httpx.ConnectError("Ollama is unavailable")

        with self.assertRaises(httpx.ConnectError):
            extraer_campos_referencia("Smith, J. (2024). Research title", llm)

    def test_apa_checks_skip_unverifiable_pdf_italics(self):
        reference = "Smith, J. (2024). Research title. Journal."

        self.assertEqual(revisar_apa7(reference, verificar_cursiva=False), [])
        self.assertTrue(any(
            "cursiva" in issue
            for issue in revisar_apa7(reference, verificar_cursiva=True)
        ))

    def test_reports_apa_issues_even_when_external_apis_fail(self):
        reference = {
            "id": "smith2024",
            "titulo": "Research title",
            "doi": None,
            "apa": ["El año debe ir entre paréntesis."],
            "evidencia": {
                "openalex": None,
                "crossref": None,
                "error_api": "OpenAlex no respondió.",
            },
            "biblioteca": {
                "disponible": False,
                "guardada": False,
                "anio": None,
            },
        }

        result = clasificar_referencia(reference)

        self.assertEqual(result["estado"], "no_verificable")
        self.assertIn("El año debe ir entre paréntesis.", result["hallazgos"])


class IngestionTests(unittest.TestCase):
    def test_preserves_utf8_markdown_and_rejects_unsupported_extensions(self):
        self.assertEqual(
            estandarizar_a_markdown("tesis.md", "# Introducción\n\nacción".encode()),
            "# Introducción\n\nacción",
        )
        with self.assertRaisesRegex(ValueError, "no soportado"):
            estandarizar_a_markdown("tesis.xlsx", b"contenido")

    def test_converts_docx_to_markdown_text(self):
        document = io.BytesIO()
        with zipfile.ZipFile(document, "w") as archive:
            archive.writestr(
                "[Content_Types].xml",
                """<?xml version="1.0" encoding="UTF-8"?>
                <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
                  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
                  <Default Extension="xml" ContentType="application/xml"/>
                  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
                </Types>""",
            )
            archive.writestr(
                "_rels/.rels",
                """<?xml version="1.0" encoding="UTF-8"?>
                <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
                  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
                </Relationships>""",
            )
            archive.writestr(
                "word/document.xml",
                """<?xml version="1.0" encoding="UTF-8"?>
                <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                  <w:body>
                    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Introducción</w:t></w:r></w:p>
                    <w:p><w:r><w:t>Contenido de prueba.</w:t></w:r></w:p>
                    <w:sectPr/>
                  </w:body>
                </w:document>""",
            )
        text = estandarizar_a_markdown("tesis.docx", document.getvalue())

        self.assertIn("Introducción", text)
        self.assertIn("Contenido de prueba.", text)

    def test_converts_minimal_pdf(self):
        content = b"BT /F1 14 Tf 50 750 Td (Texto PDF de prueba) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for index, obj in enumerate(objects, 1):
            offsets.append(len(pdf))
            pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
        xref = len(pdf)
        pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            pdf.extend(f"{offset:010d} 00000 n \n".encode())
        pdf.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>"
            f"\nstartxref\n{xref}\n%%EOF".encode()
        )

        text = estandarizar_a_markdown("tesis.pdf", bytes(pdf))

        self.assertIn("Texto PDF de prueba", text)

    def test_docx_uses_html_fallback_when_markitdown_converter_fails(self):
        conversion = FileConversionException(attempts=[])
        with patch.object(
            ingesta._CONVERSOR_MD, "convert", side_effect=conversion
        ), patch(
            "mammoth.convert_to_html",
            return_value=SimpleNamespace(value="<h1>Título</h1>"),
        ), patch.object(
            ingesta._CONVERSOR_MD,
            "convert_stream",
            return_value=SimpleNamespace(text_content="# Título"),
        ) as convert_stream:
            text = estandarizar_a_markdown("tesis.docx", b"contenido")

        self.assertEqual(text, "# Título")
        self.assertEqual(
            convert_stream.call_args.kwargs["stream_info"].extension,
            ".html",
        )


class MatrixIsolationTests(unittest.TestCase):
    def test_extracts_dimensions_and_keeps_contexts_isolated(self):
        thesis = """## Matriz de consistencia
**Problema general:** ¿Cómo se relacionan las variables?
- OE1: evaluar la satisfacción del estudiante
- HE1: la satisfacción del estudiante mejora
Variable independiente: tutoría
Variable dependiente: satisfacción (dimensiones: asistencia, rendimiento)
"""
        matrix = leer_matriz_desde_texto(thesis)
        self.assertEqual(matrix["VD.D1"], "asistencia")
        self.assertEqual(matrix["VD.D2"], "rendimiento")

        first = ContextoMatriz(matriz=matrix)
        second = ContextoMatriz(matriz=matrix.copy())
        _, first_tools = construir_herramientas_matriz(first)
        construir_herramientas_matriz(second)
        first_tools["comparar"]("OE1", "HE1")
        self.assertEqual(first.revisados, set())
        first_tools["terminos_huerfanos"]("OE1")
        first_tools["registrar_hallazgo"]("OE1", "desalineación", "prueba")

        self.assertEqual(len(first.hallazgos), 1)
        self.assertEqual(second.hallazgos, [])
        self.assertEqual(second.revisados, set())
        self.assertEqual(first.revisados, {"OE1"})

    def test_parses_numbered_pdf_matrix_with_wrapped_values(self):
        thesis = """2. Matriz de consistencia

Problema general: ¿Cuál es el efecto del uso de ChatGPT?

Objetivo general: Determinar el efecto del uso de ChatGPT.

Objetivos específicos:
• OE1: Evaluar la coherencia textual.

Hipótesis general: El uso de ChatGPT mejora la escritura.

• HE1: Mejora la coherencia textual.
• HE2: Reduce la ansiedad de los estudiantes.

Variables:
• Variable independiente: uso de ChatGPT.
• Variable dependiente: calidad de escritura (dimensiones: coherencia, ortografía).

2
\f3. Metodología
Enfoque cuantitativo.
"""
        matrix = leer_matriz_desde_texto(thesis)

        self.assertEqual(
            set(matrix),
            {"PG", "OG", "OE1", "HG", "HE1", "HE2", "VI", "VD", "VD.D1", "VD.D2"},
        )
        self.assertEqual(matrix["HE2"], "Reduce la ansiedad de los estudiantes.")
        self.assertEqual(matrix["VD.D2"], "ortografía")
        self.assertNotIn("Metodología", matrix["VD"])

    def test_rebuilds_matrix_from_sections_when_no_matrix_heading(self):
        thesis = """# ÍNDICE
     1. [Objetivo General 23](#_heading=h.abc)

### Formulación del Problema

Contexto del problema en el operador logístico.

### ¿De qué manera un sistema de detección mejora la detección de phishing?

## Objetivos

### Objetivo General

Implementar un sistema de detección de phishing en correos electrónicos.

### Objetivos Específicos

**OE1.** Construir un corpus de correos electrónicos.

**OE2.** Evaluar el desempeño del sistema de detección.

## Propuesta de Solución
"""
        matrix = leer_matriz_desde_texto(thesis)

        self.assertEqual(set(matrix), {"PG", "OG", "OE1", "OE2"})
        self.assertTrue(matrix["PG"].startswith("¿De qué manera"))
        self.assertEqual(
            matrix["OG"],
            "Implementar un sistema de detección de phishing en correos electrónicos.",
        )
        self.assertEqual(matrix["OE2"], "Evaluar el desempeño del sistema de detección.")

        ctx = ContextoMatriz(matriz=matrix)
        _, callables = construir_herramientas_matriz(ctx)
        resultado = callables["terminos_huerfanos"]("OE2")
        self.assertIn("objetivo", resultado["comparado_con"])

    def test_baseline_tolerates_detailed_objectives_but_flags_disconnected_ones(self):
        from backend.matrix_agent import ejecutar_linea_base_codigo

        matrix = {
            "PG": "¿Cómo mejora un sistema de detección de phishing la seguridad del correo?",
            "OG": "Implementar un sistema de detección de phishing para el correo corporativo.",
            "OE1": "Diseñar un sistema de detección de phishing para correo con arquitectura "
                   "BERT, BiLSTM y metadatos estructurales.",
            "OE2": "Reducir la ansiedad laboral.",
        }
        ctx = ContextoMatriz(matriz=matrix)
        _, callables = construir_herramientas_matriz(ctx)

        self.assertTrue(callables["terminos_huerfanos"]("OE1")["anclado"])
        ids = [hallazgo["id"] for hallazgo in ejecutar_linea_base_codigo(ctx, callables)]
        self.assertEqual(ids, ["OE2"])

    def test_returns_empty_when_document_has_no_objectives(self):
        self.assertEqual(leer_matriz_desde_texto("# Introducción\nTexto libre."), {})


class ApiBoundaryTests(unittest.TestCase):
    def setUp(self):
        main.SESIONES_MENDELEY.clear()
        main.ESTADOS_OAUTH_PENDIENTES.clear()
        self.client = TestClient(main.app)

    def _post_review_with_stubs(self, files, library_fetch=None, base_findings=None):
        matrix_result = {
            "hallazgos": [],
            "base_codigo": base_findings or [],
            "traza": [],
            "info": {"cobertura": "0/0", "segundos": 0.0, "errores": []},
        }
        library_fetch = library_fetch or AsyncMock(return_value=[])
        with patch.object(main, "_obtener_clientes_llm", return_value=(MagicMock(),) * 3), \
             patch.object(
                 main,
                 "ejecutar_workflow_citas",
                 return_value=(
                     pd.DataFrame(
                         columns=["id", "titulo", "estado", "icono", "biblioteca", "hallazgos"]
                     ),
                     pd.DataFrame(columns=["cita", "estado", "biblioteca"]),
                     0.1,
                 ),
             ), patch.object(
                 main,
                 "revisar_matriz_con_agente",
                 new=AsyncMock(return_value=matrix_result),
             ), patch.object(
                 main, "generar_resumen_verificado", return_value="Resumen de prueba."
             ), patch.object(
                 main, "construir_informe_markdown", return_value="# Informe"
             ), patch.object(
                 main, "obtener_biblioteca_mendeley_api", new=library_fetch
             ):
            return self.client.post(
                "/api/revisar",
                files=files,
                data={"session_id": TEST_SESSION_ID},
            )

    def test_serves_frontend_and_rejects_unsupported_upload(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        response = self.client.post(
            "/api/revisar",
            files={"tesis_file": ("tesis.xlsx", b"contenido", "application/octet-stream")},
            data={"session_id": TEST_SESSION_ID},
        )
        self.assertEqual(response.status_code, 400)

    def test_rejects_non_bib_library_files(self):
        response = self.client.post(
            "/api/revisar",
            files=[
                ("tesis_file", ("tesis.md", b"texto", "text/markdown")),
                ("bib_file", ("referencias.txt", b"", "text/plain")),
            ],
            data={"session_id": TEST_SESSION_ID},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(".bib", response.json()["detail"])

    def test_review_endpoint_returns_frontend_payload(self):
        response = self._post_review_with_stubs({
            "tesis_file": ("tesis.md", b"texto de prueba", "text/markdown"),
        })

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(
            set(payload),
            {
                "tiempo_total_s",
                "fuente_biblioteca",
                "resumen_ia",
                "metricas",
                "referencias",
                "citas_en_texto",
                "matriz_hallazgos",
                "controles_calidad",
                "traza_agente",
                "informe_markdown",
            },
        )
        self.assertEqual(payload["metricas"]["total_referencias"], 0)
        self.assertEqual(payload["informe_markdown"], "# Informe")

    def test_ollama_missing_model_returns_actionable_json_error(self):
        ollama_error = OllamaResponseError("model not found", status_code=404)
        with patch.object(
            main,
            "_obtener_clientes_llm",
            return_value=(MagicMock(),) * 3,
        ), patch.object(
            main,
            "ejecutar_workflow_citas",
            side_effect=ollama_error,
        ):
            response = self.client.post(
                "/api/revisar",
                files={"tesis_file": ("tesis.md", b"texto de prueba", "text/markdown")},
                data={"session_id": TEST_SESSION_ID},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("ollama pull qwen3:1.7b", response.json()["detail"])

    def test_ollama_connection_error_returns_actionable_json_error(self):
        with patch.object(
            main,
            "_obtener_clientes_llm",
            return_value=(MagicMock(),) * 3,
        ), patch.object(
            main,
            "ejecutar_workflow_citas",
            side_effect=httpx.ConnectError("Ollama is unavailable"),
        ):
            response = self.client.post(
                "/api/revisar",
                files={"tesis_file": ("tesis.md", b"texto de prueba", "text/markdown")},
                data={"session_id": TEST_SESSION_ID},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("http://localhost:11434", response.json()["detail"])

    def test_mendeley_library_has_priority_over_bib_file(self):
        main.SESIONES_MENDELEY[TEST_SESSION_ID] = "private-token"
        library_fetch = AsyncMock(return_value=[{"title": "Mendeley reference"}])

        response = self._post_review_with_stubs(
            {
                "tesis_file": ("tesis.md", b"texto de prueba", "text/markdown"),
                "bib_file": ("referencias.bib", b"@article{x}", "text/plain"),
            },
            library_fetch=library_fetch,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["fuente_biblioteca"],
            "Mendeley Vinculado (1 documentos)",
        )
        library_fetch.assert_awaited_once_with("private-token")

    def test_mendeley_network_failure_falls_back_to_bib(self):
        main.SESIONES_MENDELEY[TEST_SESSION_ID] = "private-token"
        library_fetch = AsyncMock(
            side_effect=httpx.RequestError("network unavailable")
        )

        response = self._post_review_with_stubs(
            {
                "tesis_file": ("tesis.md", b"texto de prueba", "text/markdown"),
                "bib_file": (
                    "referencias.bib",
                    b"@article{x, title={Research}, year={2024}}",
                    "text/plain",
                ),
            },
            library_fetch=library_fetch,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Archivo BibTeX (1 documentos)", response.json()["fuente_biblioteca"])
        self.assertIn("Mendeley no disponible", response.json()["fuente_biblioteca"])

    def test_returns_deterministic_matrix_alerts_when_agent_has_none(self):
        response = self._post_review_with_stubs(
            {"tesis_file": ("tesis.md", b"texto de prueba", "text/markdown")},
            base_findings=[{
                "id": "HE3",
                "problema": "términos sin conexión",
            }],
        )

        self.assertEqual(response.status_code, 200)
        alert = response.json()["matriz_hallazgos"][0]
        self.assertEqual(alert["id"], "HE3")
        self.assertEqual(alert["origen"], "linea_base")
        self.assertIn("validación", alert["evidencia"])

    def test_configures_three_profiles_for_the_local_qwen_model(self):
        config.crear_clientes_llm.cache_clear()
        self.addCleanup(config.crear_clientes_llm.cache_clear)
        with patch.object(config, "OLLAMA_MODEL", "qwen3:1.7b"), patch.object(
            config,
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ):
            llm, llm_json, llm_think = config.crear_clientes_llm()

        self.assertEqual(
            [client.model for client in (llm, llm_json, llm_think)],
            ["qwen3:1.7b"] * 3,
        )
        self.assertTrue(llm_json.json_mode)
        self.assertTrue(llm_think.thinking)


class MendeleyOAuthTests(unittest.TestCase):
    def setUp(self):
        main.SESIONES_MENDELEY.clear()
        main.ESTADOS_OAUTH_PENDIENTES.clear()
        self.client = TestClient(main.app)

    def test_status_reports_optional_oauth_configuration(self):
        with patch.object(main, "MENDELEY_CLIENT_ID", ""), patch.object(
            main, "MENDELEY_CLIENT_SECRET", ""
        ):
            response = self.client.get(
                "/api/auth/mendeley/status",
                params={"session_id": TEST_SESSION_ID},
            )
            login = self.client.get(
                "/api/auth/mendeley/login",
                params={"session_id": TEST_SESSION_ID},
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"oauth_configurado": False, "vinculado": False},
        )
        self.assertEqual(
            login.headers["location"],
            "/?mendeley_error=not_configured",
        )

    def test_oauth_state_is_one_time_and_token_is_stored_by_session(self):
        with patch.object(main, "MENDELEY_CLIENT_ID", "client-id"), patch.object(
            main, "MENDELEY_CLIENT_SECRET", "client-secret"
        ):
            login = self.client.get(
                "/api/auth/mendeley/login",
                params={"session_id": TEST_SESSION_ID},
                follow_redirects=False,
            )
            query = parse_qs(urlparse(login.headers["location"]).query)
            state = query["state"][0]
            self.assertEqual(query["scope"], ["all"])
            self.assertEqual(
                main.ESTADOS_OAUTH_PENDIENTES[state][0],
                TEST_SESSION_ID,
            )

            token_response = MagicMock()
            token_response.status_code = 200
            token_response.json.return_value = {"access_token": "private-token"}
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = False
            client.post.return_value = token_response
            with patch("backend.main.httpx.AsyncClient", return_value=client):
                callback = self.client.get(
                    "/api/auth/mendeley/callback",
                    params={"code": "authorization-code", "state": state},
                    follow_redirects=False,
                )

        self.assertEqual(
            callback.headers["location"],
            "/?mendeley_connected=true",
        )
        self.assertEqual(
            main.SESIONES_MENDELEY[TEST_SESSION_ID],
            "private-token",
        )
        self.assertNotIn(state, main.ESTADOS_OAUTH_PENDIENTES)
        client.post.assert_awaited_once()

    def test_callback_rejects_unknown_state_without_token_exchange(self):
        with patch.object(main, "MENDELEY_CLIENT_ID", "client-id"), patch.object(
            main, "MENDELEY_CLIENT_SECRET", "client-secret"
        ), patch("backend.main.httpx.AsyncClient") as async_client:
            response = self.client.get(
                "/api/auth/mendeley/callback",
                params={"code": "authorization-code", "state": "forged-state"},
                follow_redirects=False,
            )

        self.assertEqual(
            response.headers["location"],
            "/?mendeley_error=auth_failed",
        )
        async_client.assert_not_called()


class MendeleyApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_fetches_documents_with_get_and_normalizes_bibliography(self):
        response = MagicMock()
        response.json.return_value = [{
            "id": "mendeley-id",
            "title": "Research Title",
            "year": 2024,
            "authors": [
                {"last_name": "Doe", "first_name": "Jane"},
                {"last_name": "Smith", "first_name": "Alex"},
            ],
            "identifiers": {"doi": "10.1234/example"},
        }]
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.get.return_value = response

        with patch.object(backend_tools.httpx, "AsyncClient", return_value=client):
            documents = await backend_tools.obtener_biblioteca_mendeley_api(
                "private-token"
            )

        self.assertEqual(documents, [{
            "clave": "mendeley-id",
            "title": "Research Title",
            "year": "2024",
            "author": "Doe, Jane and Smith, Alex",
            "doi": "10.1234/example",
        }])
        client.get.assert_awaited_once()
        self.assertEqual(
            client.get.await_args.args[0],
            "https://api.mendeley.com/documents",
        )
        self.assertEqual(
            client.get.await_args.kwargs["headers"]["Authorization"],
            "Bearer private-token",
        )
        client.post.assert_not_awaited()


class SecretRedactionTests(unittest.TestCase):
    def test_summary_uses_local_model_and_verifies_findings(self):
        llm = MagicMock()
        llm.complete.return_value = SimpleNamespace(
            text="Revisa smith2024 y OE1 por falta de coherencia."
        )
        references = pd.DataFrame([{
            "id": "smith2024",
            "estado": "error_apa",
            "hallazgos": "Falta cursiva.",
        }])
        citations = pd.DataFrame(columns=["cita", "estado", "biblioteca"])

        summary = security.generar_resumen_verificado(
            references,
            citations,
            [{"id": "OE1", "problema": "sin conexión"}],
            llm,
        )

        self.assertEqual(summary, "Revisa smith2024 y OE1 por falta de coherencia.")

    def test_report_lists_deterministic_signals_separately(self):
        empty_references = pd.DataFrame(
            columns=["id", "titulo", "estado", "icono", "biblioteca", "hallazgos"]
        )
        empty_citations = pd.DataFrame(columns=["cita", "estado", "biblioteca"])

        report = security.construir_informe_markdown(
            empty_references,
            empty_citations,
            [{
                "id": "HE3",
                "problema": "términos sin conexión",
                "evidencia": "Validar metodológicamente.",
                "origen": "linea_base",
            }],
            [{"id": "HE3", "problema": "términos sin conexión"}],
            {},
            [],
            "Resumen de prueba.",
        )

        self.assertIn("Señales de la línea base determinista", report)
        self.assertIn("HE3", report)

    def test_report_rejects_provider_key_leaks(self):
        empty_references = pd.DataFrame(
            columns=["id", "titulo", "estado", "icono", "biblioteca", "hallazgos"]
        )
        empty_citations = pd.DataFrame(columns=["cita", "estado", "biblioteca"])
        secret = "openalex-test-secret"
        with patch.object(security, "OPENALEX_API_KEY", secret):
            with self.assertRaisesRegex(RuntimeError, "API key"):
                security.construir_informe_markdown(
                    empty_references,
                    empty_citations,
                    [],
                    [],
                    {},
                    [],
                    secret,
                )


if __name__ == "__main__":
    unittest.main()
