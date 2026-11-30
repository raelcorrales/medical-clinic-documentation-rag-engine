import re

from common_framework import PIISanitizer

from app.core.config import get_settings

# Identificadores clínicos/personales propios de México que PIISanitizer no cubre.
_CURP = re.compile(r"\b[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b", re.IGNORECASE)
_RECORD_ID = re.compile(r"\b(expediente|exp\.?|nss|folio|paciente)\s*(?:no\.?|num\.?|#|:)?\s*[A-Z0-9\-/]{5,}\b", re.IGNORECASE)

_sanitizer = PIISanitizer()


def redact_query(text: str) -> str:
    """Enmascara datos personales de la consulta antes de embeddings, LLM y respuesta."""
    if not get_settings().PII_REDACTION_ENABLED:
        return text
    out = _sanitizer.sanitize(text).sanitized_text
    out = _CURP.sub("[CURP]", out)
    return _RECORD_ID.sub(lambda m: f"{m.group(1)} [REDACTADO]", out)
