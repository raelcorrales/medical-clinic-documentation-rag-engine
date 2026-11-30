import hmac
import re

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Exige la cabecera X-API-Key cuando API_KEY está configurada.

    En producción API_KEY es obligatoria: sin ella se rechaza toda petición (fail-closed).
    """
    settings = get_settings()
    if not settings.API_KEY:
        if settings.APP_ENV == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Servicio sin autenticación configurada.",
            )
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), settings.API_KEY.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key inválida o ausente.")


_UNSAFE_CHARS = re.compile(r"[^\w.\- ()]", re.UNICODE)


def safe_filename(name: str, max_len: int = 120) -> str:
    """Normaliza un nombre de archivo subido por el usuario (sin rutas ni caracteres de control)."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _UNSAFE_CHARS.sub("_", base).strip(" .") or "documento.pdf"
    return cleaned[-max_len:]
