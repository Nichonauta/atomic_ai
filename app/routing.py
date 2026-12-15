from __future__ import annotations

import re
import unicodedata
from typing import Literal, Optional

from .content import split_content
from .schemas import ChatMessage

# Modelos virtuales que el cliente (p. ej. el picker del provider
# "atomicproxy" en OpenCode) puede elegir. OJO: son modelos de *pipeline*,
# no de inferencia — el modelo real que se manda al upstream siempre es
# settings.upstream_model (.env). El campo "model" de la respuesta sigue
# siendo el upstream real, igual que hasta ahora.
DIRECT_MODEL = "atomic-direct"
AUTO_MODEL = "atomic-auto"
DECOMPOSE_MODEL = "atomic-decompose"
VIRTUAL_MODELS = (DIRECT_MODEL, AUTO_MODEL, DECOMPOSE_MODEL)

Mode = Literal["direct", "decompose"]


def _normalize_model_id(model: Optional[str]) -> str:
    """`atomic-direct` tal cual, o el último segmento si el cliente mandó
    algo como `atomicproxy/atomic-direct`. Devuelve "" si no hay modelo."""
    if not model:
        return ""
    return model.strip().lower().rsplit("/", 1)[-1]


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


_CODING_HINTS = re.compile(
    r"\b(corrij|corrig|implement|refator|refactor|depur|debug|diagnost|compil|"
    r"arquiv|archivo|fun[cç][aã]o|funcion|clase|modulo|m[oó]dulo|bug|"
    r"c[oó]dig|codigo|teste|testa|ejecut|execute|rodar|rode|"
    r"fix|build|criar|cria|edit|edita|escrev|escrib|program)",
    re.IGNORECASE,
)

_ENUMERATED_ITEM = re.compile(r"^\s*(?:\d+\s*[.)]\s+|[-*•]\s+)\S", re.MULTILINE)


def _last_user_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return split_content(message.content)[0]
    return ""


def count_enumerated_deliverables(text: str) -> int:
    """Ítems en lista (numerada o con viñetas) del texto del turno. Es la
    señal barata de 'multi-entrega conocida de antemano' que el router usa
    — sin llamar a ningún LLM."""
    return len(_ENUMERATED_ITEM.findall(text))


def looks_like_coding(text: str) -> bool:
    return bool(_CODING_HINTS.search(_strip_accents(text)))


def resolve_mode(
    requested_model: Optional[str],
    messages: list[ChatMessage],
    *,
    has_tools: bool,
) -> tuple[Mode, str]:
    """Decide el pipeline de UN request: "direct" (pass-through al upstream,
    el agente del cliente conserva su loop) o "decompose" (el pipeline de
    descomposición de siempre). Devuelve (mode, reason) para el log.

    Reglas, en orden:
    1. Modelos virtuales explícitos mandan: atomic-direct / atomic-decompose.
    2. atomic-auto, turno que termina en resultados de tool: direct por
       defecto (el loop tool del cliente sigue abierto); el caller (main)
       puede promover a decompose si hay una sesión pausada que reanudar.
    3. atomic-auto con >=3 entregas enumeradas y NO de código: decompose.
    4. atomic-auto en cualquier otro caso: direct (en la duda, direct: el
       agente ya planifica; descomponer a ciegas cuesta latencia/tokens).
    5. Cualquier otro model id (o ninguno): decompose — compatibilidad con
       los clientes configurados antes de los modos virtuales (p. ej. el
       provider atomicproxy que manda el id viejo de DeepSeek), que hoy
       esperan el pipeline completo.
    """
    model_id = _normalize_model_id(requested_model)

    if model_id == DIRECT_MODEL:
        return "direct", "explicit_direct"
    if model_id == DECOMPOSE_MODEL:
        return "decompose", "explicit_decompose"

    if model_id == AUTO_MODEL:
        if messages and messages[-1].role == "tool":
            return "direct", "tool_result"
        text = _last_user_text(messages)
        if count_enumerated_deliverables(text) >= 3 and not looks_like_coding(text):
            return "decompose", "auto_multi_deliverable"
        return "direct", "auto_default"

    return "decompose", "legacy_model"
