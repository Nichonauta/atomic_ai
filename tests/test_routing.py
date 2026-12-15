from app.config import settings
from app.routing import resolve_mode
from app.schemas import ChatMessage


def _msgs(*pairs):
    return [ChatMessage(role=role, content=content) for role, content in pairs]


def test_explicit_virtual_models():
    msgs = _msgs(("user", "oi"))
    assert resolve_mode("atomic-direct", msgs, has_tools=False) == ("direct", "explicit_direct")
    assert resolve_mode("atomic-decompose", msgs, has_tools=False) == (
        "decompose",
        "explicit_decompose",
    )
    # El picker de OpenCode puede mandar el id con prefijo de provider.
    assert resolve_mode("atomicproxy/atomic-direct", msgs, has_tools=False)[0] == "direct"


def test_unknown_or_missing_model_keeps_legacy_decompose_pipeline():
    msgs = _msgs(("user", "hola"))
    assert resolve_mode("DeepSeek-V4.1-Flash-1017", msgs, has_tools=False) == (
        "decompose",
        "legacy_model",
    )
    assert resolve_mode(None, msgs, has_tools=False) == ("decompose", "legacy_model")


def test_auto_short_request_goes_direct():
    msgs = _msgs(("user", "oi"))
    assert resolve_mode("atomic-auto", msgs, has_tools=False) == ("direct", "auto_default")


def test_auto_coding_request_with_tools_goes_direct_even_enumerated():
    text = "1. corrija el bug de login\n2. implemente la funcion de logout\n3. corrija los tests"
    msgs = _msgs(("user", text))
    assert resolve_mode("atomic-auto", msgs, has_tools=True) == ("direct", "auto_default")


def test_auto_textual_multi_deliverable_goes_decompose():
    text = "resuma los documentos:\n1. el informe anual\n2. el balance\n3. el acta de la reunion"
    msgs = _msgs(("user", text))
    assert resolve_mode("atomic-auto", msgs, has_tools=False) == (
        "decompose",
        "auto_multi_deliverable",
    )


def test_auto_tool_result_turn_goes_direct_by_default():
    msgs = _msgs(("user", "lee algo"), ("tool", "contenido"))
    assert resolve_mode("atomic-auto", msgs, has_tools=True) == ("direct", "tool_result")


async def test_direct_mode_single_upstream_call_passthrough(client, fake_upstream):
    fake_upstream.queue_completion(content="respuesta directa")
    tools = [{"type": "function", "function": {"name": "leer", "description": "lee"}}]
    payload = {
        "model": "atomic-direct",
        "messages": [
            {"role": "system", "content": "eres un agente de codigo"},
            {"role": "user", "content": "corrija el bug de login"},
        ],
        "tools": tools,
        "temperature": 0.2,
    }
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "respuesta directa"
    assert body["model"] == settings.upstream_model

    # Exactamente 1 llamada, sin descomposición (sin response_format), con
    # los mensajes del cliente intactos y tools/temperature reenviados.
    assert len(fake_upstream.received) == 1
    received = fake_upstream.received[0]
    assert received["model"] == settings.upstream_model
    assert not received.get("response_format")
    assert received["messages"] == payload["messages"]
    assert received["tools"] == tools
    assert received["temperature"] == 0.2


async def test_direct_mode_streaming(client, fake_upstream):
    fake_upstream.queue_stream(pieces=["hola ", "mundo"])
    payload = {
        "model": "atomic-direct",
        "messages": [{"role": "user", "content": "oi"}],
        "stream": True,
    }
    async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        text = (await resp.aread()).decode()
    assert "hola " in text and "mundo" in text
    assert "[DONE]" in text
    assert len(fake_upstream.received) == 1


async def test_direct_mode_tool_loop_stays_with_client(client, fake_upstream):
    fake_upstream.queue_completion(
        tool_calls=[{"id": "call_1", "function": {"name": "leer", "arguments": "{}"}}]
    )
    tools = [{"type": "function", "function": {"name": "leer"}}]
    payload = {
        "model": "atomic-direct",
        "messages": [{"role": "user", "content": "lee el archivo x"}],
        "tools": tools,
    }
    resp1 = await client.post("/v1/chat/completions", json=payload)
    body1 = resp1.json()
    assert body1["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = body1["choices"][0]["message"]["tool_calls"]

    fake_upstream.queue_completion(content="listo")
    payload2 = {
        "model": "atomic-direct",
        "messages": payload["messages"]
        + [
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "call_1", "content": "contenido del archivo x"},
        ],
        "tools": tools,
    }
    resp2 = await client.post("/v1/chat/completions", json=payload2)
    assert resp2.json()["choices"][0]["message"]["content"] == "listo"

    # 1 llamada por turno, ninguna de descomposición en todo el loop.
    assert len(fake_upstream.received) == 2
    assert not any(r.get("response_format") for r in fake_upstream.received)


async def test_auto_mode_short_request_skips_decomposition(client, fake_upstream):
    fake_upstream.queue_completion(content="hola")
    payload = {"model": "atomic-auto", "messages": [{"role": "user", "content": "oi"}]}
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.json()["choices"][0]["message"]["content"] == "hola"
    assert len(fake_upstream.received) == 1


async def test_auto_mode_multi_deliverable_uses_decompose_pipeline(client, fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resumen final"])
    payload = {
        "model": "atomic-auto",
        "messages": [
            {
                "role": "user",
                "content": "resuma:\n1. el informe anual\n2. el balance\n3. el acta",
            }
        ],
    }
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.json()["choices"][0]["message"]["content"] == "resumen final"
    # Pipeline completo: 1 descomposición + 1 ejecución (fast-path).
    assert len(fake_upstream.received) == 2
    assert fake_upstream.received[0].get("response_format")


async def test_explicit_decompose_mode_keeps_full_pipeline(client, fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])
    payload = {"model": "atomic-decompose", "messages": [{"role": "user", "content": "oi"}]}
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.json()["choices"][0]["message"]["content"] == "ok"
    assert len(fake_upstream.received) == 2


async def test_models_endpoint_lists_virtual_modes_and_upstream(client):
    resp = await client.get("/v1/models")
    ids = [m["id"] for m in resp.json()["data"]]
    assert "atomic-direct" in ids
    assert "atomic-auto" in ids
    assert "atomic-decompose" in ids
    assert settings.upstream_model in ids
