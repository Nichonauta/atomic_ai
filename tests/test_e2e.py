async def test_second_turn_does_not_redecompose_first_turn(client, fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resultado turno 1"])

    payload1 = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "eres un asistente"},
            {"role": "user", "content": "haz A"},
        ],
    }
    resp1 = await client.post("/v1/chat/completions", json=payload1)
    assert resp1.status_code == 200
    assert resp1.json()["choices"][0]["message"]["content"] == "resultado turno 1"
    assert len(fake_upstream.received) == 2

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resultado turno 2"])

    payload2 = {
        "model": "test-model",
        "messages": payload1["messages"]
        + [
            {"role": "assistant", "content": "resultado turno 1"},
            {"role": "user", "content": "haz B"},
        ],
    }
    resp2 = await client.post("/v1/chat/completions", json=payload2)
    assert resp2.status_code == 200
    assert resp2.json()["choices"][0]["message"]["content"] == "resultado turno 2"

    # Solo 2 llamadas nuevas para el turno 2: el turno 1 no se re-decompuso
    # ni se re-ejecutó (fast-path de hoja única: sin síntesis).
    assert len(fake_upstream.received) == 4

    decomp2_user_msg = fake_upstream.received[2]["messages"][1]["content"]
    assert "haz B" in decomp2_user_msg


async def test_new_turn_without_valid_session_still_answers_correctly(client, fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resultado"])

    payload = {
        "messages": [
            {"role": "system", "content": "eres un asistente"},
            {"role": "user", "content": "turno 1 ya resuelto en otro proceso"},
            {"role": "assistant", "content": "ok ya lo hice"},
            {"role": "user", "content": "ahora haz C"},
        ],
    }
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "resultado"

    decomp_user_msg = fake_upstream.received[0]["messages"][1]["content"]
    tarea_section = decomp_user_msg.split("<tarea_a_evaluar>")[1].split("</tarea_a_evaluar>")[0]
    historial_section = decomp_user_msg.split("<historial_conversacion>")[1].split(
        "</historial_conversacion>"
    )[0]
    assert "ahora haz C" in tarea_section
    assert "turno 1 ya resuelto" not in tarea_section
    assert "turno 1 ya resuelto" in historial_section


async def test_expose_reasoning_content_false_hides_reasoning(client, fake_upstream, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "expose_reasoning_content", False)

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resultado"])

    payload = {"messages": [{"role": "user", "content": "hola"}]}
    resp = await client.post("/v1/chat/completions", json=payload)
    body = resp.json()
    assert body["choices"][0]["message"]["reasoning_content"] is None
    assert body["choices"][0]["message"]["content"] == "resultado"


async def test_tool_call_round_trip_through_http_does_not_redecompose(client, fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_1", "function": {"name": "leer", "arguments": "{}"}}])

    payload = {
        "messages": [{"role": "user", "content": "lee el archivo x"}],
        "tools": [{"type": "function", "function": {"name": "leer"}}],
    }
    resp1 = await client.post("/v1/chat/completions", json=payload)
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = body1["choices"][0]["message"]["tool_calls"]
    assert tool_calls[0]["id"] == "call_1"

    fake_upstream.queue_stream(pieces=["listo con el archivo"])

    payload2 = {
        "messages": payload["messages"]
        + [
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "call_1", "content": "contenido del archivo x"},
        ],
        "tools": payload["tools"],
    }
    resp2 = await client.post("/v1/chat/completions", json=payload2)
    assert resp2.status_code == 200
    assert resp2.json()["choices"][0]["message"]["content"] == "listo con el archivo"

    decomposition_calls = [r for r in fake_upstream.received if r.get("response_format")]
    assert len(decomposition_calls) == 1


async def test_parallel_leaf_tool_calls_round_trip_through_http(client, fake_upstream):
    # Etapa 3: dos hojas independientes piden tools en el mismo turno; la
    # respuesta trae un tool_calls combinado y el resume (nueva request,
    # nuevo engine, sesión v2 restaurada) despacha cada resultado a su
    # nodo sin redecomponer.
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": [], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(tool_calls=[{"id": "call_a", "function": {"name": "leer", "arguments": "{}"}}])
    fake_upstream.queue_stream(tool_calls=[{"id": "call_b", "function": {"name": "leer", "arguments": "{}"}}])

    payload = {
        "model": "atomic-decompose",
        "messages": [{"role": "user", "content": "lee dos archivos"}],
        "tools": [{"type": "function", "function": {"name": "leer"}}],
    }
    resp1 = await client.post("/v1/chat/completions", json=payload)
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = body1["choices"][0]["message"]["tool_calls"]
    assert {tc["id"] for tc in tool_calls} == {"call_a", "call_b"}

    fake_upstream.queue_stream(pieces=["resultado final de una"])
    fake_upstream.queue_stream(pieces=["resultado final de otra"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    payload2 = {
        "model": "atomic-decompose",
        "messages": payload["messages"]
        + [
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "call_a", "content": "contenido a"},
            {"role": "tool", "tool_call_id": "call_b", "content": "contenido b"},
        ],
        "tools": payload["tools"],
    }
    resp2 = await client.post("/v1/chat/completions", json=payload2)
    assert resp2.status_code == 200
    content = resp2.json()["choices"][0]["message"]["content"]
    assert "## tarea uno" in content and "## tarea dos" in content
    assert "resultado final de una" in content and "resultado final de otra" in content

    # planner + lote inicial (2) + resume (2) + verificaciones (2).
    assert len(fake_upstream.received) == 7
    # Una sola descomposición: el planner (system "planificador") aparece
    # 1 vez; los otros json_object son verificadores de la etapa 4.
    planner_calls = [
        r
        for r in fake_upstream.received
        if r.get("response_format")
        and "planificador de tareas" in r["messages"][0]["content"]
    ]
    assert len(planner_calls) == 1


async def test_upstream_model_comes_from_settings_not_request(client, fake_upstream):
    from app.config import settings

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    # Mesmo que o cliente envie outro id de modelo, quem manda no upstream
    # é UPSTREAM_MODEL do .env (settings.upstream_model).
    payload = {"model": "modelo-velho-do-cliente", "messages": [{"role": "user", "content": "oi"}]}
    resp = await client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200

    assert fake_upstream.received
    assert all(r["model"] == settings.upstream_model for r in fake_upstream.received)
