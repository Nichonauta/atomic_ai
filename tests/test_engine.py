import logging

from app.config import settings
from app.engine import AtomicDecompositionEngine, GoalContext
from app.upstream import UpstreamClient


def _engine(**kwargs) -> AtomicDecompositionEngine:
    client = UpstreamClient()
    return AtomicDecompositionEngine(client, model="test-model", **kwargs)


async def test_full_run_basic_flow(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["resultado de la tarea"])

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo simple", prior_context="")

    events = [e async for e in engine.run()]

    # Fast-path de hoja única: sin síntesis, el resultado de la Fase 2 es
    # directamente la respuesta final (2 llamadas upstream, no 3).
    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "resultado de la tarea"
    assert len(fake_upstream.received) == 2
    assert not any(k == "tool_calls" for k, _ in events)

    # La Fase 1 lleva el techo de tokens de descomposición configurado.
    from app.config import settings

    assert fake_upstream.received[0]["max_tokens"] == settings.decomposition_max_tokens


async def test_multi_round_tool_calls_preserve_history_within_leaf(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_1", "function": {"name": "leer", "arguments": "{}"}}])
    fake_upstream.queue_stream(tool_calls=[{"id": "call_2", "function": {"name": "escribir", "arguments": "{}"}}])
    fake_upstream.queue_stream(pieces=["listo"])

    engine = _engine(tools=[{"type": "function", "function": {"name": "leer"}}])
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="usa herramientas", prior_context="")

    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break
    assert engine.pending_phase == "leaf"
    assert engine.pending_tool_calls[0]["id"] == "call_1"

    async for kind, _ in engine.resume({"call_1": "contenido leído"}):
        if kind == "tool_calls":
            break
    assert engine.pending_phase == "leaf"
    assert engine.pending_tool_calls[0]["id"] == "call_2"

    round2_request = fake_upstream.received[2]
    round2_tool_ids = [m.get("tool_call_id") for m in round2_request["messages"] if m.get("role") == "tool"]
    assert "call_1" in round2_tool_ids

    events3 = [e async for e in engine.resume({"call_2": "escrito ok"})]

    round3_request = fake_upstream.received[3]
    round3_tool_ids = [m.get("tool_call_id") for m in round3_request["messages"] if m.get("role") == "tool"]
    assert "call_1" in round3_tool_ids and "call_2" in round3_tool_ids

    # Hoja única reanudada: fast-path, el resultado de la hoja es la respuesta.
    content_text = "".join(p for k, p in events3 if k == "content")
    assert content_text == "listo"


async def test_tool_call_during_synthesis_is_resumable(fake_upstream):
    # Desde la etapa 2 la síntesis es solo fallback (resultado con marca
    # NECESITA_HERRAMIENTA): el tool call de la síntesis debe seguir
    # pudiendo dispararse y reanudarse igual que antes.
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": ["n1"], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(pieces=["[[NECESITA_HERRAMIENTA: verificar algo]]"])
    fake_upstream.queue_stream(pieces=["resultado dos"])
    # Etapa 4: n2 tiene acceptance y se verifica antes de la síntesis.
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_s1", "function": {"name": "verificar", "arguments": "{}"}}])
    fake_upstream.queue_stream(pieces=["respuesta final verificada"])

    engine = _engine(tools=[{"type": "function", "function": {"name": "verificar"}}])
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo y verifica", prior_context="")

    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break

    assert engine.pending_phase == "synthesis"
    assert engine.pending_tool_calls[0]["id"] == "call_s1"

    events2 = [e async for e in engine.resume({"call_s1": "verificado ok"})]

    content_text = "".join(p for k, p in events2 if k == "content")
    assert content_text == "respuesta final verificada"
    assert engine.pending_phase is None


async def test_forced_tool_choice_from_caller_not_propagated_internally(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine(
        tools=[{"type": "function", "function": {"name": "f"}}],
        tool_choice={"type": "function", "function": {"name": "f"}},
    )
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")

    async for _ in engine.run():
        pass

    assert fake_upstream.received[1]["tool_choice"] == "auto"
    assert len(fake_upstream.received) == 2


async def test_tool_round_limit_forces_final_text(fake_upstream, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "max_tool_rounds_per_phase", 2)

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "c1", "function": {"name": "f", "arguments": "{}"}}])
    fake_upstream.queue_stream(tool_calls=[{"id": "c2", "function": {"name": "f", "arguments": "{}"}}])
    fake_upstream.queue_stream(pieces=["forzado a texto"])

    engine = _engine(tools=[{"type": "function", "function": {"name": "f"}}])
    engine.goal_ctx = GoalContext(
        caller_system="", turn_instruction="intenta usar tools sin parar", prior_context=""
    )

    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break
    assert engine.tool_round_count == 1

    async for kind, _ in engine.resume({"c1": "r1"}):
        if kind == "tool_calls":
            break
    assert engine.tool_round_count == 2

    events3 = [e async for e in engine.resume({"c2": "r2"})]

    third_leaf_call = fake_upstream.received[3]
    assert not third_leaf_call.get("tools")
    assert not any(k == "tool_calls" for k, _ in events3)


async def test_caller_system_prompt_is_composed_not_replaced(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine()
    engine.goal_ctx = GoalContext(
        caller_system="Eres Codex, un agente de código con reglas X.",
        turn_instruction="arregla el bug",
        prior_context="",
    )

    async for _ in engine.run():
        pass

    decomposition_system_msg = fake_upstream.received[0]["messages"][0]["content"]
    # Fase 1 por defecto sin caller_system (solo clasifica): ver settings.
    assert "Eres Codex, un agente de código con reglas X." not in decomposition_system_msg
    assert "planificador de tareas" in decomposition_system_msg

    leaf_system_msg = fake_upstream.received[1]["messages"][0]["content"]
    assert "Eres Codex, un agente de código con reglas X." in leaf_system_msg


async def test_decomposition_includes_caller_system_when_flag_enabled(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "decomposition_include_caller_system", True)
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine()
    engine.goal_ctx = GoalContext(
        caller_system="Eres Codex, un agente de código con reglas X.",
        turn_instruction="arregla el bug",
        prior_context="",
    )

    async for _ in engine.run():
        pass

    decomposition_system_msg = fake_upstream.received[0]["messages"][0]["content"]
    assert "Eres Codex, un agente de código con reglas X." in decomposition_system_msg


async def test_decomposition_sees_tool_descriptions_as_text(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine(
        tools=[
            {
                "type": "function",
                "function": {"name": "get_weather", "description": "Devuelve el clima de una ciudad"},
            }
        ]
    )
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="clima en Paris", prior_context="")

    async for _ in engine.run():
        pass

    decomposition_user_msg = fake_upstream.received[0]["messages"][1]["content"]
    assert "get_weather" in decomposition_user_msg
    assert "Devuelve el clima de una ciudad" in decomposition_user_msg
    # la Fase 1 sigue sin recibir tools funcionales (json_mode + tools es frágil)
    assert "tools" not in fake_upstream.received[0]


async def test_decomposition_without_tools_shows_placeholder(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")

    async for _ in engine.run():
        pass

    decomposition_user_msg = fake_upstream.received[0]["messages"][1]["content"]
    assert "ninguna herramienta disponible" in decomposition_user_msg


async def test_images_are_attached_to_every_phase(fake_upstream):
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}}
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine()
    engine.goal_ctx = GoalContext(
        caller_system="",
        turn_instruction="describe la imagen",
        prior_context="",
        image_parts=[image_part],
    )

    async for _ in engine.run():
        pass

    # Hoja única: descomposición + ejecución (la síntesis se omite, fast-path).
    assert len(fake_upstream.received) == 2
    for i in range(2):
        user_content = fake_upstream.received[i]["messages"][1]["content"]
        assert isinstance(user_content, list)
        assert image_part in user_content


async def test_multi_leaf_assembles_deterministically_without_synthesis(fake_upstream):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": [], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(pieces=["resultado uno"])
    fake_upstream.queue_stream(pieces=["resultado dos"])
    # Etapa 4: un veredicto de verificación por hoja (en paralelo).
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz dos cosas", prior_context="")

    events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "## tarea uno\n\nresultado uno\n\n## tarea dos\n\nresultado dos"
    # Etapa 2: 1 planner + 2 hojas, sin síntesis. Etapa 4: +2 verificaciones.
    assert len(fake_upstream.received) == 5


async def test_dag_dependent_leaf_only_sees_dependency_results(fake_upstream):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": ["n1"], "acceptance": "hecha"}, {"id": "n3", "title": "tarea tres", "depends_on": [], "acceptance": "hecha"}]}'
    )
    # Nivel 1 (paralelo): n1 y n3 (+2 verificaciones). Nivel 2: n2 (+1).
    fake_upstream.queue_stream(pieces=["resultado uno"])
    fake_upstream.queue_stream(pieces=["resultado tres"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_stream(pieces=["resultado dos"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz tres cosas", prior_context="")

    events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert "## tarea uno\n\nresultado uno" in content_text
    assert "## tarea dos\n\nresultado dos" in content_text
    assert "## tarea tres\n\nresultado tres" in content_text

    # La hoja n2 recibe solo el resultado de su dependencia n1, no el de la
    # independiente n3. received: planner, n1, n3, verify, verify, n2(stream).
    n2_user_msg = fake_upstream.received[5]["messages"][1]["content"]
    trabajo_previo = n2_user_msg.split("<trabajo_previo>")[1].split("</trabajo_previo>")[0]
    assert "resultado uno" in trabajo_previo
    assert "resultado tres" not in trabajo_previo


async def test_parse_dag_fallbacks_and_cycle_levels():
    from app.engine import TaskNode, _dag_levels, _parse_dag

    # JSON irreconocible -> un solo nodo atómico con la tarea original.
    nodes = _parse_dag("no es json", fallback_task="haz algo")
    assert len(nodes) == 1 and nodes[0].description == "haz algo" and nodes[0].is_atomic

    # Formato viejo atomic/subtasks -> cadena secuencial tolerada.
    nodes = _parse_dag('{"atomic": false, "subtasks": ["a", "b"]}', fallback_task="x")
    assert [n.description for n in nodes] == ["a", "b"]
    assert nodes[1].depends_on == [nodes[0].node_id]

    # Ciclo del planner: no bloquea — el resto queda en un último nivel.
    a = TaskNode(description="a", depth=1, is_atomic=True, node_id="n1", depends_on=["n2"])
    b = TaskNode(description="b", depth=1, is_atomic=True, node_id="n2", depends_on=["n1"])
    levels = _dag_levels([a, b])
    assert [n.description for level in levels for n in level] == ["a", "b"]


async def test_dag_planner_builds_nodes_with_dependencies(fake_upstream):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": ["n1"], "acceptance": "verificada"}]}'
    )

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz dos cosas", prior_context="")

    events = [e async for e in engine.build_task_tree()]
    reasoning_text = "".join(p for k, p in events if k == "reasoning")

    assert reasoning_text.index("tarea uno") < reasoning_text.index("tarea dos")
    assert [c.description for c in engine.root.children] == ["tarea uno", "tarea dos"]
    assert [c.node_id for c in engine.root.children] == ["n1", "n2"]
    assert engine.root.children[1].depends_on == ["n1"]
    assert engine.root.children[1].acceptance == "verificada"
    assert all(c.is_atomic for c in engine.root.children)
    # Etapa 2: una sola llamada al planner (sin recursión por nodo).
    assert len(fake_upstream.received) == 1


async def test_run_logs_phase_timing(fake_upstream, caplog):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="sys del caller", turn_instruction="haz algo", prior_context="")

    with caplog.at_level(logging.INFO, logger="atomic.engine"):
        async for _ in engine.run():
            pass

    assert "fase1_decomposition depth=0 duration_ms=" in caplog.text
    assert "caller_system_chars=14" in caplog.text
    assert "stream_phase label=leaf:n1 duration_ms=" in caplog.text
    assert "ttft_ms=" in caplog.text


def _request_text(request) -> str:
    parts = []
    for m in request["messages"]:
        content = m.get("content")
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


async def test_parallel_leaves_with_tools_pause_combined_and_resume_per_node(fake_upstream):
    # Nivel 1 con dos hojas independientes y tools: ambas piden herramientas
    # y el turno pausa con UN solo tool_calls combinado.
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": [], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(tool_calls=[{"id": "call_a", "function": {"name": "f", "arguments": "{}"}}])
    fake_upstream.queue_stream(tool_calls=[{"id": "call_b", "function": {"name": "f", "arguments": "{}"}}])

    engine = _engine(tools=[{"type": "function", "function": {"name": "f"}}])
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz dos cosas con tools", prior_context="")

    tool_calls_seen = None
    async for kind, payload in engine.run():
        if kind == "tool_calls":
            tool_calls_seen = payload
            break

    assert tool_calls_seen is not None
    assert {tc["id"] for tc in tool_calls_seen} == {"call_a", "call_b"}
    # Cada nodo quedó pausado con SU propia tool call (etapa 3).
    leaf_call = {}
    for leaf in engine.leaves:
        state = engine.node_states[leaf.node_id]
        assert state.status == "paused" and len(state.pending_tool_calls) == 1
        leaf_call[leaf.description] = state.pending_tool_calls[0]["id"]
    assert set(leaf_call.values()) == {"call_a", "call_b"}

    fake_upstream.queue_stream(pieces=["final de una"])
    fake_upstream.queue_stream(pieces=["final de otra"])
    # Etapa 4: verificaciones de las hojas reanudadas al completar.
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    events = [e async for e in engine.resume({"call_a": "salida-a", "call_b": "salida-b"})]

    content_text = "".join(p for k, p in events if k == "content")
    assert "## tarea uno" in content_text and "## tarea dos" in content_text
    assert "final de una" in content_text and "final de otra" in content_text

    # En el resume, la request de cada hoja lleva SOLO el resultado de su
    # propia tool call, sin contaminación cruzada. Las verificaciones de
    # la etapa 4 pueden intercalar completions entre los streams del
    # resume en received, así que se filtran solo los streams: los dos
    # últimos son los resumes.
    resume_requests = [r for r in fake_upstream.received if r.get("stream")][-2:]
    assert len(resume_requests) == 2
    for request in resume_requests:
        text = _request_text(request)
        tool_outputs = [
            m["content"] for m in request["messages"] if m.get("role") == "tool"
        ]
        assert len(tool_outputs) == 1
        if "tarea uno" in text:
            assert tool_outputs[0] == f"salida-{leaf_call['tarea uno'][-1]}"
        else:
            assert "tarea dos" in text
            assert tool_outputs[0] == f"salida-{leaf_call['tarea dos'][-1]}"


async def test_partial_batch_resume_only_paused_leaf_then_dependent_runs(fake_upstream):
    # En un nivel, una hoja termina sin tools y otra pausa: el resume no
    # reejecuta la terminada, y la dependiente de la pausada corre después
    # viendo solo su resultado.
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}, {"id": "n2", "title": "tarea dos", "depends_on": [], "acceptance": "hecha"}, {"id": "n3", "title": "tarea tres", "depends_on": ["n2"], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(pieces=["resultado directo"])
    fake_upstream.queue_stream(tool_calls=[{"id": "call_x", "function": {"name": "f", "arguments": "{}"}}])
    # Etapa 4: la hoja que termina en el lote se verifica (la pausada no).
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    engine = _engine(tools=[{"type": "function", "function": {"name": "f"}}])
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz tres cosas", prior_context="")

    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break

    done_leaves = [leaf for leaf in engine.leaves if leaf.result is not None]
    paused = [s for s in engine.node_states.values() if s.pending_tool_calls]
    assert len(done_leaves) == 1 and len(paused) == 1
    done_title = done_leaves[0].description

    fake_upstream.queue_stream(pieces=["resultado tras tool"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')
    fake_upstream.queue_stream(pieces=["resultado dependiente"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    events = [e async for e in engine.resume({"call_x": "dato"})]
    content_text = "".join(p for k, p in events if k == "content")
    assert "resultado directo" in content_text
    assert "resultado tras tool" in content_text
    assert "resultado dependiente" in content_text

    # planner + lote(2) + verificaciones(3: lote, resume y dependiente)
    # + resume(1) + dependiente(1): la hoja terminada no se reejecutó.
    assert len(fake_upstream.received) == 8
    done_executions = [
        r
        for r in fake_upstream.received
        if r.get("stream") and done_title in _request_text(r)
    ]
    assert len(done_executions) == 1

    # La dependiente vio el resultado final de su dependencia n2.
    dep_request = next(
        r for r in fake_upstream.received if "tarea tres" in _request_text(r)
    )
    dep_text = _request_text(dep_request)
    expected_n2_result = engine.leaves[1].result
    assert expected_n2_result in dep_text


async def test_resume_migrates_legacy_pending_to_node_state(fake_upstream):
    # Sesión guardada antes de la etapa 3: solo pending_* global. Al
    # reanudar, el engine lo migra a NodeState sin redecomponer.
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}])

    engine = _engine(tools=[{"type": "function", "function": {"name": "f"}}])
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="usa tools", prior_context="")

    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break
    assert engine.pending_phase == "leaf"

    engine.node_states = {}  # simula la sesión legada restaurada

    fake_upstream.queue_stream(pieces=["listo migrado"])
    events = [e async for e in engine.resume({"call_1": "salida"})]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "listo migrado"
    tool_ids = [
        m.get("tool_call_id")
        for m in fake_upstream.received[2]["messages"]
        if m.get("role") == "tool"
    ]
    assert tool_ids == ["call_1"]


async def test_node_failing_verify_is_repaired(fake_upstream, caplog):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "saluda con un codigo", "depends_on": [], "acceptance": "La respuesta incluye el codigo HOLA123"}]}'
    )
    fake_upstream.queue_stream(pieces=["hola sin ningun codigo"])
    fake_upstream.queue_completion(content='{"ok": false, "reason": "falta el codigo HOLA123"}')
    fake_upstream.queue_stream(pieces=["¡HOLA123! listo"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "ya incluye el codigo"}')

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="saluda con codigo", prior_context="")

    with caplog.at_level(logging.INFO, logger="atomic.engine"):
        events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "¡HOLA123! listo"
    # planner + hoja + verificador + reparo + verificador.
    assert len(fake_upstream.received) == 5
    repair_user = fake_upstream.received[3]["messages"][1]["content"]
    assert "reparo" in repair_user and "falta el codigo HOLA123" in repair_user
    assert "node_verify node=n1 ok=false" in caplog.text
    assert "node_repair node=n1 attempt=1" in caplog.text
    assert "node_done node=n1 duration_ms=" in caplog.text and "verify=repaired repairs=1" in caplog.text


async def test_node_verify_exhausts_repairs_keeps_best_effort(fake_upstream, caplog):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "saluda con un codigo", "depends_on": [], "acceptance": "La respuesta incluye el codigo HOLA123"}]}'
    )
    fake_upstream.queue_stream(pieces=["intento uno"])
    fake_upstream.queue_completion(content='{"ok": false, "reason": "falta el codigo"}')
    fake_upstream.queue_stream(pieces=["intento dos"])
    fake_upstream.queue_completion(content='{"ok": false, "reason": "sigue faltando"}')

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="saluda con codigo", prior_context="")

    with caplog.at_level(logging.INFO, logger="atomic.engine"):
        events = [e async for e in engine.run()]

    # Sin más reparos disponibles: queda el último intento, sin excepción.
    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "intento dos"
    assert "node_done node=n1" in caplog.text and "verify=fail repairs=1" in caplog.text


async def test_verifier_garbage_output_passes_result_through(fake_upstream):
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea simple", "depends_on": [], "acceptance": "hecha correctamente"}]}'
    )
    fake_upstream.queue_stream(pieces=["resultado valido"])
    fake_upstream.queue_completion(content="esto no es json en absoluto")

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")

    events = [e async for e in engine.run()]

    # Verificador roto -> resultado pasa tal cual, sin reparo.
    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "resultado valido"
    assert len(fake_upstream.received) == 3


async def test_verify_disabled_and_no_acceptance_skip_verifier(fake_upstream, monkeypatch):
    # Sin acceptance: no hay verificación aunque verify_nodes esté activo.
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea simple", "depends_on": []}]}'
    )
    fake_upstream.queue_stream(pieces=["uno"])
    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")
    async for _ in engine.run():
        pass
    assert len(fake_upstream.received) == 2

    # Con acceptance pero VERIFY_NODES=false: tampoco se verifica.
    monkeypatch.setattr(settings, "verify_nodes", False)
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea simple", "depends_on": [], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(pieces=["dos"])
    engine2 = _engine()
    engine2.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")
    events = [e async for e in engine2.run()]
    assert "".join(p for k, p in events if k == "content") == "dos"
    assert len(fake_upstream.received) == 4


async def test_single_leaf_needs_tool_marker_falls_back_to_synthesis(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["[[NECESITA_HERRAMIENTA: leer el archivo x]]"])
    fake_upstream.queue_stream(pieces=["respuesta final honesta"])

    engine = _engine()
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="lee el archivo x", prior_context="")

    events = [e async for e in engine.run()]

    # Con la marca presente no hay fast-path: la síntesis decide qué hacer.
    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "respuesta final honesta"
    assert len(fake_upstream.received) == 3
