from app.engine import GoalContext, NodeState, TaskNode
from app.session import SessionState, extract_tool_outputs, is_new_turn, is_valid_resume


def _base_session(**overrides) -> SessionState:
    defaults = dict(
        session_id="s1",
        checkpoint_hash="h1",
        checkpoint_len=2,
        goal_ctx=GoalContext(caller_system="", turn_instruction="haz algo", prior_context=""),
        model="test-model",
        tools=None,
        tool_choice=None,
        root=TaskNode(description="haz algo", depth=0, is_atomic=True),
        leaves=[],
        results=[],
    )
    defaults.update(overrides)
    return SessionState(**defaults)


def test_paused_in_leaf_is_valid_resume_when_tool_output_present():
    session = _base_session(
        pending_phase="leaf",
        pending_leaf_index=0,
        pending_tool_calls=[{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}],
    )
    messages = [{"role": "user"}, {"role": "user"}, {"role": "tool", "tool_call_id": "call_1", "content": "r"}]
    assert is_valid_resume(session, messages) is True
    assert is_new_turn(session, messages) is False


def test_paused_in_synthesis_is_valid_resume_when_tool_output_present():
    session = _base_session(
        pending_phase="synthesis",
        pending_leaf_index=None,
        pending_tool_calls=[{"id": "call_s1", "function": {"name": "verificar", "arguments": "{}"}}],
    )
    messages = [{"role": "user"}, {"role": "user"}, {"role": "tool", "tool_call_id": "call_s1", "content": "ok"}]
    assert is_valid_resume(session, messages) is True
    assert is_new_turn(session, messages) is False


def _tc(call_id):
    return {"id": call_id, "function": {"name": "f", "arguments": "{}"}}


def test_v2_paused_nodes_require_all_pending_outputs():
    # Dos hojas pausadas en paralelo (etapa 3): el resume solo es válido
    # cuando llegan los resultados de AMBAS tool calls pendientes.
    session = _base_session(
        pending_phase="leaf",
        pending_leaf_index=0,
        pending_tool_calls=[_tc("call_1")],
        node_states={
            "n1": NodeState(node_id="n1", pending_tool_calls=[_tc("call_1")], status="paused"),
            "n2": NodeState(node_id="n2", pending_tool_calls=[_tc("call_2")], status="paused"),
        },
    )
    both = [
        {"role": "user"}, {"role": "user"},
        {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
        {"role": "tool", "tool_call_id": "call_2", "content": "r2"},
    ]
    only_one = both[:3]
    assert is_valid_resume(session, both) is True
    assert is_valid_resume(session, only_one) is False
    assert is_new_turn(session, both) is False
    assert extract_tool_outputs(session, both) == {"call_1": "r1", "call_2": "r2"}


def test_v2_paused_nodes_without_legacy_pending_still_resume():
    # Defensivo: node_states pausados mandan aunque pending_phase legado
    # venga vacío (p. ej. vista legada ya limpiada en otra versión).
    session = _base_session(
        pending_phase=None,
        pending_tool_calls=[],
        node_states={
            "n1": NodeState(node_id="n1", pending_tool_calls=[_tc("call_1")], status="paused"),
        },
    )
    messages = [
        {"role": "user"}, {"role": "user"},
        {"role": "tool", "tool_call_id": "call_1", "content": "r"},
    ]
    assert is_valid_resume(session, messages) is True
    assert is_new_turn(session, messages) is False


def test_completed_session_without_new_messages_is_neither():
    session = _base_session(pending_phase=None, pending_tool_calls=[])
    messages = [{"role": "user"}, {"role": "user"}]  # == checkpoint_len, nada nuevo
    assert is_valid_resume(session, messages) is False
    assert is_new_turn(session, messages) is False


def test_completed_session_with_new_trailing_messages_is_new_turn():
    session = _base_session(pending_phase=None, pending_tool_calls=[])
    messages = [{"role": "user"}, {"role": "user"}, {"role": "user", "content": "otra cosa"}]
    assert is_valid_resume(session, messages) is False
    assert is_new_turn(session, messages) is True


def test_pending_leaf_but_missing_tool_output_is_not_valid_resume():
    session = _base_session(
        pending_phase="leaf",
        pending_leaf_index=0,
        pending_tool_calls=[{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}],
    )
    # hay mensajes nuevos pero ninguno resuelve la tool call pendiente
    messages = [{"role": "user"}, {"role": "user"}, {"role": "user", "content": "otra cosa"}]
    assert is_valid_resume(session, messages) is False
    assert is_new_turn(session, messages) is False  # sigue pendiente, no es "turno nuevo"
