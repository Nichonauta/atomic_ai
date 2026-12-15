from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from . import prompts
from .config import settings
from .content import build_multimodal_content
from .upstream import UpstreamClient

logger = logging.getLogger("atomic.engine")

Event = tuple[str, Any]  # ("reasoning" | "content", text) | ("tool_calls", list[dict])
Phase = Literal["leaf", "synthesis"]


def _merge_tool_call_delta(acc: dict[int, dict], deltas: list[dict]) -> None:
    for d in deltas:
        idx = d.get("index", 0)
        entry = acc.setdefault(
            idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if d.get("id"):
            entry["id"] = d["id"]
        if d.get("type"):
            entry["type"] = d["type"]
        fn = d.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]


@dataclass
class TaskNode:
    description: str
    depth: int
    children: list["TaskNode"] = field(default_factory=list)
    is_atomic: bool = False
    result: str | None = None
    # Etapa 2: en el pipeline decompose la raíz lleva como hijos los nodos
    # de un DAG plano (todos atómicos/ejecutables). node_id/depends_on/
    # acceptance vienen del planner; nodos viejos sin id se tratan como
    # secuenciales en orden de lista (compatibilidad de sesiones/resume).
    node_id: str = ""
    depends_on: list[str] = field(default_factory=list)
    acceptance: str = ""


@dataclass
class NodeState:
    """Estado de ejecución por nodo (etapa 3): la conversación de tool
    calls de UNA hoja, append-only entre rondas, para que hojas paralelas
    puedan pausar y reanudarse cada una con su propio historial sin
    compartir pending_conversation/pending_tool_calls globales."""

    node_id: str
    conversation: list[dict[str, Any]] = field(default_factory=list)
    pending_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_round_count: int = 0
    status: str = "pending"  # pending | paused | done


@dataclass
class GoalContext:
    """Resultado de separar una request entrante en sus partes con distinto
    rol: el system prompt del caller (autoridad real, no dato a clasificar),
    la instrucción del turno actual (lo único que se decompone), el contexto
    de turnos previos (fondo, nunca redecompuesto) y las partes de imagen
    encontradas en cualquier mensaje."""

    caller_system: str
    turn_instruction: str
    prior_context: str
    image_parts: list[dict[str, Any]] = field(default_factory=list)


def _extract_json_object(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _parse_dag(raw: str, fallback_task: str) -> list[TaskNode]:
    """Convierte la salida del planner en nodos atómicos del DAG.

    Acepta el formato {"nodes":[{"id","title","depends_on","acceptance"}]}
    y, por tolerancia, el formato viejo {"atomic","subtasks":[...]} (se
    convierte en cadena secuencial). Ante cualquier cosa irreconocible,
    devuelve un único nodo atómico con la tarea original: el pipeline
    nunca debe morir por un JSON del planner malformado.
    """
    parsed = _extract_json_object(raw)
    cap = max(1, settings.max_dag_nodes)

    raw_nodes = parsed.get("nodes")
    entries: list[dict[str, Any]] = []
    if isinstance(raw_nodes, list):
        for item in raw_nodes:
            if isinstance(item, dict):
                entries.append(item)
            elif isinstance(item, str) and item.strip():
                entries.append({"title": item})

    if not entries:
        subtasks = parsed.get("subtasks")
        if isinstance(subtasks, list):
            entries = [
                {"title": s, "_legacy_sequential": True}
                for s in subtasks
                if isinstance(s, str) and s.strip()
            ]

    if not entries:
        return [
            TaskNode(
                description=fallback_task,
                depth=1,
                is_atomic=True,
                node_id="n1",
            )
        ]

    entries = entries[:cap]
    nodes: list[TaskNode] = []
    seen_ids: set[str] = set()
    previous_id = ""
    for idx, entry in enumerate(entries):
        title = str(
            entry.get("title")
            or entry.get("description")
            or entry.get("task")
            or entry.get("name")
            or ""
        ).strip()
        if not title:
            continue
        node_id = str(entry.get("id") or entry.get("node_id") or "").strip()
        if not node_id or node_id in seen_ids:
            node_id = f"n{idx + 1}"
            suffix = 0
            while node_id in seen_ids:
                suffix += 1
                node_id = f"n{idx + 1}_{suffix}"
        seen_ids.add(node_id)

        if entry.get("_legacy_sequential"):
            depends_on = [previous_id] if previous_id else []
        else:
            raw_deps = (
                entry.get("depends_on")
                or entry.get("dependencies")
                or entry.get("deps")
                or entry.get("after")
                or []
            )
            depends_on = (
                [str(d).strip() for d in raw_deps if str(d).strip()]
                if isinstance(raw_deps, list)
                else [str(raw_deps).strip()]
                if str(raw_deps).strip()
                else []
            )
        acceptance = str(
            entry.get("acceptance") or entry.get("acceptance_criteria") or entry.get("criterio") or ""
        ).strip()
        nodes.append(
            TaskNode(
                description=title,
                depth=1,
                is_atomic=True,
                node_id=node_id,
                depends_on=depends_on,
                acceptance=acceptance,
            )
        )
        previous_id = node_id

    if not nodes:
        return [TaskNode(description=fallback_task, depth=1, is_atomic=True, node_id="n1")]

    valid_ids = {n.node_id for n in nodes}
    for node in nodes:
        deduped: list[str] = []
        for dep in node.depends_on:
            if dep in valid_ids and dep != node.node_id and dep not in deduped:
                deduped.append(dep)
        node.depends_on = deduped
    return nodes


def _dag_levels(nodes: list[TaskNode]) -> list[list[TaskNode]]:
    """Generaciones ejecutables del DAG (Kahn): cada nivel solo contiene
    nodos cuyas dependencias ya están en niveles anteriores. Si el planner
    emitió un ciclo, el resto se devuelve como un último nivel en orden de
    lista (las dependencias de ese nivel simplemente se ignoran al
    planificar, nunca bloquean el pipeline)."""
    by_id = {n.node_id: n for n in nodes if n.node_id}
    remaining = list(nodes)
    done_ids: set[str] = set()
    levels: list[list[TaskNode]] = []
    while remaining:
        ready = [
            n
            for n in remaining
            if all(dep in done_ids or dep not in by_id for dep in n.depends_on)
        ]
        if not ready:
            levels.append(remaining)
            break
        levels.append(ready)
        done_ids.update(n.node_id for n in ready if n.node_id)
        ready_obj_ids = {id(n) for n in ready}
        remaining = [n for n in remaining if id(n) not in ready_obj_ids]
    return [level for level in levels if level]


def _collect_atomic_leaves(node: TaskNode) -> list[TaskNode]:
    if node.is_atomic:
        return [node]
    leaves: list[TaskNode] = []
    for child in node.children:
        leaves.extend(_collect_atomic_leaves(child))
    return leaves


def _render_dag(root: TaskNode) -> list[str]:
    lines: list[str] = []
    for child in root.children:
        deps = f" (depende de: {', '.join(child.depends_on)})" if child.depends_on else ""
        lines.append(f"- [{child.node_id or '?'}] {child.description}{deps}")
    return lines


def _render_tree(node: TaskNode, depth: int = 0) -> list[str]:
    lines: list[str] = []
    for child in node.children:
        marker = " (atómica)" if child.is_atomic else ""
        lines.append("  " * depth + f"- {child.description}{marker}")
        lines.extend(_render_tree(child, depth + 1))
    return lines


class AtomicDecompositionEngine:
    def __init__(
        self,
        client: UpstreamClient,
        model: str,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
    ) -> None:
        self._client = client
        self._model = model
        self._tools = tools
        self._tool_choice = tool_choice

        # goal_ctx se asigna una vez por turno externo (ver app/main.py), antes
        # de llamar a run()/resume() — es invariante durante todo ese run, por
        # eso vive como atributo en vez de pasarse por parámetro a cada método.
        self.goal_ctx: GoalContext | None = None

        # Estado del árbol de tareas y de la ejecución, expuesto como atributos
        # públicos para que una sesión persistida pueda restaurarlo entre
        # peticiones HTTP distintas (ver app/session.py) sin rehacer trabajo ya
        # completado.
        self.root: TaskNode | None = None
        self.leaves: list[TaskNode] = []
        self.results: list[str] = []

        # Estado de pausa/reanudación, unificado entre hoja atómica y síntesis
        # final (ambas pueden disparar tool calls y ambas deben poder
        # reanudarse con el historial completo de rondas ya vistas).
        self.pending_phase: Optional[Phase] = None
        self.pending_leaf_index: Optional[int] = None
        self.pending_tool_calls: list[dict[str, Any]] = []
        self.pending_conversation: list[dict[str, Any]] = []
        self.tool_round_count: int = 0

        # Etapa 3: estado por nodo de hoja (session v2). Los campos
        # pending_* de arriba quedan como vista legada del primer nodo
        # pausado (o de la síntesis) para compatibilidad con sesiones y
        # tests previos; la fuente de verdad por hoja es este dict.
        self.node_states: dict[str, NodeState] = {}

    # ------------------------------------------------------------------
    # Helpers de composición de prompts
    # ------------------------------------------------------------------

    def _compose_system(self, phase_prompt: str) -> str:
        """Antepone el system prompt real del caller (si lo hay) como una capa
        de autoridad sobre el prompt interno de esta fase, en vez de
        sustituirlo — así el caller (p. ej. un agente de código con sus
        propias convenciones) no pierde el control de cómo debe comportarse
        el modelo en cada llamada interna del proxy."""
        caller_system = self.goal_ctx.caller_system if self.goal_ctx else ""
        if not caller_system:
            return phase_prompt
        preamble = prompts.CALLER_SYSTEM_PREAMBLE.format(caller_system=caller_system)
        return f"{preamble}\n\n{phase_prompt}"

    def _decomposition_system(self) -> str:
        """System de la Fase 1 (solo clasifica, no ejecuta).

        Por defecto NO incluye el caller_system completo del cliente
        (settings.decomposition_include_caller_system=False): en OpenCode
        son ~23,5k caracteres repetidos en cada clasificación del árbol.
        Se puede religar vía .env sin tocar código. Las fases de ejecución
        (hojas) y síntesis sí usan _compose_system sin cambios.
        """
        if settings.decomposition_include_caller_system:
            return self._compose_system(prompts.DAG_SYSTEM_PROMPT)
        return prompts.DAG_SYSTEM_PROMPT

    def _build_user_content(self, text: str) -> str | list[dict[str, Any]]:
        image_parts = self.goal_ctx.image_parts if self.goal_ctx else []
        return build_multimodal_content(text, image_parts)

    def _tools_summary(self) -> str:
        """Descripción textual (no funcional) de las tools disponibles, para
        que la Fase 1 sepa que existen sin recibirlas como tools reales —así
        evita el defecto de clasificar como "no atómica" cualquier tarea que
        dependa de un dato que una sola invocación de herramienta resolvería
        (ver <herramientas_y_atomicidad> en dag_system.md)."""
        if not self._tools:
            return "(ninguna herramienta disponible)"
        lines = []
        for tool in self._tools:
            fn = tool.get("function", {})
            name = fn.get("name", "?")
            description = fn.get("description", "")
            lines.append(f"- {name}: {description}" if description else f"- {name}")
        return "\n".join(lines)

    def _normalize_tool_choice(self) -> tuple[list[dict[str, Any]] | None, Any]:
        """Política única de tools/tool_choice para todas las llamadas
        internas del motor: si el caller no dio tools (o las desactivó con
        "none"), no se ofrecen; si las dio, siempre se ofrecen en modo "auto"
        para las llamadas internas — nunca se fuerza aquí un tool_choice
        específico que el caller haya pedido para su propia respuesta final
        (forzar una función concreta en cada tarea atómica interna no tiene
        sentido semántico)."""
        if not self._tools or self._tool_choice == "none":
            return None, None
        return self._tools, "auto"

    def _enter_pending(self, phase: Phase, leaf_index: Optional[int], payload: dict[str, Any]) -> None:
        self.tool_round_count += 1
        self.pending_conversation.append(
            {"role": "assistant", "content": payload["content"], "tool_calls": payload["tool_calls"]}
        )
        self.pending_tool_calls = payload["tool_calls"]
        self.pending_phase = phase
        self.pending_leaf_index = leaf_index

    def _clear_pending(self) -> None:
        self.pending_phase = None
        self.pending_conversation = []
        self.pending_tool_calls = []
        self.pending_leaf_index = None
        self.tool_round_count = 0

    def _node_key(self, leaf: TaskNode) -> str:
        return leaf.node_id or str(self._leaf_index(leaf))

    def _node_state(self, leaf: TaskNode) -> NodeState:
        key = self._node_key(leaf)
        state = self.node_states.get(key)
        if state is None:
            state = NodeState(node_id=key)
            self.node_states[key] = state
        return state

    def _sync_legacy_pending(self) -> None:
        """Refleja en los campos pending_* legados el primer nodo pausado
        (en orden del planner) — si la síntesis está pausada, no toca nada:
        ahí los campos legados son la fuente de verdad."""
        if self.pending_phase == "synthesis":
            return
        for leaf in self.leaves:
            state = self.node_states.get(self._node_key(leaf))
            if state is not None and state.pending_tool_calls:
                self.pending_phase = "leaf"
                self.pending_leaf_index = self._leaf_index(leaf)
                self.pending_tool_calls = state.pending_tool_calls
                self.pending_conversation = state.conversation
                self.tool_round_count = state.tool_round_count
                return
        self.pending_phase = None
        self.pending_leaf_index = None
        self.pending_tool_calls = []
        self.pending_conversation = []
        self.tool_round_count = 0

    def _migrate_legacy_pending(self) -> None:
        """Sesiones guardadas antes de la etapa 3 traen solo pending_*
        global (una hoja): lo convierte en el NodeState de esa hoja para
        que el resume por nodo funcione sin redecomponer."""
        if self.node_states:
            return
        if self.pending_phase == "leaf" and self.pending_leaf_index is not None:
            if 0 <= self.pending_leaf_index < len(self.leaves):
                leaf = self.leaves[self.pending_leaf_index]
                key = self._node_key(leaf)
                self.node_states[key] = NodeState(
                    node_id=key,
                    conversation=list(self.pending_conversation),
                    pending_tool_calls=list(self.pending_tool_calls),
                    tool_round_count=self.tool_round_count,
                    status="paused",
                )

    def _dispatch_tool_outputs(self, tool_outputs: dict[str, str]) -> None:
        """Agrega a la conversación de CADA nodo pausado los resultados de
        sus propias tool calls (por id) y libera su pending."""
        for leaf in self.leaves:
            state = self.node_states.get(self._node_key(leaf))
            if state is None or not state.pending_tool_calls:
                continue
            for tc in state.pending_tool_calls:
                tc_id = tc.get("id")
                if tc_id in tool_outputs:
                    state.conversation.append(
                        {"role": "tool", "tool_call_id": tc_id, "content": tool_outputs[tc_id]}
                    )
            state.pending_tool_calls = []
            state.status = "pending"
        self._sync_legacy_pending()

    # ------------------------------------------------------------------
    # Fase 1: descomposición
    # ------------------------------------------------------------------

    async def _plan_dag(self, node: TaskNode) -> AsyncIterator[Event]:
        """Fase 1 (etapa 2): UNA llamada al planner que emite el DAG plano
        completo (nodos atómicos + dependencias + acceptance), en vez de la
        recursión de árbol anterior (una clasificación por nodo). El planner
        nunca recibe tools funcionales (json_object + tool-calling es
        frágil); sí recibe su descripción como texto (_tools_summary)."""
        yield ("reasoning", "Pensando en las subtareas iniciales.\n\n")

        system = self._decomposition_system()
        user_text = prompts.DAG_USER_PROMPT.format(
            goal=self.goal_ctx.turn_instruction,
            prior_context=self.goal_ctx.prior_context or "(sin contexto previo)",
            tools=self._tools_summary(),
            task=node.description,
        )
        # La Fase 1 nunca recibe tools *funcionales* (no puede invocarlas): mezclar
        # response_format=json_object con tool-calling es frágil entre proveedores
        # distintos. Pero SÍ recibe su descripción como texto (_tools_summary), para
        # que sepa que existen y no fragmente en pasos una tarea que una sola
        # invocación de herramienta resolvería en Fase 2.
        async def _classify() -> str:
            return await self._client.complete(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": self._build_user_content(user_text)},
                ],
                model=self._model,
                json_mode=True,
                max_tokens=settings.decomposition_max_tokens,
                reasoning_effort=settings.decomposition_reasoning_effort or None,
            )

        started = time.perf_counter()
        raw = await _classify()
        logger.info(
            "fase1_decomposition depth=%s duration_ms=%.0f system_chars=%d user_chars=%d "
            "caller_system_chars=%d raw_chars=%d",
            node.depth, (time.perf_counter() - started) * 1000,
            len(system), len(user_text),
            len(self.goal_ctx.caller_system) if self.goal_ctx else 0,
            len(raw),
        )

        dag_nodes = _parse_dag(raw, fallback_task=node.description)
        node.children = dag_nodes

        if len(dag_nodes) == 1:
            yield ("reasoning", "Es atómica, no se subdivide más.\n\n")
        else:
            dag_lines = "\n".join(
                f"- [{child.node_id}] {child.description}"
                + (f" (depende de: {', '.join(child.depends_on)})" if child.depends_on else "")
                for child in dag_nodes
            )
            yield ("reasoning", f"Subtareas (DAG):\n{dag_lines}\n\n")

    async def build_task_tree(self) -> AsyncIterator[Event]:
        """Compatibilidad: el 'árbol' de la etapa 2 es la raíz con el DAG
        plano como hijos (ver _plan_dag)."""
        assert self.goal_ctx is not None
        self.root = TaskNode(description=self.goal_ctx.turn_instruction, depth=0)
        async for event in self._plan_dag(self.root):
            yield event

    # ------------------------------------------------------------------
    # Motor de streaming compartido por hojas atómicas y síntesis
    # ------------------------------------------------------------------

    async def _run_phase(
        self,
        system: str,
        user_text: str,
        emit_kind: Literal["reasoning", "content"],
        extra_messages: list[dict[str, Any]] | None = None,
        label: str = "phase",
        tool_round_count: Optional[int] = None,
    ) -> AsyncIterator[Event]:
        """Ejecuta una sola ronda de streaming para la fase en curso (hoja
        atómica o síntesis). No sabe cuál de las dos es — solo construye
        mensajes, aplica la política de tools/tool_choice y el límite de
        rondas, y emite ("_tool_calls_pending", {content, tool_calls}) o
        ("_phase_done", texto). La orquestación de qué hacer con eso (guardar
        resultado de hoja, marcar pendiente, seguir con la siguiente hoja...)
        la hacen _execute_from/resume_phase/synthesize_final."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": self._build_user_content(user_text)},
        ]
        if extra_messages:
            messages.extend(extra_messages)

        phase_tools, phase_tool_choice = self._normalize_tool_choice()
        # Etapa 3: hojas paralelas pasan su propio round count; la síntesis
        # (y callers legados) usan el global cuando no se pasa ninguno.
        effective_rounds = self.tool_round_count if tool_round_count is None else tool_round_count
        if phase_tools and effective_rounds >= settings.max_tool_rounds_per_phase:
            phase_tools, phase_tool_choice = None, None
            yield (
                emit_kind,
                "\n\n[límite de rondas de herramientas alcanzado, respondo con lo que hay disponible]\n\n",
            )

        result_parts: list[str] = []
        tool_call_acc: dict[int, dict] = {}
        started = time.perf_counter()
        ttft_ms: Optional[float] = None
        chunk_count = 0
        async for chunk in self._client.stream_raw(
            messages, model=self._model, tools=phase_tools, tool_choice=phase_tool_choice
        ):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - started) * 1000
            chunk_count += 1
            delta = chunk["delta"]
            piece = delta.get("content")
            if piece:
                result_parts.append(piece)
                yield (emit_kind, piece)
            if delta.get("tool_calls"):
                _merge_tool_call_delta(tool_call_acc, delta["tool_calls"])

        result_text = "".join(result_parts)
        logger.info(
            "stream_phase label=%s duration_ms=%.0f ttft_ms=%s chunks=%d output_chars=%d tool_calls=%d",
            label, (time.perf_counter() - started) * 1000,
            f"{ttft_ms:.0f}" if ttft_ms is not None else None,
            chunk_count, len(result_text), len(tool_call_acc),
        )

        if tool_call_acc:
            tool_calls = [tool_call_acc[i] for i in sorted(tool_call_acc)]
            if emit_kind == "reasoning":
                yield (
                    "reasoning",
                    "\n\nSe requiere usar una herramienta antes de continuar; interrumpo el resto del proceso.\n\n",
                )
            yield ("_tool_calls_pending", {"content": result_text or None, "tool_calls": tool_calls})
            return

        if emit_kind == "reasoning":
            yield ("reasoning", "\n\n")
        yield ("_phase_done", result_text)

    # ------------------------------------------------------------------
    # Fase 2: ejecución de hojas atómicas
    # ------------------------------------------------------------------

    def _leaf_phase_inputs(self, leaf: TaskNode) -> tuple[str, str]:
        assert self.goal_ctx is not None
        system = self._compose_system(prompts.EXECUTE_ATOMIC_SYSTEM_PROMPT)
        if leaf.node_id and self.root is not None:
            # DAG (etapa 2): el contexto es SOLO el resultado de las
            # dependencias declaradas de este nodo — no el de todas las
            # hojas anteriores, como antes.
            by_id = {n.node_id: n for n in self.root.children if n.node_id}
            parts = [
                f"- {by_id[dep_id].description}:\n{by_id[dep_id].result}"
                for dep_id in leaf.depends_on
                if dep_id in by_id and by_id[dep_id].result is not None
            ]
            context = "\n".join(parts) if parts else "(ninguno todavía)"
        else:
            context = "\n".join(self.results) if self.results else "(ninguno todavía)"
        task_text = leaf.description
        if leaf.acceptance:
            task_text += f"\n\nCriterio de aceptación: {leaf.acceptance}"
        user_text = prompts.EXECUTE_ATOMIC_USER_PROMPT.format(
            goal=self.goal_ctx.turn_instruction,
            prior_context=self.goal_ctx.prior_context or "(sin contexto previo)",
            context=context,
            task=task_text,
        )
        return system, user_text

    def _leaf_index(self, leaf: TaskNode) -> int:
        for i, candidate in enumerate(self.leaves):
            if candidate is leaf:
                return i
        return 0

    def _sync_results(self) -> None:
        """self.results en orden del planner, solo con nodos ya terminados
        (lo consume el fallback de síntesis y la persistencia de sesión)."""
        self.results = [
            f"- {leaf.description}:\n{leaf.result}"
            for leaf in self.leaves
            if leaf.result is not None
        ]

    async def _execute_one_leaf(self, leaf: TaskNode) -> AsyncIterator[Event]:
        """Ejecuta una hoja en streaming. Si pide tools, emite el evento
        interno ("_leaf_paused", tool_calls) — el caller decide si lo
        convierte en ("tool_calls", ...) hacia afuera (y pausa) o no."""
        index = self._leaf_index(leaf)
        total = len(self.leaves)
        label = leaf.description if leaf.depth > 0 else "la solicitud"
        yield ("reasoning", f"Tarea atómica {index + 1}/{total}: {label}\n\n")

        system, user_text = self._leaf_phase_inputs(leaf)
        state = self._node_state(leaf)
        state.conversation = []
        state.pending_tool_calls = []
        state.tool_round_count = 0
        state.status = "pending"

        async for kind, payload in self._run_phase(
            system,
            user_text,
            "reasoning",
            label=f"leaf:{leaf.node_id or index}",
            tool_round_count=state.tool_round_count,
        ):
            if kind == "_tool_calls_pending":
                state.tool_round_count += 1
                state.conversation.append(
                    {"role": "assistant", "content": payload["content"], "tool_calls": payload["tool_calls"]}
                )
                state.pending_tool_calls = payload["tool_calls"]
                state.status = "paused"
                self._sync_legacy_pending()
                yield ("_leaf_paused", payload["tool_calls"])
                return
            if kind == "_phase_done":
                leaf.result = payload
                state.status = "done"
                state.conversation = []
                state.pending_tool_calls = []
                state.tool_round_count = 0
                self._sync_results()
                self._sync_legacy_pending()
                continue
            yield (kind, payload)

    async def _execute_from(self, start_index: int) -> AsyncIterator[Event]:
        """Secuencial en orden del planner, desde un índice (lo usa el
        resume tras tool calls). Saltea nodos ya terminados."""
        for i in range(start_index, len(self.leaves)):
            leaf = self.leaves[i]
            if leaf.result is not None:
                continue
            async for kind, payload in self._execute_one_leaf(leaf):
                if kind == "_leaf_paused":
                    yield ("tool_calls", payload)
                    return
                yield (kind, payload)

    async def _run_attempt(
        self,
        system: str,
        user_text: str,
        *,
        extra_messages: list[dict[str, Any]] | None,
        label: str,
        tool_round_count: int,
    ) -> tuple[list[Event], Optional[str], Optional[dict[str, Any]]]:
        """Una tentativa de hoja bufferizada: (eventos, resultado, pending)."""
        events: list[Event] = []
        result_text: Optional[str] = None
        pending: Optional[dict[str, Any]] = None
        async for kind, payload in self._run_phase(
            system,
            user_text,
            "reasoning",
            label=label,
            extra_messages=extra_messages,
            tool_round_count=tool_round_count,
        ):
            if kind == "_phase_done":
                result_text = payload
            elif kind == "_tool_calls_pending":
                pending = payload
            else:
                events.append((kind, payload))
        return events, result_text, pending

    async def _verify_node(self, leaf: TaskNode, result: str) -> tuple[Optional[bool], str]:
        """Juez de la etapa 4: (ok, reason). ok=None ante cualquier falla
        del verificador (error upstream o JSON irreconocible) — el caller
        lo trata como aprobado: un verificador roto nunca bloquea el
        pipeline ni pierde un resultado ya producido."""
        try:
            raw = await self._client.complete(
                [
                    {"role": "system", "content": prompts.VERIFY_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": prompts.VERIFY_USER_PROMPT.format(
                            task=leaf.description,
                            acceptance=leaf.acceptance,
                            result=result,
                        ),
                    },
                ],
                model=self._model,
                json_mode=True,
                max_tokens=settings.verifier_max_tokens,
                reasoning_effort=settings.decomposition_reasoning_effort or None,
            )
        except Exception:  # noqa: BLE001 - el verificador nunca debe tumbar el turno
            logger.exception("node_verify_error node=%s", self._node_key(leaf))
            return None, ""
        parsed = _extract_json_object(raw)
        ok_raw = parsed.get("ok")
        reason = str(parsed.get("reason") or "").strip()
        if isinstance(ok_raw, bool):
            return ok_raw, reason
        if isinstance(ok_raw, str):
            normalized = ok_raw.strip().lower()
            if normalized in ("true", "yes", "ok", "pass", "cumple"):
                return True, reason
            if normalized in ("false", "no", "fail", "no cumple"):
                return False, reason
        return None, reason

    async def _execute_leaf_batch(self, batch: list[TaskNode]) -> AsyncIterator[Event]:
        """Ejecuta un nivel del DAG en paralelo, CON o SIN tools (etapa 3):
        cada hoja corre con su propio NodeState, así varias pueden pausar
        por tool calls en el mismo turno. Al cerrar el nivel:

        - las hojas que terminaron guardan su resultado;
        - las que pidieron tools quedan "paused" en su NodeState;
        - si alguna pausó, se emite UN evento ("tool_calls", [...]) con
          las llamadas de todas las hojas pausadas del nivel, en orden
          del planner — el cliente las ejecuta y devuelve los resultados
          juntos en la próxima request, y el resume los despacha por id.

        Los eventos se bufferizan por nodo y se emiten en el orden del
        planner, para salida determinista aunque el upstream responda
        desordenado. Una hoja reanudada entra a este mismo camino: su
        collect corre _run_phase con la conversación acumulada de su
        NodeState como extra_messages."""
        semaphore = asyncio.Semaphore(max(1, settings.max_leaf_concurrency))

        async def collect(leaf: TaskNode):
            async with semaphore:
                started = time.perf_counter()
                state = self._node_state(leaf)
                system, user_text = self._leaf_phase_inputs(leaf)
                label = f"leaf:{leaf.node_id or self._leaf_index(leaf)}"
                events, result_text, pending = await self._run_attempt(
                    system,
                    user_text,
                    extra_messages=list(state.conversation) or None,
                    label=label,
                    tool_round_count=state.tool_round_count,
                )

                # Etapa 4: verificar contra el acceptance y reparar SOLO
                # este nodo si no cumple. Se salta sin acceptance, con
                # verify_nodes off, o si el resultado ya va al fallback de
                # síntesis (vacío / marca NECESITA_HERRAMIENTA: ahí manda
                # la síntesis, no el reparo).
                verify_status = "skipped"
                repairs = 0
                pending_prefix: list[dict[str, Any]] = []
                max_repairs = max(0, settings.max_node_repairs)
                while (
                    pending is None
                    and result_text
                    and settings.verify_nodes
                    and leaf.acceptance
                    and "[[NECESITA_HERRAMIENTA:" not in result_text
                ):
                    verify_started = time.perf_counter()
                    ok, reason = await self._verify_node(leaf, result_text)
                    verify_ms = (time.perf_counter() - verify_started) * 1000
                    if ok is None:
                        verify_status = "error"
                        logger.info(
                            "node_verify node=%s ok=error duration_ms=%.0f repairs=%d",
                            self._node_key(leaf), verify_ms, repairs,
                        )
                        break
                    logger.info(
                        "node_verify node=%s ok=%s duration_ms=%.0f reason_chars=%d repairs=%d",
                        self._node_key(leaf), str(ok).lower(), verify_ms, len(reason), repairs,
                    )
                    if ok:
                        verify_status = "repaired" if repairs else "pass"
                        break
                    if repairs >= max_repairs:
                        verify_status = "fail"
                        break
                    repairs += 1
                    verify_status = "fail"
                    logger.info(
                        "node_repair node=%s attempt=%d reason_chars=%d",
                        self._node_key(leaf), repairs, len(reason),
                    )
                    repair_user = (
                        user_text
                        + "\n\n<reparo>\nTu respuesta anterior para esta tarea no cumplió el "
                        + f"criterio de aceptación.\nCriterio: {leaf.acceptance}\n"
                        + f"Motivo de la verificación: {reason or '(sin motivo)'}"
                        + f"\nTu respuesta anterior:\n{result_text}\n"
                        + "Produce una versión corregida y completa de la respuesta para esta "
                        + "tarea, sin repetir el error señalado.\n</reparo>"
                    )
                    repair_events, repair_result, repair_pending = await self._run_attempt(
                        system,
                        repair_user,
                        extra_messages=None,
                        label=label,
                        tool_round_count=state.tool_round_count,
                    )
                    events.extend(repair_events)
                    if repair_pending is not None:
                        pending = repair_pending
                        result_text = None
                        # El resume recomputa el user original; el prefijo
                        # conserva el contexto del reparo en la conversación.
                        pending_prefix = [{"role": "user", "content": repair_user}]
                        break
                    result_text = repair_result

                duration_ms = (time.perf_counter() - started) * 1000
                return (
                    leaf,
                    events,
                    result_text,
                    pending,
                    pending_prefix,
                    verify_status,
                    repairs,
                    duration_ms,
                )

        gathered = await asyncio.gather(
            *(collect(leaf) for leaf in batch), return_exceptions=True
        )
        results = []
        for leaf, outcome in zip(batch, gathered):
            if isinstance(outcome, BaseException):
                raise outcome
            results.append(outcome)

        combined_tool_calls: list[dict[str, Any]] = []
        for (
            leaf,
            events,
            result_text,
            pending,
            pending_prefix,
            verify_status,
            repairs,
            duration_ms,
        ) in results:
            index = self._leaf_index(leaf)
            yield (
                "reasoning",
                f"Tarea atómica {index + 1}/{len(self.leaves)}: {leaf.description}\n\n",
            )
            for event in events:
                yield event
            state = self._node_state(leaf)
            if pending is not None:
                state.tool_round_count += 1
                state.conversation.extend(pending_prefix)
                state.conversation.append(
                    {
                        "role": "assistant",
                        "content": pending["content"],
                        "tool_calls": pending["tool_calls"],
                    }
                )
                state.pending_tool_calls = pending["tool_calls"]
                state.status = "paused"
                combined_tool_calls.extend(pending["tool_calls"])
                logger.info(
                    "dag_leaf_paused node=%s tool_calls=%d round=%d",
                    self._node_key(leaf),
                    len(pending["tool_calls"]),
                    state.tool_round_count,
                )
            elif result_text is not None:
                # Telemetría por nodo (etapa 4): duración total del nodo
                # (ejecución + verificación + reparos), veredicto y reparos.
                logger.info(
                    "node_done node=%s duration_ms=%.0f output_chars=%d verify=%s repairs=%d tool_rounds=%d",
                    self._node_key(leaf),
                    duration_ms,
                    len(result_text),
                    verify_status,
                    repairs,
                    state.tool_round_count,
                )
                leaf.result = result_text
                state.status = "done"
                state.conversation = []
                state.pending_tool_calls = []
                state.tool_round_count = 0
        self._sync_results()
        self._sync_legacy_pending()

        if combined_tool_calls:
            yield ("tool_calls", combined_tool_calls)

    async def _execute_dag(self) -> AsyncIterator[Event]:
        """Scheduler por niveles sobre self.leaves, para run fresco y para
        continuación tras un resume: saltea hojas ya terminadas, reanuda
        las pausadas desde su NodeState y ejecuta las frescas. Para en el
        primer nivel que pause por tools (emitiendo el tool_calls
        combinado de ese nivel); los niveles siguientes no arrancan."""
        for level in _dag_levels(self.leaves):
            batch = [leaf for leaf in level if leaf.result is None]
            if not batch:
                continue
            paused = False
            async for event in self._execute_leaf_batch(batch):
                if event[0] == "tool_calls":
                    paused = True
                yield event
            if paused:
                return

    async def execute_tree(self) -> AsyncIterator[Event]:
        """Arranque fresco (Fase 2): niveles del DAG en paralelo siempre;
        con tools, el primer nivel que pida herramientas pausa el run con
        el estado por nodo guardado (etapa 3)."""
        self.results = []
        self.node_states = {}
        self.leaves = _collect_atomic_leaves(self.root)
        total = len(self.leaves)
        yield ("reasoning", f"Fase 2 de 3. Implemento las {total} tareas atómicas.\n\n")
        async for event in self._execute_dag():
            yield event

    # ------------------------------------------------------------------
    # Reanudación unificada (hoja o síntesis) tras resultados de tool
    # ------------------------------------------------------------------

    async def resume_phase(self, tool_outputs: dict[str, str]) -> AsyncIterator[Event]:
        """Continúa lo que quedó pausado esperando resultados de tool.

        Etapa 3: si hay hojas pausadas, cada resultado se despacha a la
        conversación de SU nodo (append-only, sin perder rondas previas) y
        el scheduler del DAG sigue desde ahí — las hojas ya terminadas no
        se reejecutan, las pausadas se reanudan en paralelo con sus
        hermanas del nivel, y las dependientes solo arrancan cuando sus
        dependencias terminan. La síntesis pausada sigue el camino legado
        (pending_* global), porque es una sola fase."""
        assert self.pending_phase is not None or any(
            s.pending_tool_calls for s in self.node_states.values()
        )

        if self.pending_phase == "synthesis":
            for tc in self.pending_tool_calls:
                self.pending_conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "content": tool_outputs.get(tc.get("id"), ""),
                    }
                )
            system, user_text = self._synthesis_phase_inputs()
            async for kind, payload in self._run_phase(
                system,
                user_text,
                "content",
                extra_messages=list(self.pending_conversation),
                label="synthesis",
            ):
                if kind == "_tool_calls_pending":
                    self._enter_pending("synthesis", None, payload)
                    yield ("tool_calls", payload["tool_calls"])
                    return
                if kind == "_phase_done":
                    self._clear_pending()
                    continue
                yield (kind, payload)
            return

        self._migrate_legacy_pending()
        self._dispatch_tool_outputs(tool_outputs)
        async for event in self._execute_dag():
            yield event

    # ------------------------------------------------------------------
    # Fase 3: síntesis final
    # ------------------------------------------------------------------

    def _synthesis_phase_inputs(self) -> tuple[str, str]:
        assert self.goal_ctx is not None
        system = self._compose_system(prompts.SYNTHESIS_SYSTEM_PROMPT)
        context = "\n".join(self.results) if self.results else "(sin resultados)"
        user_text = prompts.SYNTHESIS_USER_PROMPT.format(
            goal=self.goal_ctx.turn_instruction,
            prior_context=self.goal_ctx.prior_context or "(sin contexto previo)",
            context=context,
        )
        return system, user_text

    async def synthesize_final(self) -> AsyncIterator[Event]:
        system, user_text = self._synthesis_phase_inputs()
        self.tool_round_count = 0
        self.pending_conversation = []

        async for kind, payload in self._run_phase(system, user_text, "content", label="synthesis"):
            if kind == "_tool_calls_pending":
                self._enter_pending("synthesis", None, payload)
                yield ("tool_calls", payload["tool_calls"])
                return
            if kind == "_phase_done":
                continue  # el texto final ya se emitió en streaming como "content"
            yield (kind, payload)

    # ------------------------------------------------------------------
    # Orquestación de alto nivel
    # ------------------------------------------------------------------

    def _needs_synthesis_fallback(self) -> bool:
        """La síntesis por LLM queda solo como fallback: algún resultado
        vacío o con la marca [[NECESITA_HERRAMIENTA:...]] — ahí assembled
        determinísticamente filtraría un marcador interno o un hueco,
        mientras que la síntesis puede invocar la herramienta faltante o
        explicitar el pendiente (el reparo por nodo dedicado es etapa 4)."""
        return any(
            not leaf.result or "[[NECESITA_HERRAMIENTA:" in leaf.result
            for leaf in self.leaves
        )

    def _assemble_deterministically(self) -> str:
        """Montaje final sin LLM (etapa 2): un nodo → su resultado tal cual;
        varios → secciones rotuladas en orden del planner. Reescribir con
        un modelo lo ya generado es latencia pura y pérdida de detalle."""
        if len(self.leaves) == 1:
            return self.leaves[0].result or ""
        return "\n\n".join(
            f"## {leaf.description}\n\n{leaf.result or ''}" for leaf in self.leaves
        )

    async def _finish(self) -> AsyncIterator[Event]:
        if not self._needs_synthesis_fallback():
            if len(self.leaves) == 1:
                yield (
                    "reasoning",
                    "Fase 3 de 3 omitida: una sola tarea atómica, uso su resultado directamente como respuesta final.\n",
                )
            else:
                yield (
                    "reasoning",
                    "Fase 3 de 3 omitida: ensamblo los resultados de forma determinística, sin llamada de síntesis.\n",
                )
            yield ("content", self._assemble_deterministically())
            return

        yield (
            "reasoning",
            "Fase 3 de 3. Listo, todas las tareas atómicas trabajadas correctamente, procedo a dar la respuesta final.\n",
        )
        async for event in self.synthesize_final():
            yield event

    async def run(self) -> AsyncIterator[Event]:
        yield ("reasoning", "Fase 1 de 3. Primero comienzo dividiendo la tarea en sus subtareas atómicas.\n\n")
        async for event in self.build_task_tree():
            yield event
        yield ("reasoning", "Listo, tenemos la lista completa del árbol de tareas hasta sus subtareas atómicas.\n\n")
        tree_lines = _render_dag(self.root)
        if tree_lines:
            yield ("reasoning", "\n".join(tree_lines) + "\n\n")

        tool_break = False
        async for event in self.execute_tree():
            if event[0] == "tool_calls":
                tool_break = True
            yield event
        if tool_break:
            return

        async for event in self._finish():
            yield event

    async def resume(self, tool_outputs: dict[str, str]) -> AsyncIterator[Event]:
        """Reanuda un run() previamente pausado por una tool call (en una hoja
        o en la síntesis), sin volver a descomponer el objetivo ni reejecutar
        trabajo ya resuelto."""
        resuming_phase = self.pending_phase
        tool_break = False
        async for event in self.resume_phase(tool_outputs):
            if event[0] == "tool_calls":
                tool_break = True
            yield event
        if tool_break:
            return

        if resuming_phase == "synthesis":
            return  # resume_phase ya completó la síntesis, no hay nada más

        async for event in self._finish():
            yield event
