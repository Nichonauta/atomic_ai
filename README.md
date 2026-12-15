# Atomic Decomposition Proxy

Proxy HTTP compatible con la API de OpenAI (`/v1/chat/completions`) que se coloca delante de un modelo LLM "upstream" (por defecto, DeepSeek) y, en vez de reenviar la conversación tal cual, **descompone cada instrucción en un árbol de subtareas atómicas, las resuelve una por una y luego sintetiza una respuesta final**.

La idea: modelos más pequeños o más baratos suelen fallar en tareas compuestas porque intentan resolverlo todo de un tirón. Este proxy fuerza un proceso de tres fases —planificar, ejecutar, sintetizar— para que cada paso sea lo bastante simple como para resolverse bien, manteniendo compatibilidad total con clientes que ya hablan el protocolo de OpenAI (incluye streaming SSE, `tool_calls`, contenido multimodal y `reasoning_content`).

## Video

<p align="center">
<b>1. Teoría</b> — cómo funciona el proceso de descomposición atómica, sin mostrar aún el script:<br><br>
<a href="https://www.youtube.com/watch?v=ruscNB4dLL4"><img src="https://img.youtube.com/vi/ruscNB4dLL4/hqdefault.jpg" alt="Teoría de la descomposición atómica"></a>
</p>

<p align="center">
<b>2. Demo</b> — el script en acción, probado en vivo:<br><br>
<a href="https://www.youtube.com/watch?v=OdK6iUHGamo"><img src="https://img.youtube.com/vi/OdK6iUHGamo/hqdefault.jpg" alt="Demo del script funcionando"></a>
</p>

## Cómo funciona

Cada turno del usuario pasa por tres fases, orquestadas por `AtomicDecompositionEngine` ([app/engine.py](app/engine.py)):

1. **Descomposición** — el modelo decide si la instrucción es atómica (resoluble en un solo paso) o si conviene dividirla en subtareas concretas y ordenadas. Se aplica recursivamente hasta una profundidad máxima configurable, construyendo un árbol de tareas.
2. **Ejecución de hojas atómicas** — cada tarea atómica del árbol se resuelve en su propia llamada al modelo, con el resultado de las tareas anteriores como contexto acumulado. Si el modelo necesita usar una herramienta (`tool_calls`), la ejecución se pausa y se le devuelve el `tool_calls` al cliente, tal como espera el protocolo de OpenAI.
3. **Síntesis final** — con todos los resultados atómicos ya resueltos, se genera la respuesta final que efectivamente se entrega al usuario (el resto del proceso se transmite como `reasoning_content`, no como la respuesta visible).

El detalle de cada fase (criterios de atomicidad, cómo se le explica al modelo que existen herramientas sin dárselas como ejecutables, reglas de seguridad ante prompt injection) vive en los prompts de [app/prompts/](app/prompts).

### Sesiones y pausa/reanudación

Como una tarea atómica o la síntesis pueden requerir `tool_calls`, el proxy necesita "recordar" en qué punto del árbol se quedó entre una petición HTTP y la siguiente (el cliente responde con el resultado de la herramienta en una request nueva). `SessionStore` ([app/session.py](app/session.py)) guarda ese estado en memoria, indexado por un hash encadenado del historial de mensajes, para poder:

- Reanudar exactamente donde quedó pausado, sin rehacer descomposición ni tareas ya resueltas.
- Detectar cuándo una request es un turno nuevo sobre una conversación ya completada (y sembrarlo con el resumen de turnos previos, en vez de redecomponer todo el historial crudo desde cero).
- Expirar sesiones por TTL y limitar cuántas se mantienen en memoria.

### Compatibilidad con el protocolo OpenAI

- Acepta `stream: true/false`, `tools`, `tool_choice`, contenido multimodal (texto + imágenes) y responde en el mismo formato (`chat.completion` / `chat.completion.chunk` vía SSE).
- El razonamiento interno del proxy (qué subtareas identificó, en qué va) se expone opcionalmente como `reasoning_content`, configurable con `EXPOSE_REASONING_CONTENT`.
- El `system` prompt real del caller nunca se descarta: se antepone como capa de autoridad sobre los prompts internos de cada fase.

## Estructura del proyecto

```
app/
  main.py       Endpoints FastAPI, parseo de requests, streaming SSE
  engine.py     Motor de las 3 fases (descomposición, ejecución, síntesis)
  session.py    Persistencia de sesiones en memoria (pausa/reanudación)
  upstream.py   Cliente HTTP hacia el modelo upstream (OpenAI-compatible)
  content.py    Utilidades para separar/recomponer contenido multimodal
  schemas.py    Modelos Pydantic del request/response (formato OpenAI)
  sse.py        Helpers para construir chunks de streaming SSE
  config.py     Configuración vía variables de entorno (.env)
  prompts/      Prompts de cada fase, en Markdown
tests/          Suite de pytest (unitarios + end-to-end con upstream fake)
run.py          Arranca el servidor con uvicorn
```

## Requisitos

- Python 3.9+
- Un endpoint upstream compatible con la API de chat completions de OpenAI (por defecto, DeepSeek)

## Descarga

Desde una terminal, ubicado en la ruta donde quieras tener el proyecto:

```bash
git clone https://github.com/Nichonauta/atomic_ai.git
cd atomic_ai
```

## Instalación y ejecución

Crea un entorno virtual e instala las dependencias:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

Copia `.env.example` a `.env` y completa tus valores (variables detalladas en [Configuración](#configuración)):

```bash
cp .env.example .env
```

Arranca el servidor:

```bash
python run.py
```

En Windows también puedes usar `run.bat`, que activa el entorno virtual y arranca el servidor.

El proxy queda disponible en `http://127.0.0.1:8000` (o el host/puerto configurado), exponiendo:

- `POST /v1/chat/completions` — endpoint principal, compatible con clientes OpenAI
- `GET /v1/models` — lista los modelos virtuales de pipeline y el upstream configurado
- `GET /healthz` — healthcheck

El campo `model` del request selecciona el pipeline (el modelo real del upstream siempre es `UPSTREAM_MODEL` del `.env`):

- `atomic-direct` — pass-through: una sola llamada al upstream por turno; el loop de herramientas lo conserva el agente del cliente (pensado para agentes de código).
- `atomic-auto` — router heurístico local: direct por defecto; decompose solo con ≥3 entregas enumeradas no-de-código.
- `atomic-decompose` — pipeline de descomposición: el planner emite un DAG plano de nodos atómicos con dependencias (`depends_on`) y criterio de aceptación; el scheduler ejecuta en paralelo los nodos independientes de cada nivel —también con tools: cada nodo guarda su propio estado de tool calls (sesión v2) y el nivel pausa emitiendo un solo `tool_calls` combinado, reanudando cada nodo con su resultado—; al terminar, cada nodo se verifica contra su criterio de aceptación y, si no cumple, se repara solo ese nodo con el motivo del verificador (hasta `MAX_NODE_REPAIRS` veces); la respuesta final se ensambla determinísticamente, sin llamada de síntesis (la síntesis queda solo como fallback ante resultados vacíos o con marca `[[NECESITA_HERRAMIENTA]]`). Cada nodo deja telemetría en el log (`node_verify`/`node_repair`/`node_done` con duración, veredicto, output_chars y tool_rounds).
- Cualquier otro id (o ninguno): decompose, por compatibilidad con clientes ya configurados.

Apunta cualquier cliente compatible con la API de OpenAI (SDK oficial, agentes de código, etc.) a esta URL como `base_url`.

## Configuración

Variables de entorno disponibles en `.env`:

| Variable | Descripción | Default |
|---|---|---|
| `UPSTREAM_BASE_URL` | URL base del modelo upstream | `https://api.deepseek.com` |
| `UPSTREAM_API_KEY` | API key del upstream | *(vacío)* |
| `UPSTREAM_MODEL` | Modelo real enviado al upstream (el `model` del request solo selecciona el pipeline) | `deepseek-v4-flash` |
| `MAX_TOOL_ROUNDS_PER_PHASE` | Límite de rondas de `tool_calls` por fase | `25` |
| `MAX_DAG_NODES` | Máximo de nodos del DAG que emite el planner en modo decompose | `8` |
| `MAX_LEAF_CONCURRENCY` | Hojas simultáneas por nivel del DAG (sin tools) | `4` |
| `DECOMPOSITION_INCLUDE_CALLER_SYSTEM` | Si la Fase 1 (planner DAG) recibe el `caller_system` completo del cliente | `false` |
| `VERIFY_NODES` | Si cada nodo se verifica contra su criterio de aceptación tras ejecutarse | `true` |
| `MAX_NODE_REPAIRS` | Reparaciones por nodo cuando la verificación falla | `1` |
| `VERIFIER_MAX_TOKENS` | Techo de tokens del veredicto del verificador | `512` |
| `PROXY_HOST` / `PROXY_PORT` | Dirección donde escucha el proxy | `127.0.0.1:8000` |
| `SESSION_TTL_SECONDS` | Tiempo de vida de una sesión pausada | `1800` |
| `MAX_SESSIONS` | Máximo de sesiones en memoria | `200` |
| `EXPOSE_REASONING_CONTENT` | Si se expone el proceso interno como `reasoning_content` | `true` |

## Tests

```bash
pytest
```

La suite cubre el motor de descomposición, el manejo de sesiones, el contenido multimodal, los schemas y un flujo end-to-end contra un upstream simulado (`tests/test_fake_upstream.py`).
