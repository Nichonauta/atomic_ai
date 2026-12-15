import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    upstream_base_url: str = "https://api.deepseek.com"
    upstream_api_key: str = ""
    upstream_model: str = "deepseek-v4-flash"

    max_tool_rounds_per_phase: int = 25

    # Fase 1 (descomposición) solo clasifica: su salida es un JSON minúsculo
    # ({"atomic": bool, "subtasks": [...]}), así que se le impone un techo de
    # tokens de generación para que un modelo de razonamiento no gaste
    # segundos "pensando" sin límite antes de responder. Ajustable vía .env
    # (DECOMPOSITION_MAX_TOKENS). reasoning_effort queda vacío por defecto
    # (= no se envía): no todos los proveedores aceptan ese parámetro.
    decomposition_max_tokens: int = 512
    decomposition_reasoning_effort: str = ""

    # La Fase 1 solo clasifica (no ejecuta): por defecto NO recibe el
    # caller_system completo del cliente (en OpenCode son ~23,5k caracteres,
    # el 84% del system enviado en esta fase). Las fases de ejecución y
    # síntesis sí lo siguen recibiendo vía _compose_system. Religable vía
    # .env (DECOMPOSITION_INCLUDE_CALLER_SYSTEM=true). El log de la Fase 1
    # sigue reportando caller_system_chars para medir lo omitido.
    decomposition_include_caller_system: bool = False

    # Etapa 2 (pipeline decompose): el planner emite UN DAG plano de nodos
    # atómicos (sin recursión de árbol). max_dag_nodes acota el tamaño del
    # DAG (el JSON del planner compite contra decomposition_max_tokens).
    max_dag_nodes: int = 8

    # Tope de hojas ejecutándose en paralelo dentro de un mismo nivel del
    # DAG (ver _execute_leaf_batch, también con tools desde la etapa 3):
    # sin esto, un nivel ancho dispararía todas las llamadas a la vez
    # contra el upstream.
    max_leaf_concurrency: int = 4

    # Etapa 4 (pipeline decompose): cada nodo con criterio de aceptación se
    # verifica contra ese criterio tras ejecutarse; si no cumple, se repara
    # SOLO ese nodo con el motivo del verificador, hasta max_node_repairs
    # veces. VERIFY_NODES=false desactiva el verificador por completo.
    verify_nodes: bool = True
    max_node_repairs: int = 1
    # 512 (era 256): con 256 el veredicto se truncaba cuando el modelo se
    # extendía en el reason — JSON incompleto -> verify=error y la
    # verificación no ocurría (visto en logs reales, 2026-12-15).
    verifier_max_tokens: int = 512

    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8000

    request_timeout_seconds: float = 120.0

    session_ttl_seconds: float = 1800.0
    max_sessions: int = 200

    expose_reasoning_content: bool = True

    def resolved_api_key(self) -> str:
        return self.upstream_api_key or os.environ.get("DEEPSEEK_API_KEY", "")


settings = Settings()
