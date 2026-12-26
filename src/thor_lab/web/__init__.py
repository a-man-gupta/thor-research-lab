"""FastAPI Research Console backend and React/Vite frontend for Thor Research Lab."""

from thor_lab.web.api import collect_thor_telemetry, create_web_app

__all__ = ["collect_thor_telemetry", "create_web_app"]
