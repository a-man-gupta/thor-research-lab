"""Isolated scientific/robotics compute sandbox and OpenHands delegation package."""

from thor_lab.sandbox.openhands_adapter import (
    OpenHandsAdapter,
    OpenHandsResult,
    OpenHandsTask,
)
from thor_lab.sandbox.runner import ExperimentRequest, ExperimentResult, SandboxRunner
from thor_lab.sandbox.templates import (
    CONTROL_LQR_MPC_TEMPLATE,
    EXPERIMENT_TEMPLATES,
    PYTORCH_OPTIMIZER_TEMPLATE,
    SYMPY_VERIFICATION_TEMPLATE,
    get_template,
)

__all__ = [
    "CONTROL_LQR_MPC_TEMPLATE",
    "EXPERIMENT_TEMPLATES",
    "ExperimentRequest",
    "ExperimentResult",
    "OpenHandsAdapter",
    "OpenHandsResult",
    "OpenHandsTask",
    "PYTORCH_OPTIMIZER_TEMPLATE",
    "SYMPY_VERIFICATION_TEMPLATE",
    "SandboxRunner",
    "get_template",
]
