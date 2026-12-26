"""Starter and verification experiment templates for thor-research-lab sandbox runs."""

from __future__ import annotations

SYMPY_VERIFICATION_TEMPLATE = '''"""Symbolic algebra & Lyapunov/Hurwitz stability check."""

import json
from pathlib import Path

import sympy as sp


def main() -> None:
    params_path = Path("params.json")
    params = json.loads(params_path.read_text()) if params_path.exists() else {}
    damping_val = float(params.get("damping", 0.6))
    stiffness_val = float(params.get("stiffness", 2.0))

    # Linearized damped harmonic oscillator: x'' + c*x' + k*x = 0
    c, k, lam = sp.symbols("c k lam", real=True, positive=True)
    A = sp.Matrix([[0, 1], [-k, -c]])
    charpoly = sp.expand(A.charpoly(lam).as_expr())
    eigenvals = list(A.eigenvals().keys())

    # Solve continuous Lyapunov equation A^T P + P A = -I for symbolic P = [[p1, p2], [p2, p3]]
    p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
    P = sp.Matrix([[p1, p2], [p2, p3]])
    lyap_eq = sp.simplify(A.T * P + P * A + sp.eye(2))
    sol = sp.solve(list(lyap_eq), (p1, p2, p3), dict=True)[0]
    P_sol = sp.simplify(P.subs(sol))

    # Evaluate numerically for configured parameters
    subs = {c: damping_val, k: stiffness_val}
    P_num = P_sol.subs(subs).evalf()
    P_eigs = [complex(ev.evalf()).real for ev in P_num.eigenvals().keys()]
    A_eigs = [complex(ev.subs(subs).evalf()) for ev in eigenvals]

    hurwitz_stable = all(ev.real < 0.0 for ev in A_eigs)
    lyapunov_pd = all(ev > 0.0 for ev in P_eigs)

    metrics = {
        "damping": damping_val,
        "stiffness": stiffness_val,
        "charpoly": str(charpoly),
        "A_eigenvalues_real": [round(ev.real, 6) for ev in A_eigs],
        "A_eigenvalues_imag": [round(ev.imag, 6) for ev in A_eigs],
        "P_min_eigenvalue": round(min(P_eigs), 6),
        "hurwitz_stable": hurwitz_stable,
        "lyapunov_positive_definite": lyapunov_pd,
        "verified": bool(hurwitz_stable and lyapunov_pd),
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
'''


PYTORCH_OPTIMIZER_TEMPLATE = '''"""PyTorch optimizer benchmark (AdamW vs SGD+Momentum)."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def run_optimizer(
    name: str,
    target: torch.Tensor,
    hessian_diag: torch.Tensor,
    steps: int,
    lr: float,
    seed: int,
) -> list[float]:
    torch.manual_seed(seed)
    x = torch.randn_like(target, requires_grad=True)
    if name == "adamw":
        opt = torch.optim.AdamW([x], lr=lr, weight_decay=1e-3)
    else:
        opt = torch.optim.SGD([x], lr=lr, momentum=0.9)

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        diff = x - target
        loss = 0.5 * torch.sum(hessian_diag * diff * diff)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
    return losses


def main() -> None:
    params_path = Path("params.json")
    params = json.loads(params_path.read_text()) if params_path.exists() else {}
    seed = int(os.environ.get("THOR_SEED", params.get("seed", 42)))
    dim = int(params.get("dim", 64))
    steps = int(params.get("steps", 150))
    lr_adamw = float(params.get("lr_adamw", 0.1))
    lr_sgd = float(params.get("lr_sgd", 0.02))
    cond_number = float(params.get("condition_number", 50.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    target = torch.randn(dim, device=device)
    log_cond = torch.log10(torch.tensor(cond_number)).item()
    hessian_diag = torch.logspace(0.0, log_cond, dim, device=device)

    adamw_losses = run_optimizer("adamw", target, hessian_diag, steps, lr_adamw, seed)
    sgd_losses = run_optimizer("sgd_momentum", target, hessian_diag, steps, lr_sgd, seed)

    artifacts = Path("artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(adamw_losses, label=f"AdamW (lr={lr_adamw})")
    ax.semilogy(sgd_losses, label=f"SGD+Momentum (lr={lr_sgd})")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Quadratic Loss (log scale)")
    ax.set_title(f"Ill-Conditioned Quadratic Convergence (kappa={cond_number:.1f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plot_file = artifacts / "optimizer_convergence.png"
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)

    metrics = {
        "device": str(device),
        "dim": dim,
        "steps": steps,
        "condition_number": cond_number,
        "adamw_final_loss": adamw_losses[-1],
        "sgd_final_loss": sgd_losses[-1],
        "best_optimizer": "adamw" if adamw_losses[-1] < sgd_losses[-1] else "sgd_momentum",
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
'''


CONTROL_LQR_MPC_TEMPLATE = '''"""Discrete-time LQR pendulum control & optional MuJoCo rollout."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are


def dlqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Solve the discrete-time LQR problem and return feedback gain K."""
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K


def main() -> None:
    params_path = Path("params.json")
    params = json.loads(params_path.read_text()) if params_path.exists() else {}

    dt = float(params.get("dt", 0.02))
    horizon = int(params.get("horizon", 250))
    g = float(params.get("gravity", 9.81))
    length = float(params.get("length", 0.5))
    mass = float(params.get("mass", 0.5))
    theta0 = float(params.get("theta0_rad", 0.35))
    theta_dot0 = float(params.get("theta_dot0_rad_s", 0.0))
    u_limit = float(params.get("torque_limit", 5.0))

    # Linearized inverted pendulum around upright equilibrium theta = 0:
    # theta'' = (g/l)*theta + (1/(m*l^2))*u
    A_c = np.array([[0.0, 1.0], [g / length, 0.0]])
    B_c = np.array([[0.0], [1.0 / (mass * length * length)]])
    A_d = np.eye(2) + dt * A_c
    B_d = dt * B_c

    Q = np.diag([float(params.get("q_theta", 20.0)), float(params.get("q_dot", 2.0))])
    R = np.array([[float(params.get("r_u", 0.5))]])
    K = dlqr(A_d, B_d, Q, R)
    closed_loop_eigs = np.linalg.eigvals(A_d - B_d @ K)

    # Nonlinear rollout (RK4) with torque saturation
    states = np.zeros((horizon + 1, 2))
    controls = np.zeros(horizon)
    states[0] = [theta0, theta_dot0]

    def f_nl(state: np.ndarray, u_val: float) -> np.ndarray:
        th, thd = state
        return np.array([thd, (g / length) * np.sin(th) + u_val / (mass * length * length)])

    for t in range(horizon):
        u_cmd = float(np.clip(-(K @ states[t])[0], -u_limit, u_limit))
        controls[t] = u_cmd
        k1 = f_nl(states[t], u_cmd)
        k2 = f_nl(states[t] + 0.5 * dt * k1, u_cmd)
        k3 = f_nl(states[t] + 0.5 * dt * k2, u_cmd)
        k4 = f_nl(states[t] + dt * k3, u_cmd)
        states[t + 1] = states[t] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    mujoco_available = False
    try:
        import mujoco  # type: ignore[import-not-found]
        _ = mujoco.__version__
        mujoco_available = True
    except Exception:
        mujoco_available = False

    t_grid = np.arange(horizon + 1) * dt
    artifacts = Path("artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot(t_grid, states[:, 0], label="theta (rad)")
    ax1.plot(t_grid, states[:, 1], label="theta_dot (rad/s)", linestyle="--")
    ax1.set_ylabel("State")
    ax1.set_title("Discrete-Time LQR Inverted Pendulum Stabilization")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(t_grid[:-1], controls, color="tab:red", label="torque u (N*m)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(artifacts / "lqr_trajectory.png", dpi=150)
    plt.close(fig)

    settling_idx = np.where(np.abs(states[:, 0]) > 0.02)[0]
    settling_time = float((settling_idx[-1] + 1) * dt) if settling_idx.size else 0.0

    metrics = {
        "gain_K": [round(float(v), 6) for v in K.ravel()],
        "max_closed_loop_eig_mag": round(float(np.max(np.abs(closed_loop_eigs))), 6),
        "final_abs_theta_rad": round(float(abs(states[-1, 0])), 6),
        "peak_abs_torque": round(float(np.max(np.abs(controls))), 6),
        "settling_time_sec": round(settling_time, 4),
        "stabilized": bool(abs(states[-1, 0]) < 0.02),
        "mujoco_available": mujoco_available,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
'''


EXPERIMENT_TEMPLATES: dict[str, str] = {
    "sympy_verification": SYMPY_VERIFICATION_TEMPLATE,
    "pytorch_optimizer": PYTORCH_OPTIMIZER_TEMPLATE,
    "control_lqr_mpc": CONTROL_LQR_MPC_TEMPLATE,
}


def get_template(name: str) -> str:
    """Return a starter experiment template by name."""
    if name not in EXPERIMENT_TEMPLATES:
        available = ", ".join(sorted(EXPERIMENT_TEMPLATES))
        raise KeyError(f"Unknown template {name!r}. Available: {available}")
    return EXPERIMENT_TEMPLATES[name]
