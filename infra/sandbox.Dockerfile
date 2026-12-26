# =============================================================================
# Scientific & Robotics Execution Sandbox for Jetson AGX Thor (ARM64 / CUDA 13.0)
# Build: docker build -f infra/sandbox.Dockerfile -t thor-lab-sandbox:cu130 .
# =============================================================================
FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG INSTALL_OPTIONAL_ROBOTICS=1

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/bin:/usr/local/cuda-13.0/bin:${PATH}" \
    MUJOCO_GL=egl \
    MPLBACKEND=Agg \
    OPENBLAS_CORETYPE=ARMV8

# System libraries for headless MuJoCo, OpenGL/OSMesa rendering, and scientific builds
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        ca-certificates \
        curl \
        git \
        build-essential \
        cmake \
        pkg-config \
        patchelf \
        libegl1 \
        libgl1 \
        libosmesa6 \
        libglfw3 \
        libglew-dev \
        libopenblas-dev \
        liblapack-dev \
        gfortran \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast deterministic Python package management
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# Create isolated Python 3.12 virtual environment
RUN uv venv --python 3.12 "${VIRTUAL_ENV}"

# Install PyTorch built for SBSA/Thor CUDA 13.0 from Jetson AI Lab wheel index
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" \
        --extra-index-url https://pypi.jetson-ai-lab.io/sbsa/cu130 \
        torch

# Core scientific computing, symbolic math, optimization, plotting, and control stack
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" \
        numpy \
        scipy \
        sympy \
        numba \
        cvxpy \
        networkx \
        polars \
        pandas \
        matplotlib \
        plotly \
        pytest \
        mujoco \
        casadi \
        control \
        gymnasium

# Optional robotics/autodiff packages (Pinocchio & JAX) with graceful fallback so
# image builds remain resilient across aarch64/cu130 wheel availability changes.
# To build strictly without optional extras: --build-arg INSTALL_OPTIONAL_ROBOTICS=0
RUN if [ "${INSTALL_OPTIONAL_ROBOTICS}" = "1" ]; then \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" pin || \
            echo "[sandbox] Optional package 'pin' (Pinocchio) unavailable for this wheel set; skipping."; \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" \
            --extra-index-url https://pypi.jetson-ai-lab.io/sbsa/cu130 \
            jax || \
            echo "[sandbox] Optional package 'jax' unavailable for this wheel set; skipping."; \
    fi

# Non-root execution user for container isolation
RUN useradd --create-home --shell /bin/bash --uid 10001 scientist \
    && mkdir -p /workspace /tmp/matplotlib /tmp/numba_cache \
    && chown -R scientist:scientist /workspace /tmp/matplotlib /tmp/numba_cache

ENV MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    HOME=/home/scientist

USER scientist
WORKDIR /workspace

CMD ["python3", "--version"]
