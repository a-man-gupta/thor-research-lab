# =============================================================================
# Scientific & Robotics Execution Sandbox for Jetson AGX Thor (ARM64 / CUDA 13.0)
# Build: docker build -f infra/sandbox.Dockerfile -t thor-lab-sandbox:cu130 .
# =============================================================================
FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG INSTALL_OPTIONAL_ROBOTICS=0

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

# System libraries for ARM64 CUDA 13.0 wheels, headless MuJoCo, OpenGL/OSMesa, and scientific builds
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
        libgomp1 \
        libnuma1 \
        libatomic1 \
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
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Create isolated Python 3.12 virtual environment
RUN uv venv --python 3.12 "${VIRTUAL_ENV}"

# Install official self-contained PyTorch CUDA 13.0 ARM64 wheels (bundles libcudnn.so.9 & cu130 runtime libs)
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" \
        --index-url https://download.pytorch.org/whl/cu130 \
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

# Optional robotics/autodiff packages (Pinocchio & JAX) with graceful fallback.
# Opt in with: --build-arg INSTALL_OPTIONAL_ROBOTICS=1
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
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    HOME=/home/scientist

USER scientist
WORKDIR /workspace

CMD ["python3", "--version"]
