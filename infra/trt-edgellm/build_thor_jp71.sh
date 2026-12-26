#!/usr/bin/env bash
# =============================================================================
# TensorRT Edge-LLM builder/installer for NVIDIA Jetson AGX Thor (JetPack 7.1)
# L4T R38.4 | CUDA 13.0 | TensorRT 10.13.3 | Ubuntu 24.04 aarch64 | Python 3.12
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
THOR_DATA_DIR="${THOR_DATA_DIR:-/home/profziad-thor-128gb-devkit/thor-lab-data}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-edgellm}"
SRC_DIR="${SRC_DIR:-${THOR_DATA_DIR}/models/TensorRT-Edge-LLM}"
TRT_EDGELLM_REPO="${TRT_EDGELLM_REPO:-https://github.com/NVIDIA/TensorRT-Edge-LLM.git}"
TRT_EDGELLM_REF="${TRT_EDGELLM_REF:-main}"
JOBS="${JOBS:-$(nproc)}"

usage() {
    cat <<'EOF'
Usage: ./infra/trt-edgellm/build_thor_jp71.sh [--wheel | --source] [--help]

Modes:
  --wheel   Create .venv-edgellm with --system-site-packages (inheriting system
            JetPack 7.1 TensorRT 10.13 Python bindings) and install
            tensorrt-edgellm[runtime].
  --source  Clone NVIDIA/TensorRT-Edge-LLM and compile native C++/CUDA/CuTe
            binaries with JetPack 7.1 Thor CMake flags.

Environment overrides:
  THOR_DATA_DIR    Data directory (default: /home/profziad-thor-128gb-devkit/thor-lab-data)
  VENV_DIR         Virtualenv path for --wheel mode (default: <repo>/.venv-edgellm)
  SRC_DIR          Clone/build directory for --source mode
  TRT_EDGELLM_REF  Git branch or tag for --source mode (default: main)
  JOBS             Parallel build jobs (default: nproc)
EOF
}

print_notes() {
    cat <<EOF

===============================================================================
NVFP4 + Speculative Decoding Export & Benchmarking Notes (Jetson AGX Thor)
===============================================================================
1. Export & quantize a checkpoint to NVFP4 (with optional Eagle/MTP speculative
   decoding head) using the TensorRT Edge-LLM export pipeline:
     source "${VENV_DIR}/bin/activate"
     # Quantize / export model to NVFP4 ONNX + Edge-LLM config
     tensorrt-edgellm-quantize \\
       --model_dir "${THOR_DATA_DIR}/hf_cache/<model-snapshot>" \\
       --output_dir "${THOR_DATA_DIR}/models/trt-edgellm/<model>-nvfp4" \\
       --quantization nvfp4
     # Optional: add Eagle / speculative decoding draft head (--eagle_dir ...)

2. Build the TensorRT 10.13.3 engine on Thor:
     "${SRC_DIR}/build/examples/llm/llm_build" \\
       --onnxDir "${THOR_DATA_DIR}/models/trt-edgellm/<model>-nvfp4" \\
       --engineDir "${THOR_DATA_DIR}/models/trt-edgellm/<model>-nvfp4-engine" \\
       --maxInputLen 8192 --maxKVCacheCapacity 32768 --maxBatchSize 4
     # Add --eagleDraftDir / --speculativeDecoding flags when exporting with
     # speculative decoding enabled.

3. Benchmark TensorRT Edge-LLM vs. vLLM primary (:8000 / router :8080):
     # Run native Edge-LLM latency/throughput measurement:
     "${SRC_DIR}/build/examples/llm/llm_inference" \\
       --engineDir "${THOR_DATA_DIR}/models/trt-edgellm/<model>-nvfp4-engine" \\
       --inputFile "${THOR_DATA_DIR}/benchmarks/edgellm_prompts.json" \\
       --outputFile "${THOR_DATA_DIR}/benchmarks/edgellm_results.json"
     # Compare against the OpenAI-compatible router/vLLM suite:
     uv run python benchmarks/run_bench.py \\
       --endpoint http://127.0.0.1:8080/v1 \\
       --model lab/principal \\
       --out "${THOR_DATA_DIR}/benchmarks/vllm_primary_report"
===============================================================================
EOF
}

install_wheel_mode() {
    echo "[trt-edgellm] Mode: --wheel"
    echo "[trt-edgellm] Creating venv at ${VENV_DIR} with --system-site-packages"
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 --system-site-packages "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" --upgrade pip setuptools wheel
        uv pip install --python "${VENV_DIR}/bin/python" "tensorrt-edgellm[runtime]"
    else
        python3.12 -m venv --system-site-packages "${VENV_DIR}"
        "${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel
        "${VENV_DIR}/bin/pip" install "tensorrt-edgellm[runtime]"
    fi

    echo "[trt-edgellm] Verifying inherited JetPack TensorRT Python bindings..."
    "${VENV_DIR}/bin/python" -c "import tensorrt as trt; print('TensorRT version:', trt.__version__)" || \
        echo "[trt-edgellm] WARNING: system 'tensorrt' Python module not found; ensure JetPack 7.1 python3-libnvinfer is installed."

    print_notes
}

build_source_mode() {
    echo "[trt-edgellm] Mode: --source"
    export PATH="/usr/local/cuda-13.0/bin:${PATH}"
    export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"

    for tool in git cmake ninja nvcc; do
        if ! command -v "${tool}" >/dev/null 2>&1; then
            if [[ "${tool}" == "ninja" ]]; then
                echo "[trt-edgellm] Note: ninja not found; CMake will use default Makefile generator."
            else
                echo "[trt-edgellm] ERROR: required build tool '${tool}' not found in PATH." >&2
                exit 1
            fi
        fi
    done

    mkdir -p "$(dirname "${SRC_DIR}")"
    if [[ -d "${SRC_DIR}/.git" ]]; then
        echo "[trt-edgellm] Updating existing clone at ${SRC_DIR}"
        git -C "${SRC_DIR}" fetch --tags origin
        git -C "${SRC_DIR}" checkout "${TRT_EDGELLM_REF}"
        git -C "${SRC_DIR}" submodule update --init --recursive
    else
        echo "[trt-edgellm] Cloning ${TRT_EDGELLM_REPO} into ${SRC_DIR}"
        git clone --recursive --branch "${TRT_EDGELLM_REF}" "${TRT_EDGELLM_REPO}" "${SRC_DIR}"
    fi

    BUILD_DIR="${SRC_DIR}/build"
    mkdir -p "${BUILD_DIR}"

    echo "[trt-edgellm] Configuring CMake for Jetson AGX Thor (JetPack 7.1, CUDA 13.0)..."
    cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DTRT_PACKAGE_DIR=/usr \
        -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake \
        -DEMBEDDED_TARGET=jetson-thor \
        -DCUDA_CTK_VERSION=13.0 \
        -DENABLE_CUTE_DSL=ALL

    echo "[trt-edgellm] Building TensorRT Edge-LLM with -j${JOBS}..."
    cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

    echo "[trt-edgellm] Source build complete: ${BUILD_DIR}"
    print_notes
}

MODE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wheel)
            MODE="wheel"
            shift
            ;;
        --source)
            MODE="source"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${MODE}" ]]; then
    echo "Error: specify --wheel or --source." >&2
    usage >&2
    exit 2
fi

if [[ "${MODE}" == "wheel" ]]; then
    install_wheel_mode
else
    build_source_mode
fi
