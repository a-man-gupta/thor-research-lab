#!/usr/bin/env bash
# =============================================================================
# Idempotent host bootstrap for thor-research-lab on NVIDIA Jetson AGX Thor
# OS: Ubuntu 24.04 aarch64 | JetPack 7.1 / L4T R38.4 | CUDA 13.0
# =============================================================================
set -euo pipefail

TARGET_USER="${SUDO_USER:-$(id -un)}"
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6)"
THOR_DATA_DIR="${THOR_DATA_DIR:-${TARGET_HOME}/thor-lab-data}"

if [[ "${EUID}" -eq 0 ]]; then
    SUDO=""
else
    SUDO="sudo"
fi

log() {
    printf '[setup_host] %s\n' "$*"
}

install_docker_if_missing() {
    if command -v docker >/dev/null 2>&1; then
        log "Docker already installed: $(docker --version)"
        return
    fi

    log "Installing Docker Engine + Compose plugin for Ubuntu 24.04 ARM64..."
    ${SUDO} apt-get update
    ${SUDO} apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gnupg \
        lsb-release

    ${SUDO} install -m 0755 -d /etc/apt/keyrings
    if [[ ! -f /etc/apt/keyrings/docker.asc ]]; then
        curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
            | ${SUDO} tee /etc/apt/keyrings/docker.asc >/dev/null
        ${SUDO} chmod a+r /etc/apt/keyrings/docker.asc
    fi

    local arch codename
    arch="$(dpkg --print-architecture)"
    codename="$(. /etc/os-release && echo "${VERSION_CODENAME:-noble}")"

    echo "deb [arch=${arch} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${codename} stable" \
        | ${SUDO} tee /etc/apt/sources.list.d/docker.list >/dev/null

    ${SUDO} apt-get update
    ${SUDO} apt-get install -y \
        docker-ce \
        docker-ce-cli \
        containerd.io \
        docker-buildx-plugin \
        docker-compose-plugin

    ${SUDO} systemctl enable --now docker
    log "Installed Docker: $(docker --version)"
}

configure_nvidia_docker() {
    if command -v nvidia-ctk >/dev/null 2>&1; then
        log "Configuring NVIDIA Container Toolkit runtime for Docker..."
        ${SUDO} nvidia-ctk runtime configure --runtime=docker
        ${SUDO} systemctl restart docker
    else
        log "WARNING: nvidia-ctk not found; install nvidia-container-toolkit for GPU containers."
    fi

    if getent group docker >/dev/null 2>&1; then
        if id -nG "${TARGET_USER}" | tr ' ' '\n' | grep -qx docker; then
            log "User '${TARGET_USER}' is already in the 'docker' group."
        else
            log "Adding '${TARGET_USER}' to the 'docker' group (re-login or 'newgrp docker' required)."
            ${SUDO} usermod -aG docker "${TARGET_USER}"
        fi
    fi
}

configure_cuda_bashrc() {
    local bashrc="${TARGET_HOME}/.bashrc"
    touch "${bashrc}"

    local marker_start="# >>> thor-research-lab CUDA 13.0 >>>"
    local marker_end="# <<< thor-research-lab CUDA 13.0 <<<"

    if grep -Fq "${marker_start}" "${bashrc}"; then
        log "CUDA 13.0 environment block already present in ${bashrc}"
    else
        log "Adding CUDA 13.0 PATH and LD_LIBRARY_PATH exports to ${bashrc}"
        cat <<EOF >> "${bashrc}"

${marker_start}
export PATH="/usr/local/cuda-13.0/bin:\${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:\${LD_LIBRARY_PATH:-}"
${marker_end}
EOF
        if [[ "${EUID}" -eq 0 ]]; then
            chown "${TARGET_USER}:${TARGET_USER}" "${bashrc}"
        fi
    fi
}

init_data_dirs_and_vault() {
    log "Initializing data directory tree under ${THOR_DATA_DIR}..."
    local subdirs=(
        models
        models/gguf
        hf_cache
        postgres
        qdrant
        neo4j
        experiments
        workspaces
        artifacts
        literature_cache
        benchmarks
    )

    mkdir -p "${THOR_DATA_DIR}"
    for d in "${subdirs[@]}"; do
        mkdir -p "${THOR_DATA_DIR}/${d}"
    done

    if [[ "${EUID}" -eq 0 ]]; then
        chown -R "${TARGET_USER}:${TARGET_USER}" "${THOR_DATA_DIR}"
    fi

    local exp_dir="${THOR_DATA_DIR}/experiments"
    if [[ ! -d "${exp_dir}/.git" ]]; then
        log "Initializing Git experiment vault at ${exp_dir}..."
        local run_as_user=()
        if [[ "${EUID}" -eq 0 ]] && [[ "${TARGET_USER}" != "root" ]]; then
            run_as_user=(sudo -u "${TARGET_USER}")
        fi
        "${run_as_user[@]}" git -C "${exp_dir}" init -b main
        "${run_as_user[@]}" git -C "${exp_dir}" config user.name "Thor Research Lab"
        "${run_as_user[@]}" git -C "${exp_dir}" config user.email "thor-lab@localhost"
        if [[ ! -f "${exp_dir}/README.md" ]]; then
            printf '# Thor Research Lab Experiment Vault\n\nVersioned experiment runs, hypotheses, and artifacts.\n' \
                > "${exp_dir}/README.md"
            if [[ "${EUID}" -eq 0 ]]; then
                chown "${TARGET_USER}:${TARGET_USER}" "${exp_dir}/README.md"
            fi
        fi
        "${run_as_user[@]}" git -C "${exp_dir}" add README.md
        "${run_as_user[@]}" git -C "${exp_dir}" commit -m "chore: initialize experiment vault"
    else
        log "Git experiment vault already initialized at ${exp_dir}"
    fi
}

print_verification_summary() {
    echo ""
    echo "==============================================================================="
    echo "thor-research-lab Host Verification Summary"
    echo "==============================================================================="
    echo "--- Disk Space (${THOR_DATA_DIR}) ---"
    df -h "${THOR_DATA_DIR}"
    echo ""
    echo "--- Power Mode (nvpmodel -q) ---"
    if command -v nvpmodel >/dev/null 2>&1; then
        ${SUDO} nvpmodel -q || true
    else
        echo "nvpmodel not available"
    fi
    echo ""
    echo "--- Docker Runtime Info ---"
    if command -v docker >/dev/null 2>&1; then
        ${SUDO} docker info --format 'ServerVersion={{.ServerVersion}} Runtimes={{.Runtimes}} DefaultRuntime={{.DefaultRuntime}}' || true
    else
        echo "docker not installed"
    fi
    echo "==============================================================================="
}

main() {
    install_docker_if_missing
    configure_nvidia_docker
    configure_cuda_bashrc
    init_data_dirs_and_vault
    print_verification_summary
}

main "$@"
