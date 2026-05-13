#!/usr/bin/env bash
# ============================================================
#  EDITH installer · self-correcting RAG work-log assistant
#  Bootstraps Ollama, pulls the chat + embedding models,
#  installs uv, syncs deps, and prints how to run.
# ============================================================
set -euo pipefail

# ---- pretty terminal UI ------------------------------------------------------
if [[ -t 1 ]]; then
    GOLD='\033[38;5;214m'
    DIM_GOLD='\033[38;5;172m'
    OK='\033[38;5;114m'
    WARN='\033[38;5;208m'
    ERR='\033[38;5;203m'
    MUT='\033[38;5;245m'
    BOLD='\033[1m'
    RST='\033[0m'
else
    GOLD='' DIM_GOLD='' OK='' WARN='' ERR='' MUT='' BOLD='' RST=''
fi

TOTAL_STEPS=8
STEP=0

banner() {
    printf "\n%s" "$GOLD"
    cat <<'BOX'
    +-------------------------------------------+
    |                                           |
    |     E D I T H                             |
    |     Work Intelligence Hub                 |
    |                                           |
    +-------------------------------------------+
BOX
    printf "%s\n" "$RST"
}

step() {
    STEP=$((STEP + 1))
    printf "\n${GOLD}▸ [%d/%d]${RST} ${BOLD}%s${RST}\n" "$STEP" "$TOTAL_STEPS" "$1"
}

ok()   { printf "  ${OK}✓${RST} %s\n" "$1"; }
info() { printf "  ${MUT}·${RST} %s\n" "$1"; }
warn() { printf "  ${WARN}!${RST} %s\n" "$1"; }
err()  { printf "  ${ERR}✗${RST} %s\n" "$1" >&2; }

need_cmd() { command -v "$1" >/dev/null 2>&1; }

confirm() {
    # confirm "prompt" → returns 0 if yes
    local prompt="${1:-Proceed?}"
    if [[ "${EDITH_YES:-}" == "1" ]]; then return 0; fi
    printf "  ${DIM_GOLD}?${RST} %s ${MUT}[y/N]${RST} " "$prompt"
    read -r ans || ans="n"
    [[ "$ans" =~ ^[Yy]$ ]]
}

why_chat_model() {
    printf "\n  ${DIM_GOLD}Why this step${RST}\n"
    printf "  ${MUT}EDITH streams answers from a local LLM (Ollama). The chat model powers${RST}\n"
    printf "  ${MUT}the Assistant tab, reasoning, and self-correction. Without it, chat is offline.${RST}\n"
    printf "  ${MUT}First download is large (often many GB); later runs skip this if unchanged.${RST}\n\n"
}

why_embed_model() {
    printf "\n  ${DIM_GOLD}Why this step${RST}\n"
    printf "  ${MUT}RAG turns your work logs into vectors for similarity search. The embedding${RST}\n"
    printf "  ${MUT}model converts text to those vectors in Ollama. Without it, retrieval /${RST}\n"
    printf "  ${MUT}lookup against memory will not work correctly.${RST}\n\n"
}

why_uv_sync() {
    printf "\n  ${DIM_GOLD}Why this step${RST}\n"
    printf "  ${MUT}uv sync installs pinned Python deps (FastAPI, Chroma client, HTTP stack, etc.)${RST}\n"
    printf "  ${MUT}into a local .venv so the app and agent match the repo lockfile.${RST}\n"
    printf "  ${MUT}You need this before ${BOLD}uv run python app.py${RST}${MUT}.${RST}\n\n"
}

# ---- run ---------------------------------------------------------------------
banner

# 1. OS detect
step "Checking your machine"
OS="$(uname -s)"
case "$OS" in
    Darwin) info "macOS $(sw_vers -productVersion 2>/dev/null || echo "?")" ;;
    Linux)  info "Linux $(uname -r)" ;;
    *)      warn "Unsupported OS: $OS (script will try to continue)" ;;
esac
ok "OK"

# 2. Homebrew (macOS only, for Ollama install convenience)
step "Homebrew (used to install Ollama on macOS)"
if [[ "$OS" == "Darwin" ]]; then
    if need_cmd brew; then
        ok "brew already installed ($(brew --version | head -n1))"
    else
        warn "brew is missing"
        if confirm "Install Homebrew now?"; then
            /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
            ok "Homebrew installed"
        else
            warn "Skipping brew; you'll need to install Ollama manually"
        fi
    fi
else
    info "Skipped (not macOS)"
fi

# 3. Ollama
step "Ollama runtime"
if need_cmd ollama; then
    ok "ollama present ($(ollama --version 2>/dev/null | head -n1 || echo))"
else
    if [[ "$OS" == "Darwin" ]] && need_cmd brew; then
        info "Installing via Homebrew…"
        brew install ollama
    elif [[ "$OS" == "Linux" ]]; then
        info "Installing via official script…"
        curl -fsSL https://ollama.com/install.sh | sh
    else
        err "Install Ollama manually from https://ollama.com/download and re-run."
        exit 1
    fi
    ok "ollama installed"
fi

# 4. Start ollama daemon if not already listening
step "Starting the Ollama daemon"
if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    ok "Daemon already running on :11434"
else
    info "Launching 'ollama serve' in the background (logs → /tmp/ollama-edith.log)"
    nohup ollama serve >/tmp/ollama-edith.log 2>&1 &
    OLLAMA_PID=$!
    info "PID $OLLAMA_PID — waiting for it to come up…"
    for i in $(seq 1 30); do
        if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
            ok "Daemon is up"; break
        fi
        sleep 0.5
        [[ $i -eq 30 ]] && { err "Ollama failed to start. Check /tmp/ollama-edith.log"; exit 1; }
    done
fi

# 5. Chat model
CHAT_MODEL="${EDITH_OLLAMA_CHAT_MODEL:-gemma4:e4b}"
step "Chat model · ${CHAT_MODEL}"
if ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$CHAT_MODEL"; then
    ok "${CHAT_MODEL} already present"
else
    why_chat_model
    info "Typical first pull is large (~order of 10 GB depending on tag) — use Wi‑Fi if you can."
    if confirm "Download ${CHAT_MODEL} now?"; then
        ollama pull "$CHAT_MODEL"
        ok "Pulled ${CHAT_MODEL}"
    else
        warn "Skipped. When ready: ${BOLD}ollama pull ${CHAT_MODEL}${RST}"
    fi
fi

# 6. Embedding model
EMBED_MODEL="${EDITH_OLLAMA_EMBED_MODEL:-nomic-embed-text}"
step "Embedding model · ${EMBED_MODEL}"
if ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$EMBED_MODEL"; then
    ok "${EMBED_MODEL} already present"
else
    why_embed_model
    if confirm "Download ${EMBED_MODEL} now?"; then
        ollama pull "$EMBED_MODEL"
        ok "Pulled ${EMBED_MODEL}"
    else
        warn "Skipped. When ready: ${BOLD}ollama pull ${EMBED_MODEL}${RST}"
    fi
fi

# 7. uv (Python package manager)
step "Python package manager · uv"
if need_cmd uv; then
    ok "uv present ($(uv --version 2>/dev/null | head -n1))"
else
    info "uv installs isolated Python tooling quickly; EDITH uses it instead of pip global installs."
    if confirm "Install uv now (official curl installer)?"; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        if need_cmd uv; then
            ok "uv installed"
        else
            err "uv not on PATH after install. Add \$HOME/.local/bin to PATH and re-run."
            exit 1
        fi
    else
        warn "Skipped uv. Install from https://docs.astral.sh/uv/getting-started/installation/ then re-run."
    fi
fi

# 8. Sync Python dependencies
step "Python dependencies (uv sync)"
if ! need_cmd uv; then
    warn "uv not available — cannot sync. Install uv, then run: ${BOLD}uv sync${RST}"
else
    why_uv_sync
    if confirm "Run uv sync now (download & install Python packages)?"; then
        uv sync
        ok "Dependencies resolved · .venv ready"
    else
        warn "Skipped. From the repo root run: ${BOLD}uv sync${RST}"
    fi
fi

# ---- summary -----------------------------------------------------------------
printf "\n${MUT}─────────────────────────────────────────────────────${RST}\n"
printf "${OK}✓ Installer finished.${RST}\n\n"
printf "  ${BOLD}Run EDITH:${RST}\n"
printf "    ${GOLD}uv run python app.py${RST}\n"
printf "    then open ${GOLD}http://localhost:8000${RST}\n\n"
printf "  ${BOLD}Quick checks:${RST}\n"
printf "    ${MUT}ollama list${RST}        # confirm models\n"
printf "    ${MUT}curl http://127.0.0.1:11434/api/tags${RST}\n\n"
printf "  ${BOLD}Environment knobs (optional):${RST}\n"
printf "    EDITH_OLLAMA_CHAT_MODEL   default: gemma4:e4b\n"
printf "    EDITH_OLLAMA_EMBED_MODEL  default: nomic-embed-text\n"
printf "    EDITH_OLLAMA_NUM_PREDICT  default: 700\n"
printf "    EDITH_OLLAMA_NUM_CTX      default: 4096\n"
printf "    EDITH_SEARCH_TOP_K        default: 6\n"
printf "    EDITH_YES=1               non-interactive (auto-yes to prompts)\n\n"
printf "${DIM_GOLD}Built with care by Ramarao Bikkina · https://bikkinavercel.app${RST}\n\n"
