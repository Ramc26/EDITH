#!/usr/bin/env bash
# ============================================================
#  EDITH installer · TF Serving deploy log
#  Installs uv, syncs deps, and stores OPENAI_API_KEY in .env
# ============================================================
set -euo pipefail

# ---- pretty terminal UI ------------------------------------------------------
W=72
if [[ -t 1 ]]; then
    TURMERIC=$'\033[38;5;220m'
    TURMERIC_DIM=$'\033[38;5;178m'
    GREEN=$'\033[38;5;77m'
    RED=$'\033[38;5;203m'
    GRAY=$'\033[38;5;245m'
    BOLD=$'\033[1m'
    DIM=$'\033[2m'
    RESET=$'\033[0m'
else
    TURMERIC=""; TURMERIC_DIM=""; GREEN=""; RED=""; GRAY=""; BOLD=""; DIM=""; RESET=""
fi

TOTAL_STEPS=4
STEP=0
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

hr() {
    local ch="${1:-─}"
    printf "${TURMERIC_DIM}"
    printf "%${W}s" "" | tr ' ' "$ch"
    printf "${RESET}\n"
}

banner() {
    local title="${1:-EDITH}"
    local sub="${2:-}"
    local inner=$((W - 2))
    printf "\n${TURMERIC}╭"
    printf '─%.0s' $(seq 1 "$inner")
    printf "╮${RESET}\n"
    local pad=$(( (inner - ${#title}) / 2 ))
    local rest=$(( inner - pad - ${#title} ))
    printf "${TURMERIC}│${RESET}"
    printf "%${pad}s" ""
    printf "${BOLD}${TURMERIC}%s${RESET}" "$title"
    printf "%${rest}s" ""
    printf "${TURMERIC}│${RESET}\n"
    if [[ -n "$sub" ]]; then
        local pad2=$(( (inner - ${#sub}) / 2 ))
        local rest2=$(( inner - pad2 - ${#sub} ))
        printf "${TURMERIC}│${RESET}"
        printf "%${pad2}s" ""
        printf "${GRAY}%s${RESET}" "$sub"
        printf "%${rest2}s" ""
        printf "${TURMERIC}│${RESET}\n"
    fi
    printf "${TURMERIC}╰"
    printf '─%.0s' $(seq 1 "$inner")
    printf "╯${RESET}\n"
}

step() {
    STEP=$((STEP + 1))
    printf "\n${TURMERIC}▸ [%d/%d]${RESET} ${BOLD}%s${RESET}\n" "$STEP" "$TOTAL_STEPS" "$1"
}

ok()   { printf "  ${GREEN}✓${RESET} %s\n" "$1"; }
info() { printf "  ${GRAY}·${RESET} %s\n" "$1"; }
warn() { printf "  ${RED}!${RESET} %s\n" "$1"; }
err()  { printf "  ${RED}✗${RESET} %s\n" "$1" >&2; }

need_cmd() { command -v "$1" >/dev/null 2>&1; }

confirm() {
    local prompt="${1:-Proceed?}"
    if [[ "${EDITH_YES:-}" == "1" ]]; then return 0; fi
    printf "  ${TURMERIC_DIM}?${RESET} %s ${GRAY}[y/N]${RESET} " "$prompt"
    read -r ans || ans="n"
    [[ "$ans" =~ ^[Yy]$ ]]
}

env_has_openai_key() {
    [[ -f .env ]] && grep -qE '^OPENAI_API_KEY=.+' .env
}

write_openai_key() {
    local key="$1"
    local tmp
    tmp="$(mktemp)"
    if [[ -f .env ]]; then
        grep -v '^OPENAI_API_KEY=' .env >"$tmp" || true
    fi
    printf 'OPENAI_API_KEY=%s\n' "$key" >>"$tmp"
    mv "$tmp" .env
    chmod 600 .env
}

why_uv_sync() {
    printf "\n  ${TURMERIC_DIM}Why this step${RESET}\n"
    printf "  ${GRAY}uv sync installs pinned Python deps (FastAPI, Chroma, langchain-openai)${RESET}\n"
    printf "  ${GRAY}into a local .venv so the app and agent match the repo lockfile.${RESET}\n"
    printf "  ${GRAY}You need this before ${BOLD}uv run python app.py${RESET}${GRAY}.${RESET}\n\n"
}

why_api_key() {
    printf "\n  ${TURMERIC_DIM}Why this step${RESET}\n"
    printf "  ${GRAY}Chat and embeddings go to OpenAI (gpt-4o-mini / text-embedding-3-small).${RESET}\n"
    printf "  ${GRAY}The key is stored in ${BOLD}.env${RESET}${GRAY} (gitignored). Never put it in log notes.${RESET}\n\n"
}

# ---- run ---------------------------------------------------------------------
banner "EDITH installer" "TF Serving deploy log · OpenAI gpt-4o-mini"

# 1. OS detect
step "Checking your machine"
OS="$(uname -s)"
case "$OS" in
    Darwin) info "macOS $(sw_vers -productVersion 2>/dev/null || echo "?")" ;;
    Linux)  info "Linux $(uname -r)" ;;
    *)      warn "Unsupported OS: $OS (script will try to continue)" ;;
esac
ok "OK"

# 2. uv (Python package manager)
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

# 3. Sync Python dependencies
step "Python dependencies (uv sync)"
if ! need_cmd uv; then
    warn "uv not available — cannot sync. Install uv, then run: ${BOLD}uv sync${RESET}"
else
    why_uv_sync
    if confirm "Run uv sync now (download & install Python packages)?"; then
        uv sync
        ok "Dependencies resolved · .venv ready"
    else
        warn "Skipped. From the repo root run: ${BOLD}uv sync${RESET}"
    fi
fi

# 4. OpenAI API key
step "OpenAI API key"
if env_has_openai_key; then
    ok ".env already has OPENAI_API_KEY"
elif [[ -n "${OPENAI_API_KEY:-}" ]]; then
    write_openai_key "$OPENAI_API_KEY"
    ok "Wrote OPENAI_API_KEY from the environment into .env"
else
    why_api_key
    if confirm "Store an OpenAI API key in .env now?"; then
        printf "  ${GRAY}Paste key (hidden, not echoed):${RESET} "
        read -rs KEY || KEY=""
        printf "\n"
        if [[ -z "$KEY" ]]; then
            warn "Empty key — skipped. Copy .env.example to .env and set OPENAI_API_KEY."
        else
            write_openai_key "$KEY"
            ok "Saved to .env (mode 600)"
        fi
        unset KEY
    else
        warn "Skipped. Copy .env.example to .env and set OPENAI_API_KEY."
    fi
fi

# ---- summary -----------------------------------------------------------------
echo
hr
ok "Installer finished."
banner "EDITH is ready" "open http://localhost:8000 once the app is running"
echo
printf "  ${BOLD}Run EDITH:${RESET}\n"
printf "    ${TURMERIC}uv run python app.py${RESET}\n"
printf "    then open ${TURMERIC}http://localhost:8000${RESET}\n\n"
printf "  ${BOLD}Environment knobs (optional):${RESET}\n"
printf "    OPENAI_API_KEY              required (in .env)\n"
printf "    EDITH_OPENAI_CHAT_MODEL     default: gpt-4o-mini\n"
printf "    EDITH_OPENAI_EMBED_MODEL    default: text-embedding-3-small\n"
printf "    EDITH_OPENAI_MAX_TOKENS     default: 700\n"
printf "    EDITH_SEARCH_TOP_K          default: 6\n"
printf "    EDITH_YES=1                 non-interactive (auto-yes to prompts)\n\n"
printf "${TURMERIC_DIM}Built with care by Ramarao Bikkina · https://bikkinavercel.app${RESET}\n\n"
