import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler

console = Console()

load_dotenv(Path(__file__).resolve().parent / ".env")


def setup_logging() -> logging.Logger:
    level_name = os.environ.get("EDITH_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, console=console)],
    )
    return logging.getLogger("EDITH")


log = setup_logging()


def project_root() -> Path:
    return Path(__file__).resolve().parent


def env_str(key: str, default: str) -> str:
    v = os.environ.get(key)
    return v.strip() if v and v.strip() else default


def openai_api_key() -> str:
    """OPENAI_API_KEY or EDITH_OPENAI_API_KEY from env / .env. Never log this."""
    for key in ("EDITH_OPENAI_API_KEY", "OPENAI_API_KEY"):
        v = os.environ.get(key)
        if v and v.strip():
            return v.strip()
    return ""


def require_openai_key() -> str:
    k = openai_api_key()
    if not k:
        raise RuntimeError(
            "Missing OpenAI API key. Copy .env.example to .env and set OPENAI_API_KEY."
        )
    if not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = k
    return k


def env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip(), 10)
    except ValueError:
        return default


def normalize_python_version(raw: str | None) -> str:
    if not raw or not str(raw).strip():
        return ""
    s = re.sub(r"\s+", "", str(raw).lower())
    s = s.replace("python", "").replace("py", "")
    s = s.replace("_", ".")
    m = re.search(r"(\d+)\.(\d+)", s)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    m = re.search(r"^(\d)(\d{2})$", s)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return ""


def normalize_tensorflow_version(raw: str | None) -> str:
    if not raw or not str(raw).strip():
        return ""
    s = re.sub(r"\s+", "", str(raw).lower())
    m = re.match(r"tf[_\-]?(\d)(\d+)$", s)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    m = re.search(r"(\d+)\.(\d+)", s)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    m = re.match(r"^(\d{3})$", s)
    if m:
        d = m.group(1)
        return f"{d[0]}.{d[1:]}"
    return ""


def infer_python_from_text(text: str) -> str:
    if not text:
        return ""
    t = text.lower()
    for pat in (
        r"python\s*(\d+)\.(\d+)",
        r"py(\d+)\.(\d+)",
        r"py(\d)(\d{2})\b",
    ):
        m = re.search(pat, t)
        if m:
            if len(m.groups()) == 2:
                return f"{int(m.group(1))}.{int(m.group(2))}"
    return ""


DEPLOY_STATUS_VALUES = ("not_deployed", "sent_for_deployment", "deployed")
DEPLOY_STATUS_LABELS = {
    "not_deployed": "Not Deployed",
    "sent_for_deployment": "Sent for deployment",
    "deployed": "Deployed",
}


def normalize_deploy_status(raw) -> str:
    """Map free-form / legacy values into canonical DEPLOY_STATUS_VALUES.

    Returns '' for unknown."""
    if raw is None:
        return ""
    if isinstance(raw, bool):
        return "deployed" if raw else "not_deployed"
    s = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if not s or s in ("unknown", "none", "null"):
        return ""
    if s in ("deployed", "yes", "true", "live", "prod"):
        return "deployed"
    if s in ("not_deployed", "no", "false", "undeployed"):
        return "not_deployed"
    if s in (
        "sent_for_deployment",
        "sent",
        "pending",
        "queued",
        "in_progress",
        "in_review",
        "awaiting_deploy",
        "ready_for_deploy",
    ):
        return "sent_for_deployment"
    if s in DEPLOY_STATUS_VALUES:
        return s
    return ""


def deploy_status_label(value) -> str:
    canon = normalize_deploy_status(value)
    return DEPLOY_STATUS_LABELS.get(canon, "Unknown")


def infer_tensorflow_from_text(text: str) -> str:
    if not text:
        return ""
    t = text.lower()
    m = re.search(r"tensorflow\s*(\d+)\.(\d+)", t)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    m = re.search(r"tf[_\-]?(\d{3})(?!\d)", t)
    if m:
        d = m.group(1)
        return f"{d[0]}.{d[1:]}"
    m = re.search(r"tf[_\-]?(\d)(\d{2})\b", t)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    m = re.search(r"\b(\d)\.(\d{2})\b", t)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    return ""
