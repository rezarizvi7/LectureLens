"""Optional LLM pass that removes false-positive exam alerts.

Off by default. Enable with LECTURELENS_ALERTS__LLM_PROVIDER=anthropic and install the
extra: `uv sync --extra llm`. The key comes from ANTHROPIC_API_KEY (env or .env); without
one, the SDK falls back to an `ant auth login` profile. Any failure here is logged and
the phrase-based alerts are kept unchanged: the LLM can only ever remove alerts.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from lecturelens.config import AlertSettings

log = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("anthropic",)
BATCH_SIZE = 20
MAX_TOKENS = 4096
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = (
    "You review moments from a university lecture transcript that a keyword filter flagged "
    "as possible exam hints. For each item decide whether the instructor is signalling that "
    "content will be assessed or is especially important to learn (exam, test, quiz, "
    "midterm, final, 'make sure you know', 'this is important'). Mark it false when the "
    "keyword is incidental, for example 'an important figure in history', a student asking "
    "an unrelated question, or logistics with no content to study. Give a short reason "
    "naming what the student should study when relevant."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "exam_relevant": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "exam_relevant", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def _make_client(api_key: str | None):
    """Isolated so tests can monkeypatch it."""
    import anthropic

    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _prompt(batch: list[dict[str, Any]]) -> str:
    lines = ["Flagged moments (id, timestamp seconds, matched phrases, context):"]
    for a in batch:
        lines.append(
            json.dumps(
                {
                    "id": a["id"],
                    "t": round(a["start"], 1),
                    "phrases": a["phrases"],
                    "context": a["context"],
                },
                ensure_ascii=False,
            )
        )
    lines.append("Return one item per id.")
    return "\n".join(lines)


def _ask(client, batch: list[dict[str, Any]], cfg: AlertSettings) -> dict[int, dict]:
    response = client.beta.messages.create(
        model=cfg.llm_model,
        max_tokens=MAX_TOKENS,
        betas=[FALLBACK_BETA],
        fallbacks="default",  # a safety-classifier decline is retried on a fallback model
        system=SYSTEM_PROMPT,
        output_config={
            "effort": "low",  # simple classification
            "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
        },
        messages=[{"role": "user", "content": _prompt(batch)}],
    )
    if response.stop_reason == "refusal":
        log.warning("LLM declined to review %d alerts; keeping them", len(batch))
        return {}
    text = next((b.text for b in response.content if b.type == "text"), "")
    items = json.loads(text)["items"]
    ids = {a["id"] for a in batch}
    return {
        int(it["id"]): {"exam_relevant": bool(it["exam_relevant"]), "reason": it["reason"]}
        for it in items
        if int(it["id"]) in ids
    }


def review_alerts(
    alerts: list[dict[str, Any]], cfg: AlertSettings, api_key: str | None = None
) -> dict[int, dict] | None:
    """Return {alert_id: {exam_relevant, reason}} or None if the LLM pass is unavailable."""
    provider = (cfg.llm_provider or "").lower()
    if provider not in SUPPORTED_PROVIDERS:
        log.warning(
            "alerts.llm_provider=%r is not supported (choose from %s); skipping LLM pass",
            cfg.llm_provider,
            ", ".join(SUPPORTED_PROVIDERS),
        )
        return None
    try:
        import anthropic
    except ImportError:
        log.warning("LLM pass needs the extra: uv sync --extra llm; skipping")
        return None

    client = _make_client(api_key)
    verdicts: dict[int, dict] = {}
    for i in range(0, len(alerts), BATCH_SIZE):
        batch = alerts[i : i + BATCH_SIZE]
        try:
            verdicts.update(_ask(client, batch, cfg))
        except anthropic.AuthenticationError:
            log.error("LLM pass: invalid or missing ANTHROPIC_API_KEY; keeping all alerts")
            return None
        except anthropic.PermissionDeniedError as e:
            log.error("LLM pass: permission denied (%s); keeping all alerts", e.message)
            return None
        except anthropic.NotFoundError:
            log.error("LLM pass: model %r not found; keeping all alerts", cfg.llm_model)
            return None
        except anthropic.RateLimitError:
            log.warning("LLM pass: rate limited after retries; unreviewed alerts are kept")
            break
        except anthropic.APIStatusError as e:
            log.warning("LLM pass: API error %s; unreviewed alerts are kept", e.status_code)
            break
        except anthropic.APIConnectionError:
            log.warning("LLM pass: network error; unreviewed alerts are kept")
            break
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            log.warning("LLM pass: unexpected response (%s); batch kept unreviewed", e)
    return verdicts
