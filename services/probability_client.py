"""Optional measured likelihood. Uncalibrated measurements never alter risk scores."""
from __future__ import annotations

import asyncio
import logging
import os

import httpx

from services.schemas import TokenProbabilityResult
from services.task_log import record_task_event


logger = logging.getLogger(__name__)
PROBABILITY_ENABLED = os.getenv("PROBABILITY_ENABLED", "false").lower() in {"true", "1", "yes"}
PROBABILITY_BASE_URL = os.getenv("PROBABILITY_BASE_URL", "http://127.0.0.1:8091").rstrip("/")
PROBABILITY_TIMEOUT = float(os.getenv("PROBABILITY_TIMEOUT", "600"))
PROBABILITY_429_RETRIES = max(0, int(os.getenv("PROBABILITY_429_RETRIES", "2")))
PROBABILITY_429_BACKOFF = max(0.0, float(os.getenv("PROBABILITY_429_BACKOFF", "0.25")))

_http_client: httpx.AsyncClient | None = None


async def start_probability_client() -> None:
    """在应用启动时建立复用的评分服务 HTTP 连接池。"""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(PROBABILITY_TIMEOUT, connect=5.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
        )


async def close_probability_client() -> None:
    global _http_client
    if _http_client is not None:
        await _http_client.aclose()
    _http_client = None


async def _post_score(client: httpx.AsyncClient, text: str) -> dict:
    url = f"{PROBABILITY_BASE_URL}/score"
    for attempt in range(PROBABILITY_429_RETRIES + 1):
        response = await client.post(url, json={"text": text})
        if response.status_code == 429 and attempt < PROBABILITY_429_RETRIES:
            retry_after = response.headers.get("retry-after")
            delay = PROBABILITY_429_BACKOFF * (attempt + 1)
            if retry_after:
                try:
                    delay = min(float(retry_after), max(PROBABILITY_429_BACKOFF * 4, 2.0))
                except ValueError:
                    pass
            if delay > 0:
                await asyncio.sleep(delay)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("CPU scorer remained busy after retries")


async def measure_probability(text: str, *, task_id: str | None = None) -> dict:
    if not PROBABILITY_ENABLED:
        return {"status": "disabled", "used_in_risk_score": False}
    record_task_event(task_id, "scan.probability.start", status="running")
    try:
        if _http_client is not None:
            payload = await _post_score(_http_client, text)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(PROBABILITY_TIMEOUT, connect=5)) as client:
                payload = await _post_score(client, text)
        measured = TokenProbabilityResult.model_validate(payload).model_dump()
        record_task_event(task_id, "scan.probability.finish", status="success", details={
            "model": measured["model"], "scored_tokens": measured["scored_tokens"],
            "nll": measured["nll"], "perplexity": measured["perplexity"],
            "elapsed_seconds": measured["elapsed_seconds"], "used_in_risk_score": False,
        })
        return {"status": "measured", "used_in_risk_score": False, **measured}
    except Exception as exc:
        # Never log source text or invent a substitute PPL when unavailable/busy.
        logger.warning("task=%s original_text_scoring_failed error_type=%s", task_id or "-", type(exc).__name__)
        record_task_event(task_id, "scan.probability.failure", status="failed",
                          details={"error_type": type(exc).__name__})
        return {"status": "unavailable", "used_in_risk_score": False, "error_type": type(exc).__name__}
