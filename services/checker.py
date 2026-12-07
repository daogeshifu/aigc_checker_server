from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.request
import uuid
from typing import Optional

try:
    import httpx
except ImportError:  # pragma: no cover - fallback for minimal local env
    httpx = None

from services.aggregate import QWEN_SCORE_WEIGHT, aggregate_document, score_chunk
from services.calibration import apply_document_calibration
from services.concurrency import bounded_concurrency
from services.azure_client import create_azure_client, request_options as azure_request_options
from services.features import extract_chunk_features, extract_document_features
from services.judges import judge_chunk_with_qwen
from services.ollama_client import OLLAMA_DEFAULT_MODEL
from services.model_client import DETECTION_PROVIDER, default_model, rewrite_model, generate_text, request_concurrency_limit
from services.preprocess import (
    CHUNK_MAX_CHARS, CHUNK_MIN_CHARS, CHUNK_TARGET_CHARS, chunk_text, clean_text, detect_genre, detect_language,
    judgment_text,
)
from services.probability_client import measure_probability
from services.prompts import (
    REDUCE_PERTURB_SYSTEM_PROMPT,
    REDUCE_SEMANTIC_REWRITE_SYSTEM_PROMPT,
    REMOTE_REVIEW_SYSTEM_PROMPT,
)
from services.schemas import ReduceRewriteResult, RemoteReviewResult, RewriteDraftResult
from services.task_log import record_task_event


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

ENGINE_VERSION = "2.4.0"
API_SOURCE = os.getenv("API_SOURCE", DETECTION_PROVIDER).lower()
SUPPORTED_API_SOURCES = {"ollama", "bailian", "azure", "openrouter"}
SCAN_API_SOURCE = DETECTION_PROVIDER
AZURE_DEFAULT_MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT") or os.getenv("AZURE_DEPLOYMENT") or "gpt-4o"
AZURE_REWRITE_DEPLOYMENT = os.getenv("AZURE_REWRITE_DEPLOYMENT", AZURE_DEFAULT_MODEL)
OPENROUTER_DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen-plus")
OPENROUTER_REWRITE_MODEL = os.getenv("OPENROUTER_REWRITE_MODEL", OPENROUTER_DEFAULT_MODEL)
OLLAMA_REWRITE_NUM_CTX = int(os.getenv("OLLAMA_REWRITE_NUM_CTX", "4096"))
OLLAMA_REWRITE_NUM_PREDICT = int(os.getenv("OLLAMA_REWRITE_NUM_PREDICT", "1024"))
# 不再在源码中硬编码公网代理地址与凭据；走 OPENROUTER_SEND_MODE=proxy 时必须由 .env 显式配置。
PROXY_BASE_URL = os.getenv("PROXY_BASE_URL", "").strip().rstrip("/")
PROXY_TOKEN = os.getenv("PROXY_TOKEN", "").strip()
PRO_REVIEW_SOURCE = "azure"
# Ignore legacy OpenRouter review model IDs; Azure requires a deployment name.
PRO_REVIEW_MODEL = os.getenv("AZURE_REVIEW_DEPLOYMENT") or (
    os.getenv("PRO_REVIEW_MODEL") if os.getenv("PRO_REVIEW_SOURCE", "azure").lower() == "azure" else None
) or AZURE_DEFAULT_MODEL
OPENROUTER_EXCLUDE_REASONING = os.getenv("OPENROUTER_EXCLUDE_REASONING", "true").lower() not in {"false", "0", "no"}
# 远端二审全局开关，设为 false/0/no 可临时关闭，不影响本地检测流程
REMOTE_REVIEW_ENABLED = os.getenv("REMOTE_REVIEW_ENABLED", "true").lower() not in {"false", "0", "no"}
# 分块语义改写触发阈值：超长文档按高风险分块改写，防止单次 JSON 输出截断。
REDUCE_CHUNKED_THRESHOLD = int(os.getenv("REDUCE_CHUNKED_THRESHOLD", "2400"))
REDUCE_MIN_LENGTH_RATIO = float(os.getenv("REDUCE_MIN_LENGTH_RATIO", "0.55"))
REDUCE_TRUNCATION_GUARD_MIN_CHARS = int(os.getenv("REDUCE_TRUNCATION_GUARD_MIN_CHARS", "400"))
PROBABILITY_PARALLEL_WITH_CHUNKS = os.getenv("PROBABILITY_PARALLEL_WITH_CHUNKS", "true").lower() not in {"false", "0", "no"}

_azure_client = None
_openrouter_client = None
_proxy_http_client = None


def _clamp(value: float, low: float, high: float) -> float:
    """将 value 限定在 [low, high] 区间内。"""
    return max(low, min(high, value))


def new_task_id(prefix: str) -> str:
    """生成简短任务 ID，便于串联 API 请求全链路日志。"""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _log_task(task_id: str | None, step: str, **fields) -> None:
    """统一输出结构化任务日志。"""
    payload = " ".join(f"{key}={value}" for key, value in fields.items())
    if payload:
        logger.info("task=%s step=%s %s", task_id or "-", step, payload)
    else:
        logger.info("task=%s step=%s", task_id or "-", step)
    record_task_event(task_id, step, details=fields)


def _normalize_api_source(source: str | None) -> str:
    """规范化请求来源，未知值回退为默认来源。"""
    normalized = (source or API_SOURCE).lower()
    return normalized if normalized in SUPPORTED_API_SOURCES else API_SOURCE


def _resolve_scan_model(requested_api_source: str, requested_model: str | None) -> str:
    """提供方由服务器配置决定；仅同提供方请求可覆盖模型名。"""
    if requested_api_source == SCAN_API_SOURCE and requested_model:
        return requested_model
    return default_model()


def _review_model_for(source: str) -> str:
    """复核固定使用 Azure deployment，不读取 OpenRouter 模型配置。"""
    return PRO_REVIEW_MODEL


def _semantic_rewrite_attempts() -> list[tuple[str, str]]:
    """返回深度语义改写的提供方顺序：先 Azure，再 OpenRouter。"""
    return [
        ("azure", AZURE_REWRITE_DEPLOYMENT),
        ("openrouter", OPENROUTER_REWRITE_MODEL),
    ]


def _resolve_perturb_model(requested_api_source: str, requested_model: str | None) -> str:
    """表达扰动跟随检测提供方，百炼模式无需 Ollama。"""
    if requested_api_source == SCAN_API_SOURCE and requested_model:
        return requested_model
    return rewrite_model()


def _get_azure_client():
    """复用微软直连客户端；默认 v1，未配置凭据时返回 None。"""
    global _azure_client
    # 已初始化则直接复用，避免重复创建连接
    if _azure_client is not None:
        return _azure_client

    _azure_client = create_azure_client()
    return _azure_client


async def close_azure_client():
    global _azure_client
    if _azure_client is not None:
        await _azure_client.close()
    _azure_client = None


async def close_remote_clients():
    """在应用退出时统一关闭 Azure、OpenRouter 与代理 HTTP 连接池。"""
    global _openrouter_client, _proxy_http_client
    await close_azure_client()
    if _openrouter_client is not None:
        await _openrouter_client.close()
    _openrouter_client = None
    if _proxy_http_client is not None:
        await _proxy_http_client.aclose()
    _proxy_http_client = None


def _get_openrouter_client():
    """获取 OpenRouter 异步客户端（单例模式），未配置 API Key 时返回 None。"""
    global _openrouter_client
    if _openrouter_client is not None:
        return _openrouter_client

    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key or openrouter_key.startswith(("replace_", "REPLACE_")):
        return None

    from openai import AsyncOpenAI

    # OpenRouter 使用兼容 OpenAI 的接口，仅替换 base_url
    _openrouter_client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
    return _openrouter_client


def _get_proxy_http_client():
    global _proxy_http_client
    if _proxy_http_client is None and httpx is not None:
        _proxy_http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
    return _proxy_http_client


async def _send_by_proxy(messages: list, model: str) -> str:
    """通过内部代理转发请求到 OpenRouter，返回模型的原始文本响应。

    优先复用 httpx 异步连接池，若未安装则退回到标准库 urllib（阻塞线程）。
    """
    if not PROXY_BASE_URL or not PROXY_TOKEN or PROXY_TOKEN.startswith(("replace_", "REPLACE_")):
        raise RuntimeError("OpenRouter 代理未配置（缺少 PROXY_BASE_URL 或 PROXY_TOKEN）")
    url = f"{PROXY_BASE_URL}/api/chats/openrouter/{model}"
    payload = {
        "messages": messages,
        "token": PROXY_TOKEN,
        "version": 0,
    }
    if httpx is not None:
        client = _get_proxy_http_client()
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
    else:
        # 回退到 urllib，需借助线程池以避免阻塞事件循环
        data = await asyncio.to_thread(_send_by_proxy_via_urllib, url, payload)
    # errno != 0 表示代理服务本身返回了业务错误
    if data.get("errno") != 0:
        raise RuntimeError(f"Proxy error: {data.get('message', 'unknown error')}")
    return data["re"]


def _send_by_proxy_via_urllib(url: str, payload: dict) -> dict:
    """urllib 同步实现的代理请求，在线程池中调用，避免阻塞异步事件循环。"""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw)


def _extract_json(text: str) -> dict:
    """从字符串中提取 JSON 对象，先直接解析，失败后用正则提取第一个 {...} 块再解析。"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 模型有时会在 JSON 前后附加解释性文字，用正则兜底提取花括号内容
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _strip_html(text: str) -> str:
    """去掉模型偶发返回的 HTML 标签，避免污染最终改写文本。"""
    cleaned = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _normalize_reduce_changes(changes) -> list[dict]:
    """宽松规范化 changes，兼容字符串列表和宽松字典结构。"""
    normalized: list[dict] = []
    if not isinstance(changes, list):
        return normalized

    for item in changes[:8]:
        if isinstance(item, dict):
            normalized.append(
                {
                    "original": str(item.get("original") or item.get("before") or ""),
                    "revised": str(item.get("revised") or item.get("after") or ""),
                    "reason": str(item.get("reason") or item.get("detail") or item.get("type") or ""),
                }
            )
            continue
        if isinstance(item, str):
            normalized.append(
                {
                    "original": "",
                    "revised": "",
                    "reason": item.strip(),
                }
            )
    return normalized


def _normalize_rewrite_draft(raw: dict, original_content: str) -> dict:
    """将模型返回的宽松改写结果压缩成最小草稿结构：reduced + changes。"""
    if not isinstance(raw, dict):
        raise ValueError("rewrite draft must be a dict")

    reduced_text = ""
    for key in ("reduced", "rewrite", "content", "text", "output"):
        candidate = raw.get(key)
        if isinstance(candidate, str) and candidate.strip():
            reduced_text = candidate
            break

    return {
        "reduced": _strip_html(reduced_text) if reduced_text else original_content,
        "changes": _normalize_reduce_changes(raw.get("changes")),
    }


def _normalize_compare_text(text: str) -> str:
    """生成宽松比较串，便于判断一句话是否已经存在于另一版本文本中。"""
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())


def _split_text_units(text: str) -> list[str]:
    """按句子或独立行拆分文本，兼容中英文和列表型输出。"""
    units: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        parts = re.split(r"(?<=[。！？!?\.])\s+", block)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                units.append(cleaned)
    return units


def _detail_score(sentence: str) -> int:
    """估算句子的细节密度，用于挑选更像人类写作的锚点句。"""
    score = 0
    if re.search(r"\d", sentence):
        score += 3
    if re.search(r"%|[$¥€]|kg|km|ms|mb|gb|q[1-4]\b", sentence, re.IGNORECASE):
        score += 2
    if re.search(r"[“”\"'‘’()（）:/-]", sentence):
        score += 1
    if len(re.findall(r"\b[A-Z][a-z]+\b", sentence)) >= 2:
        score += 1
    return score


def _select_detail_anchors(text: str, limit: int = 2) -> list[str]:
    """从原文中提取带数字/细节的锚点句，用于规则注入。"""
    ranked = sorted(
        ((sentence, _detail_score(sentence)) for sentence in _split_text_units(text)),
        key=lambda item: item[1],
        reverse=True,
    )
    anchors: list[str] = []
    for sentence, score in ranked:
        if score <= 0:
            continue
        if len(sentence) < 18 or len(sentence) > 260:
            continue
        anchors.append(sentence)
        if len(anchors) >= limit:
            break
    return anchors


def _prefix_changes(step_label: str, changes: list[dict], limit: int = 8) -> list[dict]:
    """给 changes 增加步骤前缀，便于追踪是哪一步做了修改。"""
    prefixed: list[dict] = []
    for item in changes[:limit]:
        prefixed.append(
            {
                "original": item.get("original", ""),
                "revised": item.get("revised", ""),
                "reason": f"{step_label}: {item.get('reason', '').strip()}".strip(": "),
            }
        )
    return prefixed


async def _call_azure_json(system_prompt: str, user_prompt: str, deployment_name: str, purpose: str, task_id: str | None = None) -> dict:
    """调用 Azure OpenAI Chat Completions JSON 模式。

    Azure `model` 参数应传 deployment name，而不是公共模型 ID。
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    _log_task(task_id, "provider.azure.call", purpose=purpose, deployment=deployment_name,
              api_mode=os.getenv("AZURE_API_MODE", "v1"))
    try:
        client = _get_azure_client()
        if not client:
            raise RuntimeError("Azure 未配置")
        response = await client.chat.completions.create(
            model=deployment_name,
            messages=messages,
            **azure_request_options(purpose),
        )
        choice = response.choices[0]
        content = choice.message.content
        if choice.finish_reason == "length" or not isinstance(content, str) or not content.strip():
            raise ValueError("Azure 未返回完整的最终 JSON")
        result = _extract_json(content)
    except Exception as exc:
        _log_task(
            task_id,
            "provider.azure.failure",
            purpose=purpose,
            deployment=deployment_name,
            error_type=type(exc).__name__,
        )
        raise
    _log_task(task_id, "provider.azure.success", purpose=purpose, deployment=deployment_name)
    return result


async def _call_openrouter_json(system_prompt: str, user_prompt: str, model_id: str, purpose: str, task_id: str | None = None) -> dict:
    """调用 OpenRouter Chat Completions JSON 模式。

    OpenRouter `model` 参数应传公开 model ID，例如 `qwen/qwen-plus`。
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    send_mode = os.getenv("OPENROUTER_SEND_MODE", "self").lower()
    if send_mode == "proxy":
        _log_task(task_id, "provider.openrouter.proxy_call", purpose=purpose, model=model_id)
        try:
            result = _extract_json(await _send_by_proxy(messages, model_id))
        except Exception as exc:
            _log_task(
                task_id,
                "provider.openrouter.failure",
                purpose=purpose,
                model=model_id,
                error_type=type(exc).__name__,
            )
            raise
        _log_task(task_id, "provider.openrouter.success", purpose=purpose, model=model_id)
        return result

    request_kwargs = {
        "model": model_id,
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "extra_headers": {
            "HTTP-Referer": "https://aigcchecker.com",
            "X-Title": "AIGC Checker Detection Engine",
        },
    }
    if OPENROUTER_EXCLUDE_REASONING:
        request_kwargs["extra_body"] = {"reasoning": {"exclude": True}}

    _log_task(task_id, "provider.openrouter.call", purpose=purpose, model=model_id)
    client = _get_openrouter_client()
    if not client:
        _log_task(
            task_id,
            "provider.openrouter.failure",
            purpose=purpose,
            model=model_id,
            error_type="RuntimeError",
        )
        raise RuntimeError("OpenRouter 未配置")
    try:
        response = await client.chat.completions.create(**request_kwargs)
        result = _extract_json(response.choices[0].message.content)
    except Exception as exc:
        _log_task(
            task_id,
            "provider.openrouter.failure",
            purpose=purpose,
            model=model_id,
            error_type=type(exc).__name__,
        )
        raise
    _log_task(task_id, "provider.openrouter.success", purpose=purpose, model=model_id)
    return result


def _build_semantic_rewrite_prompt(content: str, detection_result: dict) -> str:
    """构建深度语义改写 Prompt，聚焦高风险分块和文档统计特征。"""
    doc_features = detection_result.get("document_features", {})

    risk_chunks = sorted(
        [c for c in detection_result.get("chunks", []) if c.get("ai_score", 0) >= 40],
        key=lambda c: c.get("ai_score", 0),
        reverse=True,
    )[:8]
    chunk_payload = [
        {"chunk_id": c["chunk_id"], "ai_score": c["ai_score"], "label": c["label"], "text": c["text"]}
        for c in risk_chunks
    ]

    feature_targets = []
    if doc_features.get("burstiness", 1.0) < 0.3:
        feature_targets.append("句长过于均匀（burstiness 低），需在段落中插入短句（≤10字）或超长句（≥40字）")
    if (doc_features.get("sentence_length_std") or 0.0) < 8:
        feature_targets.append("句长标准差过小，需主动制造长短句混搭，拉大标准差")
    if doc_features.get("repeated_ngram_ratio", 0.0) > 0.05:
        feature_targets.append("存在重复短语（n-gram 重复率高），需替换同义或近义表达")
    if doc_features.get("lexical_diversity", 1.0) < 0.55:
        feature_targets.append("词汇多样性不足，需丰富用词，减少同一词汇反复出现")
    if doc_features.get("connector_density", 0.0) > 0.07:
        feature_targets.append("连接词过密（因此/然而/总之/首先/其次），需删减 50% 以上")
    if not feature_targets:
        feature_targets.append("整体指标尚可，做轻度去模板化处理即可")

    targets_str = "\n".join(f"- {t}" for t in feature_targets)
    return (
        f"原文 AI 概率: {detection_result.get('ai_probability')}\n"
        f"文体: {detection_result.get('analysis', {}).get('genre')}\n"
        f"统计特征改写目标:\n{targets_str}\n"
        f"需改写分块（score≥40，按风险降序，共 {len(chunk_payload)} 个）: "
        f"{json.dumps(chunk_payload, ensure_ascii=False)}\n\n"
        f"原始文本:\n{content}"
    )


def _build_perturb_prompt(original_content: str, rewritten_text: str, detection_result: dict) -> str:
    """构建 Ollama 扰动 Prompt，要求在现有改写稿上继续打散表达。"""
    analysis = detection_result.get("analysis", {})
    return (
        f"文体: {analysis.get('genre')}\n"
        f"目标:\n"
        f"- 打乱段首和句长节奏，避免连续同长度句子\n"
        f"- 弱化列表感、总结腔、模板化连接词\n"
        f"- 保留原文中的数字、专有名词、时间和业务约束\n\n"
        f"原文（仅作事实校对，不要照抄）:\n{original_content}\n\n"
        f"当前改写稿（在此基础上继续扰动）:\n{rewritten_text}\n\n"
        "只输出最终文本。"
    )


def _length_retained(original_text: str, candidate_text: str) -> bool:
    """防止中长文输出截断导致改写稿丢失大片内容（短文允许精炼表达）。"""
    orig_len = len(clean_text(original_text))
    cand_len = len(clean_text(candidate_text))
    if orig_len == 0:
        return cand_len > 0
    if orig_len < REDUCE_TRUNCATION_GUARD_MIN_CHARS:
        return cand_len > 0
    return cand_len >= max(40, int(orig_len * REDUCE_MIN_LENGTH_RATIO))


def _collapse_list_style(text: str, language: str | None = None) -> tuple[str, list[dict]]:
    """将过度整齐的短句列表合并为更自然的段落节奏，按语种匹配标点。"""
    lines = [line.strip(" -\t") for line in text.splitlines() if line.strip()]
    if len(lines) < 4:
        return text, []
    short_lines = [line for line in lines if len(line.split()) <= 18 and len(line) <= 120]
    if len(short_lines) < max(3, len(lines) - 1):
        return text, []

    lang = language or detect_language(text)
    joiner, period = ("；", "。") if lang == "zh" else ("; ", ".")
    merged = []
    buffer: list[str] = []
    for line in lines:
        buffer.append(line.rstrip(".;。；"))
        if len(buffer) == 2:
            merged.append(joiner.join(buffer) + period)
            buffer = []
    if buffer:
        merged.append(buffer[0] if buffer[0].endswith((".", "!", "?", "。", "！", "？")) else buffer[0] + period)

    updated = "\n\n".join(merged).strip()
    if not updated or updated == text.strip():
        return text, []
    return updated, [
        {
            "original": text[:120],
            "revised": updated[:120],
            "reason": "将整齐列表感合并为更自然的段落节奏",
        }
    ]


def _extract_fact_tokens(sentence: str) -> list[str]:
    """提取句中的数字、日期、百分比与编号等核心事实锚点。"""
    return re.findall(r"\d+(?:[.,:/-]\d+)*%?", sentence)


def _inject_detail_anchors(original_text: str, rewritten_text: str, language: str | None = None) -> tuple[str, list[dict]]:
    """仅在核心数字/事实细节确实丢失时才补回锚点句，避免已意译保留的句子被重复追加到文末。"""
    anchors = _select_detail_anchors(original_text, limit=2)
    if not anchors:
        return rewritten_text, []

    rewritten_norm = _normalize_compare_text(rewritten_text)
    missing: list[str] = []
    for sentence in anchors:
        if _normalize_compare_text(sentence) in rewritten_norm:
            continue
        facts = _extract_fact_tokens(sentence)
        # 若该锚点句中的关键数字/编号在改写稿里均已保留，说明模型已意译保留事实，不再冗余追加。
        if facts and all(token in rewritten_text for token in facts):
            continue
        missing.append(sentence)
    if not missing:
        return rewritten_text, []

    lang = language or detect_language(rewritten_text)
    period = "。" if lang == "zh" else "."
    sep = "" if lang == "zh" else " "
    updated = rewritten_text.rstrip()
    if updated and not updated.endswith((".", "!", "?", "。", "！", "？")):
        updated += period
    updated = f"{updated}\n\n{sep.join(missing)}".strip()
    return updated, [
        {
            "original": "",
            "revised": missing_sentence,
            "reason": "补回原文中的数字或具体细节锚点",
        }
        for missing_sentence in missing
    ]


def _rule_injection_step(original_text: str, current_text: str, language: str | None = None) -> dict:
    """规则注入：恢复缺失的细节锚点并按语种削弱列表化表达。"""
    updated_text = current_text
    changes: list[dict] = []
    lang = language or detect_language(current_text)

    collapsed_text, collapse_changes = _collapse_list_style(updated_text, language=lang)
    if collapse_changes:
        updated_text = collapsed_text
        changes.extend(collapse_changes)

    anchored_text, detail_changes = _inject_detail_anchors(original_text, updated_text, language=lang)
    if detail_changes:
        updated_text = anchored_text
        changes.extend(detail_changes)

    return {
        "name": "rule_injection",
        "provider": "rules",
        "model": "deterministic",
        "applied": updated_text != current_text,
        "text": updated_text,
        "changes": _prefix_changes("规则注入", changes),
    }


def _build_remote_review_prompt(content: str, detection_result: dict) -> str:
    """Blind review with a high-risk chunk, a disputed chunk and representative spans."""
    chunks = detection_result.get("chunks", [])
    selected = []
    if chunks:
        candidates = [
            max(chunks, key=lambda c: c["ai_score"]),
            max(chunks, key=lambda c: abs(c.get("score_breakdown", {}).get("qwen_score", 0) - c.get("score_breakdown", {}).get("feature_score", 0))),
            chunks[0], chunks[len(chunks) // 2], chunks[-1],
        ]
        seen = set()
        for chunk in candidates:
            if chunk["chunk_id"] not in seen:
                selected.append({"chunk_id": chunk["chunk_id"], "text": judgment_text(chunk["text"])})
                seen.add(chunk["chunk_id"])
            if len(selected) == 4:
                break
    # Local scores are deliberately omitted to reduce anchoring.
    return json.dumps({
        "genre": detection_result.get("analysis", {}).get("genre"),
        "representative_chunks": selected,
        "content": judgment_text(content),
    }, ensure_ascii=False)


def _should_trigger_remote_review(result: dict, plan: str, can_remote_review: bool) -> tuple[bool, str]:
    """判断是否需要触发 Pro 远端二审，返回 (是否触发, 触发原因)。

    触发条件（满足任一即触发）：
    1. 本地置信度为 low（不确定）
    2. AI 概率处于模糊边界区间 [40, 65]
    3. 正式文体（学术/商业/表格）且高风险分块不多，可能存在误判
    """
    if not REMOTE_REVIEW_ENABLED:
        return False, "review_disabled"
    if plan != "pro" or not can_remote_review:
        return False, "plan_disabled"

    score = float(result.get("ai_probability", 0))
    confidence = result.get("confidence")
    genre = result.get("analysis", {}).get("genre")
    high_risk_count = len(result.get("analysis", {}).get("high_risk_chunks", []))

    if confidence == "low":
        # 本地模型对结果没有把握，交给远端做更强的二审
        return True, "low_confidence"
    if 40 <= score <= 65:
        # 边界分数段，本地判断不稳定，二审有助于提升准确率
        return True, "borderline_score"
    if genre in {"academic", "business_doc", "list_or_table"} and high_risk_count <= 1:
        # 正式文体天然偏结构化，容易误判；高风险块少说明整体尚可，需保守复核
        return True, "conservative_genre"
    return False, "not_needed"


def _map_score_label(score: float) -> str:
    """根据 AI 概率分数映射为用户可读标签：>=70 AI Generated，>=40 Mixed，其余 Human Written。"""
    if score >= 70:
        return "AI Generated"
    if score >= 40:
        return "Mixed"
    return "Human Written"


def _summary_percentages(score: float) -> dict:
    """将单一 AI 概率分数转换为 ai/mixed/human 三方百分比分布。

    使用幂次缩放让高低分区间的分布更明显，mixed 项吸收四舍五入带来的误差，确保三项合计恰好为 100。
    """
    ai_strength = _clamp((score - 45) / 55, 0, 1) ** 1.2
    human_strength = _clamp((55 - score) / 55, 0, 1) ** 1.2
    mixed_strength = max(0.1, 1 - abs(score - 50) / 45)
    total = ai_strength + human_strength + mixed_strength
    percentages = {
        "ai": int(round(ai_strength / total * 100)),
        "mixed": int(round(mixed_strength / total * 100)),
        "human": int(round(human_strength / total * 100)),
    }
    # 四舍五入后三项之和可能不等于 100，用 mixed 补齐差值
    diff = 100 - sum(percentages.values())
    if diff:
        percentages["mixed"] += diff
    return percentages


def _merge_review_result(result: dict, review_result: dict, review_meta: dict) -> dict:
    """将远端二审分数融合到本地检测结果中，更新 label、置信度和摘要原因。

    融合权重：本地置信度 low 时更信任二审（0.6 本地 + 0.4 二审），否则以本地为主（0.72 + 0.28）。
    严重分歧或短文本保持 low；自报高置信度的二审最多将低置信度提升至 medium。
    """
    original_score = float(result["ai_probability"])
    review_score = float(review_result["ai_score"])
    # 本地置信度低时，适当增大二审权重以修正本地误差
    blended = 0.6 * original_score + 0.4 * review_score if result.get("confidence") == "low" else 0.72 * original_score + 0.28 * review_score
    blended = _clamp(blended, 0, 100)
    result["ai_probability"] = f"{blended:.2f}"
    result["label"] = _map_score_label(blended)
    result["summary"]["confidence_label"] = result["label"]
    result["summary"]["percentages"] = _summary_percentages(blended)
    review_conf = review_result.get("confidence", 0.0)
    disagreement = abs(original_score - review_score)
    warnings = list(result.get("warnings", []))
    insufficient = result.get("document_features", {}).get("char_count", 0) < 120
    if disagreement >= 35:
        result["confidence"] = "low"
        warnings.append("review_disagreement")
        insufficient = True
    elif review_conf >= 0.75 and not insufficient:
        # A self-reported second opinion does not justify high confidence.
        result["confidence"] = "medium"
    elif result.get("confidence") == "low":
        insufficient = True
    if insufficient:
        result["confidence"] = "low"
    result["score_label"] = _map_score_label(blended)
    result["risk_score"] = round(blended, 2)
    result["assessment_status"] = "insufficient_evidence" if result["confidence"] == "low" else "assessed"
    result["label"] = "Insufficient Evidence" if result["confidence"] == "low" else result["score_label"]
    result["summary"]["confidence_label"] = result["label"]
    result["warnings"] = sorted(set(warnings))
    result["review"] = {
        **review_meta,
        "used": True,
        "result": review_result,
        "local_risk_score": original_score,
        "score_disagreement": round(disagreement, 2),
        "scope": "document_only",
    }
    return result


async def _run_remote_review(content: str, result: dict, task_id: str | None = None) -> dict | None:
    """调用远端 LLM 进行二审，返回验证后的 RemoteReviewResult dict，失败时返回 None 不影响主流程。"""
    try:
        review_prompt = _build_remote_review_prompt(content, result)
        raw = await _call_azure_json(
            REMOTE_REVIEW_SYSTEM_PROMPT, review_prompt,
            deployment_name=PRO_REVIEW_MODEL, purpose="remote_review", task_id=task_id,
        )
        return RemoteReviewResult.model_validate(raw).model_dump()
    except Exception as exc:
        _log_task(task_id, "review.skip", reason="provider_error", source=PRO_REVIEW_SOURCE, error=exc)
        return None


def _trim_result_by_plan(result: dict, plan: str) -> dict:
    """统一补充套餐信息与 review 元数据，不再按套餐裁剪 /scan 返回字段。"""
    result["plan"] = plan
    if "review" not in result:
        result["review"] = {
            "enabled": plan == "pro",
            "used": False,
            "provider": PRO_REVIEW_SOURCE if plan == "pro" else None,
            "model": _review_model_for(PRO_REVIEW_SOURCE) if plan == "pro" else None,
        }
    return result


def _quality_score(original: str, rewritten: str, before: float, after: float) -> float:
    """计算改写质量综合得分（0-100），兼顾内容保留度和 AI 概率下降幅度。

    - preservation（内容保留）：词汇重叠（70%）+ 长度比（30%），满分 100
    - improvement（降 AI 效果）：before-after 最多 60 分映射到 100，超出部分截断
    - 最终：60% preservation + 40% improvement
    """
    original_tokens = set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u4e00-\u9fff]", original.lower()))
    rewritten_tokens = set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u4e00-\u9fff]", rewritten.lower()))
    # Jaccard 相似度衡量词汇层面的内容保留程度
    overlap = len(original_tokens & rewritten_tokens) / max(len(original_tokens | rewritten_tokens), 1)
    # 长度比取两个方向的最小值，防止改写后长度差异过大
    length_ratio = min(len(rewritten) / max(len(original), 1), max(len(original), 1) / max(len(rewritten), 1))
    preservation = 100 * (0.7 * overlap + 0.3 * length_ratio)
    # AI 概率下降幅度，上限 60 分以避免单一维度权重过大
    improvement = _clamp(before - after, 0, 60) / 60 * 100
    return round(_clamp(0.6 * preservation + 0.4 * improvement, 0, 100), 2)


async def _semantic_rewrite_single(
    content: str,
    detection_result: dict,
    model: str | None,
    api_source: str | None,
    task_id: str | None = None,
    *,
    prompt_override: str | None = None,
) -> dict:
    """对单篇或单个高风险分块执行语义改写（Azure 优先，异常回退 OpenRouter）。"""
    requested_api_source = _normalize_api_source(api_source)
    prompt = prompt_override or _build_semantic_rewrite_prompt(content, detection_result)
    cleaned_original = clean_text(content)

    for rewrite_provider, provider_model in _semantic_rewrite_attempts():
        try:
            _log_task(
                task_id,
                "rewrite.step.start",
                stage="semantic_rewrite",
                provider=rewrite_provider,
                target_model=provider_model,
                requested_api_source=requested_api_source,
                requested_model=model or "default",
            )
            if rewrite_provider == "azure":
                raw = await _call_azure_json(
                    REDUCE_SEMANTIC_REWRITE_SYSTEM_PROMPT,
                    prompt,
                    deployment_name=provider_model,
                    purpose="semantic_rewrite",
                    task_id=task_id,
                )
            else:
                raw = await _call_openrouter_json(
                    REDUCE_SEMANTIC_REWRITE_SYSTEM_PROMPT,
                    prompt,
                    model_id=provider_model,
                    purpose="semantic_rewrite_fallback",
                    task_id=task_id,
                )
            normalized = _normalize_rewrite_draft(raw, content)
            draft = RewriteDraftResult.model_validate(normalized).model_dump()
            reduced_text = clean_text(draft["reduced"] or content)
            if reduced_text and not _length_retained(cleaned_original, reduced_text):
                raise ValueError("语义改写输出过短，疑似截断")
            applied = bool(reduced_text and reduced_text != cleaned_original)
            _log_task(
                task_id,
                "rewrite.step.finish",
                stage="semantic_rewrite",
                provider=rewrite_provider,
                target_model=provider_model,
                applied=applied,
                chars=len(reduced_text),
            )
            return {
                "name": "semantic_rewrite",
                "provider": rewrite_provider,
                "model": provider_model,
                "applied": applied,
                "text": reduced_text if applied else cleaned_original,
                "changes": _prefix_changes("深度重写", draft.get("changes", [])),
            }
        except Exception as exc:
            _log_task(
                task_id,
                "rewrite.step.failure",
                stage="semantic_rewrite",
                provider=rewrite_provider,
                target_model=provider_model,
                error=exc,
            )

    return {
        "name": "semantic_rewrite",
        "provider": "fallback",
        "model": None,
        "applied": False,
        "text": cleaned_original,
        "changes": [],
    }


def _build_chunk_rewrite_prompt(chunk: dict, detection_result: dict) -> str:
    """构建单分块语义改写 Prompt，避免长文档重复拼接导致上下文溢出或输出截断。"""
    genre = detection_result.get("analysis", {}).get("genre")
    return (
        f"文体: {genre}\n"
        f"当前分块风险分: {chunk.get('ai_score')}（chunk_id={chunk.get('chunk_id')}）\n"
        "请仅改写下方这一段内容，保持所有事实、数字、专有名词与前后语境一致，打破句长均匀感与模板化连接词。\n\n"
        f"待改写片段:\n{chunk['text']}"
    )


async def _semantic_rewrite_step(content: str, detection_result: dict, model: str | None, api_source: str | None, task_id: str | None = None) -> dict:
    """Step1：深度语义改写。短中篇整篇改写；长文档自动按高风险分块并发定向改写，防截断。"""
    cleaned_original = clean_text(content)
    chunks = detection_result.get("chunks") or []
    valid_spans = (
        len(chunks) > 1
        and all(
            isinstance(c.get("start"), int)
            and isinstance(c.get("end"), int)
            and cleaned_original[c["start"]:c["end"]] == c.get("text")
            for c in chunks
        )
    )
    if len(cleaned_original) <= REDUCE_CHUNKED_THRESHOLD or not valid_spans:
        return await _semantic_rewrite_single(content, detection_result, model=model, api_source=api_source, task_id=task_id)

    risk_chunks = sorted(
        [c for c in chunks if c.get("ai_score", 0) >= 40],
        key=lambda c: c.get("ai_score", 0),
        reverse=True,
    )[:8]
    if not risk_chunks:
        risk_chunks = [max(chunks, key=lambda c: c.get("ai_score", 0))]

    gate = asyncio.Semaphore(min(4, len(risk_chunks)))

    async def rewrite_one(chunk: dict) -> tuple[dict, dict]:
        async with gate:
            res = await _semantic_rewrite_single(
                chunk["text"],
                detection_result,
                model=model,
                api_source=api_source,
                task_id=task_id,
                prompt_override=_build_chunk_rewrite_prompt(chunk, detection_result),
            )
            return chunk, res

    outcomes = await asyncio.gather(*(rewrite_one(chunk) for chunk in risk_chunks))
    replacements: dict[int, str] = {}
    all_changes: list[dict] = []
    used_provider = "fallback"
    used_model = None
    for chunk, res in outcomes:
        if res.get("applied"):
            replacements[chunk["chunk_id"]] = res["text"]
            all_changes.extend(res.get("changes", []))
            used_provider = res.get("provider", used_provider)
            used_model = res.get("model", used_model)

    if not replacements:
        return {
            "name": "semantic_rewrite",
            "provider": "fallback",
            "model": None,
            "applied": False,
            "text": cleaned_original,
            "changes": [],
            "chunked": True,
        }

    # 按逆序偏移回填改写后的分块，低风险分块保持原样不动。
    rebuilt = cleaned_original
    modified_pairs: list[tuple[str, str]] = []
    for chunk in sorted(chunks, key=lambda c: c["start"], reverse=True):
        cid = chunk["chunk_id"]
        if cid in replacements:
            rebuilt = rebuilt[:chunk["start"]] + replacements[cid] + rebuilt[chunk["end"]:]
            modified_pairs.append((chunk["text"], replacements[cid]))
    rebuilt = clean_text(rebuilt)
    return {
        "name": "semantic_rewrite",
        "provider": used_provider,
        "model": used_model,
        "applied": bool(rebuilt and rebuilt != cleaned_original),
        "text": rebuilt,
        "changes": all_changes[:8],
        "chunked": True,
        "chunk_replacements": replacements,
        "chunks_snapshot": chunks,
    }


def _dynamic_rewrite_options(original_text: str, current_text: str) -> dict:
    """按文本长度动态扩展上下文与输出上限，短文保持默认参数，长文防止静默截断。"""
    est_predict = int(len(current_text) * 1.6) + 256
    est_ctx = int((len(original_text) + len(current_text)) * 1.8) + 512
    return {
        "temperature": 0.45,
        "num_ctx": max(OLLAMA_REWRITE_NUM_CTX, min(est_ctx, 32768)),
        "num_predict": max(OLLAMA_REWRITE_NUM_PREDICT, min(est_predict, 16384)),
    }


async def _perturb_expression_step(
    original_text: str,
    current_text: str,
    detection_result: dict,
    model: str | None,
    api_source: str | None,
    task_id: str | None = None,
    *,
    semantic_step: dict | None = None,
) -> dict:
    """Step2：用配置的 Qwen 提供方对改写稿做二次扰动，长文按改写分块局部扰动防截断。"""
    perturb_model = _resolve_perturb_model(_normalize_api_source(api_source), model)

    if semantic_step and semantic_step.get("chunked") and semantic_step.get("chunk_replacements"):
        cleaned_original = clean_text(original_text)
        chunks = semantic_step.get("chunks_snapshot") or []
        replacements = dict(semantic_step["chunk_replacements"])
        gate = asyncio.Semaphore(min(4, len(replacements)))

        async def perturb_chunk(chunk: dict) -> tuple[int, str, bool]:
            cid = chunk["chunk_id"]
            draft_chunk = replacements[cid]
            prompt = _build_perturb_prompt(chunk["text"], draft_chunk, detection_result)
            async with gate:
                try:
                    rewritten = await generate_text(
                        system_prompt=REDUCE_PERTURB_SYSTEM_PROMPT,
                        user_prompt=prompt,
                        model=perturb_model,
                        options=_dynamic_rewrite_options(chunk["text"], draft_chunk),
                        trace_label=f"{task_id or '-'}:rewrite:expression_perturb:chunk-{cid}",
                    )
                    candidate = clean_text(_strip_html(rewritten) or draft_chunk)
                    if candidate and candidate != draft_chunk and _length_retained(draft_chunk, candidate):
                        return cid, candidate, True
                except Exception as exc:
                    _log_task(task_id, "rewrite.step.failure", stage="expression_perturb",
                              provider=SCAN_API_SOURCE, target_model=perturb_model, chunk_id=cid, error=exc)
                return cid, draft_chunk, False

        _log_task(task_id, "rewrite.step.start", stage="expression_perturb",
                  provider=SCAN_API_SOURCE, target_model=perturb_model, chunked=True, chunks=len(replacements))
        target_chunks = [c for c in chunks if c["chunk_id"] in replacements]
        results = await asyncio.gather(*(perturb_chunk(c) for c in target_chunks))
        any_applied = False
        for cid, text_val, ok in results:
            if ok:
                replacements[cid] = text_val
                any_applied = True
        rebuilt = cleaned_original
        for chunk in sorted(chunks, key=lambda c: c["start"], reverse=True):
            cid = chunk["chunk_id"]
            if cid in replacements:
                rebuilt = rebuilt[:chunk["start"]] + replacements[cid] + rebuilt[chunk["end"]:]
        rebuilt = clean_text(rebuilt)
        applied = any_applied and rebuilt != current_text
        _log_task(task_id, "rewrite.step.finish", stage="expression_perturb",
                  provider=SCAN_API_SOURCE, target_model=perturb_model, applied=applied, chars=len(rebuilt))
        changes = [{"original": current_text[:120], "revised": rebuilt[:120],
                    "reason": "对高风险分块继续打散句长、段首和连接词节奏"}] if applied else []
        return {
            "name": "expression_perturb", "provider": SCAN_API_SOURCE, "model": perturb_model,
            "applied": applied, "text": rebuilt if applied else current_text,
            "changes": _prefix_changes("表达扰动", changes),
        }

    prompt = _build_perturb_prompt(original_text, current_text, detection_result)
    try:
        _log_task(
            task_id,
            "rewrite.step.start",
            stage="expression_perturb",
            provider=SCAN_API_SOURCE,
            target_model=perturb_model,
        )
        rewritten = await generate_text(
            system_prompt=REDUCE_PERTURB_SYSTEM_PROMPT,
            user_prompt=prompt,
            model=perturb_model,
            options=_dynamic_rewrite_options(original_text, current_text),
            trace_label=f"{task_id or '-'}:rewrite:expression_perturb",
        )
        perturbed_text = clean_text(_strip_html(rewritten) or current_text)
        if perturbed_text and not _length_retained(current_text, perturbed_text):
            raise ValueError("表达扰动输出过短，疑似截断")
        applied = bool(perturbed_text and perturbed_text != current_text)
        _log_task(
            task_id,
            "rewrite.step.finish",
            stage="expression_perturb",
            provider=SCAN_API_SOURCE,
            target_model=perturb_model,
            applied=applied,
            chars=len(perturbed_text),
        )
        changes = []
        if applied:
            changes.append(
                {
                    "original": current_text[:120],
                    "revised": perturbed_text[:120],
                    "reason": "继续打散句长、段首和连接词节奏",
                }
            )
        return {
            "name": "expression_perturb",
            "provider": SCAN_API_SOURCE,
            "model": perturb_model,
            "applied": applied,
            "text": perturbed_text if applied else current_text,
            "changes": _prefix_changes("表达扰动", changes),
        }
    except Exception as exc:
        _log_task(
            task_id,
            "rewrite.step.failure",
            stage="expression_perturb",
            provider=SCAN_API_SOURCE,
            target_model=perturb_model,
            error=exc,
        )
        return {
            "name": "expression_perturb",
            "provider": SCAN_API_SOURCE,
            "model": perturb_model,
            "applied": False,
            "text": current_text,
            "changes": [],
        }


def _rewrite_pipeline_steps() -> list[str]:
    """当前 reduce 的组合式 rewrite 流程，后续新增方法时只需继续追加步骤。"""
    return ["semantic_rewrite", "expression_perturb", "rule_injection"]


async def _rewrite_content(content: str, detection_result: dict, model: str | None, api_source: str | None, task_id: str | None = None) -> dict:
    """执行组合式 rewrite：深度重写 -> 表达扰动 -> 规则注入。"""
    pipeline = _rewrite_pipeline_steps()
    _log_task(task_id, "rewrite.pipeline.start", steps=",".join(pipeline))

    semantic_step = await _semantic_rewrite_step(content, detection_result, model=model, api_source=api_source, task_id=task_id)
    if not semantic_step.get("applied"):
        _log_task(task_id, "rewrite.fallback", reason="semantic_rewrite_failed")
        return ReduceRewriteResult(
            reduced=content,
            rewrite=False,
            quality_score=55.0,
            model="light",
            changes=[],
        ).model_dump()

    current_text = semantic_step["text"]
    aggregated_changes = list(semantic_step.get("changes", []))
    applied_steps = ["semantic_rewrite"]

    perturb_step = await _perturb_expression_step(
        original_text=content,
        current_text=current_text,
        detection_result=detection_result,
        model=model,
        api_source=api_source,
        task_id=task_id,
        semantic_step=semantic_step,
    )
    if perturb_step.get("applied"):
        current_text = perturb_step["text"]
        aggregated_changes.extend(perturb_step.get("changes", []))
        applied_steps.append("expression_perturb")
    else:
        _log_task(task_id, "rewrite.step.skip", stage="expression_perturb", reason="no_text_change")

    _log_task(task_id, "rewrite.step.start", stage="rule_injection", provider="rules", target_model="deterministic")
    language = detection_result.get("analysis", {}).get("language")
    rule_step = _rule_injection_step(content, current_text, language=language)
    if rule_step.get("applied"):
        current_text = rule_step["text"]
        aggregated_changes.extend(rule_step.get("changes", []))
        applied_steps.append("rule_injection")
        _log_task(task_id, "rewrite.step.finish", stage="rule_injection", provider="rules", target_model="deterministic", applied=True, chars=len(current_text))
    else:
        _log_task(task_id, "rewrite.step.skip", stage="rule_injection", reason="no_rule_adjustment")

    model_level = "deep" if len(applied_steps) >= 3 else "moderate"
    return ReduceRewriteResult(
        reduced=current_text,
        rewrite=current_text != clean_text(content),
        quality_score=0.0,
        model=model_level,
        changes=aggregated_changes[:8],
    ).model_dump()


async def run_check(
    content: str,
    model: Optional[str] = None,
    api_source: Optional[str] = None,
    plan: str = "free",
    can_remote_review: bool = False,
    task_id: str | None = None,
    scan_phase: str = "primary_scan",
) -> dict:
    """主检测流程：清洗文本 → 检测文体 → 提取特征 → 分块打分 → 聚合结果 → 可选二审 → 按套餐裁剪。

    Args:
        content: 待检测的原始文本
        model: 请求侧模型参数；当前仅在请求来源为 ollama 时才会覆盖本地检测模型
        api_source: 请求侧来源（ollama/azure/openrouter），实际由 DETECTION_PROVIDER 选择 Ollama / 百炼
        plan: 订阅套餐（free/pro），影响返回字段和二审权限
        can_remote_review: 是否允许触发 Pro 远端二审

    Returns:
        包含 label、ai_probability、confidence、chunks 等字段的检测结果 dict
    """
    # Step 1: 文本预处理
    requested_api_source = _normalize_api_source(api_source)
    effective_scan_model = _resolve_scan_model(requested_api_source, model)
    _log_task(
        task_id,
        "scan.start",
        scan_phase=scan_phase,
        requested_api_source=requested_api_source,
        requested_model=model or "default",
        scan_source=SCAN_API_SOURCE,
        scan_model=effective_scan_model,
        plan=plan,
        input_chars=len(content),
    )
    cleaned = clean_text(content)
    if not cleaned:
        raise ValueError("Text is empty after normalization")
    _log_task(task_id, "scan.preprocess.clean", scan_phase=scan_phase, chars_before=len(content), chars_after=len(cleaned))
    language = detect_language(cleaned)
    _log_task(task_id, "scan.language.detect", scan_phase=scan_phase, language=language)
    genre = detect_genre(cleaned)
    _log_task(task_id, "scan.genre.detect", scan_phase=scan_phase, genre=genre)
    doc_features = extract_document_features(cleaned, language=language)
    _log_task(
        task_id,
        "scan.features.document",
        scan_phase=scan_phase,
        token_count=doc_features.get("token_count"),
        sentence_count=doc_features.get("sentence_count"),
        burstiness=doc_features.get("burstiness"),
        lexical_diversity=doc_features.get("lexical_diversity"),
        repeated_ngram_ratio=doc_features.get("repeated_ngram_ratio"),
    )
    chunks = chunk_text(cleaned)
    concurrency_limit = min(bounded_concurrency(os.getenv("SCAN_CHUNK_CONCURRENCY")), request_concurrency_limit())
    parallelism = min(len(chunks), concurrency_limit)
    _log_task(
        task_id,
        "scan.chunking.finish",
        scan_phase=scan_phase,
        strategy="paragraph_spans",
        target_chars=CHUNK_TARGET_CHARS,
        min_chars=CHUNK_MIN_CHARS,
        max_chars=CHUNK_MAX_CHARS,
        chunks=len(chunks),
        parallelism=parallelism,
        concurrency_limit=concurrency_limit,
    )

    # Step 2: 逐分块提取特征 + LLM 打分 + 规则综合评分
    async def process_chunk(chunk: dict) -> dict:
        chunk_language = detect_language(chunk["text"]) if language == "mixed" else language
        features = extract_chunk_features(chunk["text"], language=chunk_language)
        _log_task(
            task_id,
            "scan.chunk.features",
            scan_phase=scan_phase,
            chunk_id=chunk["chunk_id"],
            chunk_language=chunk_language,
            chars=len(chunk["text"]),
            token_count=features.get("token_count"),
            sentence_count=features.get("sentence_count"),
            burstiness=features.get("burstiness"),
            lexical_diversity=features.get("lexical_diversity"),
            repeated_ngram_ratio=features.get("repeated_ngram_ratio"),
        )
        # 调用 Qwen 本地模型对分块进行风格判断，失败时自动降级为启发式规则
        qwen_result = await judge_chunk_with_qwen(
            chunk["text"],
            genre,
            features,
            model=effective_scan_model,
            task_id=task_id,
            chunk_id=chunk["chunk_id"],
        )
        scored = score_chunk(features, qwen_result, genre)
        _log_task(
            task_id,
            "scan.chunk.score",
            scan_phase=scan_phase,
            chunk_id=chunk["chunk_id"],
            judge_mode=qwen_result.get("judge_mode", "qwen"),
            qwen_score=scored.get("score_breakdown", {}).get("qwen_score") if qwen_result.get("judge_mode") == "qwen" else None,
            feature_score=scored.get("score_breakdown", {}).get("feature_score"),
            style_score=scored.get("score_breakdown", {}).get("style_score"),
            final_score=scored.get("ai_score"),
            confidence=scored.get("confidence"),
        )
        return {
            **chunk,
            **scored,
            "features": features,
            "signals": qwen_result.get("signals", {}),
            "judge_label": qwen_result.get("label"),
            "judge_mode": qwen_result.get("judge_mode", "qwen"),
            "judge_provider": SCAN_API_SOURCE,
            "judge_skip_reason": qwen_result.get("judge_skip_reason"),
            "perplexity_proxy": None,
            "binoculars_score": None,
        }

    # Workers take the next chunk immediately; a slow chunk never holds up a whole batch.
    # Indexed writes preserve source order regardless of model response order.
    enriched_chunks = [{} for _ in chunks]
    pending_chunks = iter(enumerate(chunks))

    async def chunk_worker() -> None:
        for index, chunk in pending_chunks:
            enriched_chunks[index] = await process_chunk(chunk)

    workers = [asyncio.create_task(chunk_worker()) for _ in range(parallelism)]
    # 原文概率测量只依赖清洗后全文，可与分块判别并发执行以隐藏端到端延迟。
    prob_task = (
        asyncio.create_task(measure_probability(cleaned, task_id=task_id))
        if PROBABILITY_PARALLEL_WITH_CHUNKS
        else None
    )
    try:
        await asyncio.gather(*workers)
    except BaseException:
        # Drain all workers and concurrent probability task before reporting failure or cancellation.
        for worker in workers:
            worker.cancel()
        if prob_task is not None:
            prob_task.cancel()
        pending = [*workers, *([prob_task] if prob_task is not None else [])]
        await asyncio.gather(*pending, return_exceptions=True)
        raise

    # Step 3: 将分块结果聚合为文档级结论
    result = aggregate_document(enriched_chunks, genre, doc_features)
    # Score the cleaned whole document once, retaining context across text chunks.
    # Raw PPL has no calibrated mapping to authorship unless a fitted calibration model is enabled.
    probability = await prob_task if prob_task is not None else await measure_probability(cleaned, task_id=task_id)
    result["probability"] = probability
    if probability["status"] == "measured":
        result["metrics"]["perplexity"] = probability["perplexity"]
        result["metrics"]["nll"] = probability["nll"]
        if probability.get("binoculars_score") is not None:
            result["metrics"]["binoculars"] = probability["binoculars_score"]
    elif probability["status"] == "unavailable":
        result["warnings"] = sorted(set(result["warnings"] + ["probability_unavailable"]))

    # 若配置了离线训练校准模型，在聚合与实测概率就绪后执行有监督校准融合；默认未配置时保持原样。
    result = apply_document_calibration(result, probability)
    _log_task(
        task_id,
        "scan.aggregate.finish",
        scan_phase=scan_phase,
        method="character_weighted_average",
        chunks=len(enriched_chunks),
        ai_probability=result.get("ai_probability"),
        confidence=result.get("confidence"),
        label=result.get("label"),
        calibrated=result.get("calibrated", False),
    )
    result["engine"] = {
        "checker": f"hybrid-{SCAN_API_SOURCE}",
        "version": ENGINE_VERSION,
        "score_semantics": result.get("score_semantics", "uncalibrated_risk_score"),
        "requested_api_source": requested_api_source,
        "requested_model": model,
        "scan_api_source": SCAN_API_SOURCE,
        "qwen_model": effective_scan_model,
        "qwen_score_weight": QWEN_SCORE_WEIGHT,
    }

    # Step 4: 判断是否需要触发 Pro 远端二审，并在结果中记录二审元数据
    should_review, review_reason = _should_trigger_remote_review(result, plan=plan, can_remote_review=can_remote_review)
    review_meta = {
        "enabled": REMOTE_REVIEW_ENABLED and plan == "pro" and can_remote_review,
        "used": False,
        "provider": PRO_REVIEW_SOURCE if plan == "pro" and can_remote_review else None,
        "model": _review_model_for(PRO_REVIEW_SOURCE) if plan == "pro" and can_remote_review else None,
        "reason": review_reason,
    }
    result["review"] = review_meta
    _log_task(
        task_id,
        "review.decision",
        scan_phase=scan_phase,
        trigger=should_review,
        reason=review_reason,
        provider=PRO_REVIEW_SOURCE if should_review else "none",
        model=_review_model_for(PRO_REVIEW_SOURCE) if should_review else "none",
    )

    if should_review:
        _log_task(task_id, "review.trigger", scan_phase=scan_phase, reason=review_reason, provider=PRO_REVIEW_SOURCE)
        review_result = await _run_remote_review(cleaned, result, task_id=task_id)
        if review_result:
            # 将二审分数融合进最终结果
            result = _merge_review_result(result, review_result, review_meta)
            _log_task(
                task_id,
                "review.merge",
                scan_phase=scan_phase,
                provider=PRO_REVIEW_SOURCE,
                model=_review_model_for(PRO_REVIEW_SOURCE),
                review_score=review_result.get("ai_score"),
                review_confidence=review_result.get("confidence"),
                final_score=result.get("ai_probability"),
            )
    else:
        _log_task(task_id, "review.skip", scan_phase=scan_phase, reason=review_reason)

    # Step 5: 按套餐裁剪返回字段
    _log_task(
        task_id,
        "scan.finish",
        scan_phase=scan_phase,
        ai_probability=result.get("ai_probability"),
        confidence=result.get("confidence"),
        label=result.get("label"),
    )
    return _trim_result_by_plan(result, plan=plan)


async def run_reduce(
    content: str,
    model: Optional[str] = None,
    api_source: Optional[str] = None,
    plan: str = "pro",
    can_remote_review: bool = False,
    task_id: str | None = None,
) -> dict:
    """降 AI 改写主流程：先 Ollama 检测 → Azure 改写 → OpenRouter 兜底 → 再检测 → 计算质量分。

    流程：
    1. run_check 获取原文 AI 概率及高风险分块信息
    2. _rewrite_content 根据检测结果改写原文
    3. 对改写后的文本再次 run_check，获取降 AI 后的概率
    4. _quality_score 综合内容保留度和降 AI 幅度计算质量分

    Returns:
        包含 reduced（改写文本）、rewrite（是否成功改写）、ai_probability（原始概率）、
        ai_reduced_probability（改写后概率）、quality_score 的 dict
    """
    _log_task(task_id, "reduce.start", requested_api_source=_normalize_api_source(api_source), requested_model=model or "default", chars=len(content))
    # Step 1: 检测原文，获取 AI 概率和高风险分块
    original_result = await run_check(
        content=content,
        model=model,
        api_source=api_source,
        plan=plan,
        can_remote_review=can_remote_review,
        task_id=task_id,
        scan_phase="original_scan",
    )
    # Step 2: 根据检测结果生成改写文本
    rewrite_result = await _rewrite_content(content, original_result, model=model, api_source=api_source, task_id=task_id)
    # Step 3: 清洗改写文本；若语义改写未产生有效变更，跳过冗余二次复检，直接复用原文检测结果以节省成本与延迟
    cleaned_original = clean_text(content)
    reduced_text = clean_text(rewrite_result.get("reduced") or content)
    rewrite_succeeded = bool(rewrite_result.get("rewrite", True)) and reduced_text != cleaned_original
    _log_task(task_id, "reduce.post_rewrite", rewrite=rewrite_succeeded, reduced_chars=len(reduced_text))
    if rewrite_succeeded:
        reduced_result = await run_check(
            content=reduced_text,
            model=model,
            api_source=api_source,
            plan=plan,
            can_remote_review=can_remote_review,
            task_id=task_id,
            scan_phase="reduced_scan",
        )
    else:
        _log_task(task_id, "reduce.rescan.skip", reason="no_effective_rewrite")
        reduced_result = original_result

    # Step 4: 计算改写前后概率差异和质量综合得分
    before = float(original_result["ai_probability"])
    after = float(reduced_result["ai_probability"])
    quality = rewrite_result.get("quality_score", 55.0) if not rewrite_succeeded else _quality_score(content, reduced_text, before, after)
    _log_task(
        task_id,
        "reduce.quality.calculate",
        before=f"{before:.2f}",
        after=f"{after:.2f}",
        improvement=f"{max(0.0, before - after):.2f}",
        quality=quality,
    )

    if rewrite_succeeded and after >= before:
        _log_task(task_id, "reduce.guard.rollback", reason="probability_not_improved", before=f"{before:.2f}", after=f"{after:.2f}")
        reduced_text = cleaned_original
        after = before
        rewrite_succeeded = False
        quality = 55.0
        rewrite_result["changes"] = []
        rewrite_result["model"] = "light"

    _log_task(task_id, "reduce.finish", rewrite=rewrite_succeeded, before=f"{before:.2f}", after=f"{after:.2f}", quality=quality)

    return {
        "reduced": reduced_text,
        "rewrite": rewrite_succeeded,
        "ai_probability": f"{before:.2f}",
        "ai_reduced_probability": f"{after:.2f}",
        "score_semantics": original_result.get("score_semantics", "uncalibrated_risk_score"),
        "calibrated": bool(original_result.get("calibrated", False)),
        "detection_status_before": original_result.get("assessment_status"),
        "detection_status_after": (reduced_result if rewrite_succeeded else original_result).get("assessment_status"),
        "quality_score": quality,
        "model": rewrite_result.get("model", "moderate"),
        "changes": rewrite_result.get("changes", []),
    }
