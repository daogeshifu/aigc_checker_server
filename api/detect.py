from collections import OrderedDict, deque
import asyncio
import hashlib
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from api.contracts import (
    JobResultPendingResponse,
    JobSubmitResponse,
    ReduceResponse,
    ScanResponse,
    TaskDetailResponse,
    TaskListResponse,
    error_responses,
)

from services.calibration import active_calibration_model
from services.checker import API_SOURCE, new_task_id, run_check, run_reduce
from services.model_client import DETECTION_PROVIDER, default_model
from services.preprocess import clean_text
from services.probability_client import PROBABILITY_ENABLED
from services.task_log import (
    TASK_LOG_MAX_RECORDS,
    fail_task,
    finish_task,
    get_task,
    query_tasks,
    record_task_event,
    start_task,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_security = HTTPBearer(description="检测和改写需填写本项目访问 Token，不是百炼/Azure API Key。Free 仅检测；Pro 支持检测、改写及条件复核。任务记录默认公开查询，可通过 TASKS_REQUIRE_AUTH=true 开启鉴权。")
_ALLOW_DEFAULT_API_TOKEN = os.getenv("ALLOW_DEFAULT_API_TOKEN", "true").lower() not in {"false", "0", "no"}
_RAW_API_TOKEN = os.getenv("API_TOKEN", "").strip()
_API_TOKEN = _RAW_API_TOKEN or ("aigcchecker" if _ALLOW_DEFAULT_API_TOKEN else "")
_FREE_API_TOKENS = {token.strip() for token in os.getenv("FREE_API_TOKENS", "").split(",") if token.strip()}
_PRO_API_TOKENS = {token.strip() for token in os.getenv("PRO_API_TOKENS", "").split(",") if token.strip()}
_FREE_MAX_CHARS = int(os.getenv("FREE_MAX_CHARS", "3000"))
_PRO_MAX_CHARS = int(os.getenv("PRO_MAX_CHARS", "12000"))
_TASKS_REQUIRE_AUTH = os.getenv("TASKS_REQUIRE_AUTH", "false").lower() in {"true", "1", "yes"}
_RATE_LIMIT_PER_MINUTE = max(0, int(os.getenv("RATE_LIMIT_PER_MINUTE", "0")))
_JOB_RESULT_TTL_SECONDS = max(60, int(os.getenv("JOB_RESULT_TTL_SECONDS", "1800")))
_JOB_RESULT_MAX_ENTRIES = max(20, int(os.getenv("JOB_RESULT_MAX_ENTRIES", "200")))

if _API_TOKEN == "aigcchecker" and not _FREE_API_TOKENS and not _PRO_API_TOKENS:
    logger.warning("正在使用默认演示 Token (aigcchecker)；生产环境请在 .env 中配置高熵随机 Token 并设置 ALLOW_DEFAULT_API_TOKEN=false。")

_RATE_LOCK = threading.Lock()
_RATE_WINDOWS: dict[str, deque[float]] = {}

# 异步作业完整结果仅保存在有界 TTL 内存中，绝不落盘到 SQLite（严格保留不持久化原文原则）。
_JOB_LOCK = threading.Lock()
_JOB_RESULTS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_BACKGROUND_JOBS: dict[str, asyncio.Task] = {}


def _client_id(plan: str, token: str) -> str:
    """用不可逆摘要标记任务调用方，不把 Token 本身写入数据库。"""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    return f"{plan}:{digest}"


def _token_context(token: str) -> dict:
    """根据 token 值返回对应的权限上下文（套餐、字数上限、功能开关等）。

    优先匹配 PRO 套餐 Token，其次是 FREE 套餐 Token，最后兼容旧版单一 API_TOKEN。
    未匹配到任何有效 Token 时抛出 401 异常。
    """
    if token in _PRO_API_TOKENS:
        return {
            "plan": "pro",
            "can_reduce": True,
            "can_remote_review": True,
            "max_chars": _PRO_MAX_CHARS,
            "client_id": _client_id("pro", token),
            "can_view_all_tasks": False,
        }
    if token in _FREE_API_TOKENS:
        return {
            "plan": "free",
            "can_reduce": False,
            "can_remote_review": False,
            "max_chars": _FREE_MAX_CHARS,
            "client_id": _client_id("free", token),
            "can_view_all_tasks": False,
        }
    if _API_TOKEN and token == _API_TOKEN:
        return {
            "plan": "pro",
            "can_reduce": True,
            "can_remote_review": True,
            "max_chars": _PRO_MAX_CHARS,
            "client_id": _client_id("legacy", token),
            "can_view_all_tasks": True,
        }
    raise HTTPException(status_code=401, detail="Token 无效，拒绝访问")


def _verify_token(credentials: HTTPAuthorizationCredentials = Security(_security)) -> dict:
    """FastAPI 安全依赖：从请求头 Bearer Token 中提取并校验权限上下文。"""
    return _token_context(credentials.credentials)


def _enforce_rate_limit(client_id: str) -> None:
    """按调用方 client_id 执行 60 秒滑动窗口限流；RATE_LIMIT_PER_MINUTE=0 时关闭。"""
    limit = _RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        window = _RATE_WINDOWS.setdefault(client_id, deque())
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= limit:
            retry_after = max(1, int(60.0 - (now - window[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail=f"请求过于频繁（上限 {limit} 次/分钟），请 {retry_after} 秒后重试。",
                headers={"Retry-After": str(retry_after)},
            )
        window.append(now)


def _task_query_scope(request: Request) -> tuple[str | None, bool]:
    """根据 TASKS_REQUIRE_AUTH 返回任务查询作用域：(client_id 过滤值, can_view_all_tasks)。"""
    if not _TASKS_REQUIRE_AUTH:
        return None, True
    auth_header = request.headers.get("authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="已开启任务日志鉴权，请提供有效 Bearer Token。")
    ctx = _token_context(token.strip())
    if ctx["can_view_all_tasks"]:
        return None, True
    return ctx["client_id"], False


def _prune_job_results(now: float) -> None:
    expired = [tid for tid, entry in _JOB_RESULTS.items()
               if entry.get("status") != "running" and now - entry["updated_at"] > _JOB_RESULT_TTL_SECONDS]
    for tid in expired:
        _JOB_RESULTS.pop(tid, None)
    while len(_JOB_RESULTS) > _JOB_RESULT_MAX_ENTRIES:
        _JOB_RESULTS.popitem(last=False)


def _store_job_state(task_id: str, entry: dict[str, Any]) -> None:
    now = time.monotonic()
    with _JOB_LOCK:
        _JOB_RESULTS[task_id] = {**entry, "updated_at": now}
        _JOB_RESULTS.move_to_end(task_id)
        _prune_job_results(now)


def _get_job_state(task_id: str) -> dict[str, Any] | None:
    now = time.monotonic()
    with _JOB_LOCK:
        _prune_job_results(now)
        return _JOB_RESULTS.get(task_id)


async def cancel_background_jobs() -> None:
    """应用关闭时取消尚未结束的异步作业。"""
    tasks = list(_BACKGROUND_JOBS.values())
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _BACKGROUND_JOBS.clear()


class ScanRequest(BaseModel):
    content: str = Field(description="待检测/改写原文。清洗后至少 50 个字符；最大长度按 strip 后文本及套餐配置检查。")
    model: Optional[str] = Field(default=None, description="可选 Qwen 模型名；仅 api_source 与服务器实际 DETECTION_PROVIDER 一致时覆盖默认模型。不会选择 Azure 复核模型。")
    api_source: str = Field(default=API_SOURCE, description="兼容参数，不能切换实际提供方。服务器通过 DETECTION_PROVIDER 选择 ollama/bailian；填写 azure/openrouter 也不会改变主检测路由。省略 model 可使用服务器默认模型。")
    request_source: Literal["demo", "test", "api"] = Field(default="api", description="仅用于任务来源标记，不改变权限或检测流程。")
    # Lets the caller follow its exact task while the synchronous POST is running.
    request_id: UUID | None = Field(default=None, description="可选唯一 UUID，便于在同步 POST 执行中轮询任务。task_id=scan-/reduce-加 UUID 的32位hex；重复使用返回409，不覆盖旧任务。")

    model_config = {"json_schema_extra": {"examples": [{"content": (
        "今天下午我整理了上周的工作记录，先核对客户反馈，再把遗漏的信息补进表格。"
        "同事发来修改意见后，我发现两处数字需要重新确认，因此决定明天核实后再发给客户。"
    ), "request_source": "api"}]}}


def api_description() -> str:
    calibrated_active = active_calibration_model() is not None
    return f"""文本 AI 风格检测与改写接口。

### 当前服务配置
- 主检测与表达扰动（由 DETECTION_PROVIDER 配置）：**{DETECTION_PROVIDER}**，默认模型 **{default_model()}**。请求中的 api_source 不能切换服务器路由。
- 原文概率测量：**{'已启用' if PROBABILITY_ENABLED else '未启用'}**；是否成功看 probability.status。
- 有监督校准层：**{'已启用' if calibrated_active else '未启用（当前输出未校准风险分）'}**。
- Free 最大 {_FREE_MAX_CHARS} 字符；Pro/管理员最大 {_PRO_MAX_CHARS} 字符；清洗后至少 50 字符。

### 分数与测量值
- risk_score 为 0～100 的 AI 风格风险分。未启用校准模型时（calibrated=false），ai_probability **不是 AI 来源概率或 AI 内容占比**。
- 分块默认采用 70% Qwen 判断和 30% 语言感知文本统计，再做文体及短文本修正。全文按实际检测的非空白字符数加权，实际模型权重见 engine.qwen_score_weight。
- 短文本/列表可能跳过模型；模型失败后统计回退。HTTP 200 不保证模型成功，检查 judge_mode、warnings 和任务轨迹。
- 独立评分服务计算原文 NLL/PPL 及 token 分布统计；若同时配置第二参考模型（SCORER_PERFORMER_MODEL_PATH），输出实测 Binoculars 比值，未配置时为 null。
- Pro 条件复核只调用 Azure；OpenRouter 仅保留在语义改写兜底链路。

### 调用方式
点击 Authorize 填写本项目访问 Token。
- 同步模式：POST /api/scan、/api/reduce，可传唯一 request_id 并行轮询 GET /api/tasks/{{task_id}}。
- 异步作业模式（推荐长文本/网关限流场景）：POST /api/jobs/scan 或 /api/jobs/reduce 立即返回 202 与 task_id，轮询 GET /api/tasks/{{task_id}}，完成后调用 GET /api/jobs/{{task_id}}/result 获取完整结果。
"""


def _start_request_task(kind: str, request: ScanRequest, auth: dict, char_count: int) -> str:
    task_id = f"{kind}-{request.request_id.hex}" if request.request_id else new_task_id(kind)
    try:
        start_task(
            task_id=task_id, client_id=auth["client_id"], task_type=kind,
            source=request.request_source, plan=auth["plan"],
            requested_api_source=request.api_source, requested_model=request.model,
            char_count=char_count,
        )
    except sqlite3.IntegrityError as exc:
        # Never replace a task belonging to this or another caller on ID reuse.
        raise HTTPException(status_code=409, detail="请求标识已使用，请重新发起任务。") from exc
    return task_id


def _log(tag: str, task_id: str, request: ScanRequest, text_len: int) -> None:
    """记录请求日志，包含操作标签、模型名、API 来源和文本长度，便于问题排查。"""
    logger.info(
        "task=%s step=api.%s.accept requested_model=%s requested_api_source=%s chars=%d",
        task_id,
        tag,
        request.model or "default",
        request.api_source,
        text_len,
    )


def _validate_request_text(kind: str, request: ScanRequest, auth_context: dict) -> str:
    _enforce_rate_limit(auth_context["client_id"])
    text = request.content.strip()
    if len(clean_text(text)) < 50:
        msg = "文本太短，无法进行有效分析，请至少输入50个字符。" if kind == "scan" else "文本太短，无法进行有效处理，请至少输入50个字符。"
        raise HTTPException(status_code=400, detail=msg)
    if kind == "reduce" and not auth_context["can_reduce"]:
        raise HTTPException(status_code=403, detail="当前套餐不支持降 AI 改写，请升级会员版。")
    if len(text) > auth_context["max_chars"]:
        raise HTTPException(
            status_code=400,
            detail=f"当前套餐最多支持 {auth_context['max_chars']} 个字符，当前文本过长。",
        )
    return text


async def _execute_scan(task_id: str, text: str, request: ScanRequest, auth_context: dict) -> dict:
    _log("scan", task_id, request, len(text))
    record_task_event(
        task_id,
        "api.scan.accept",
        details={
            "source": request.request_source,
            "plan": auth_context["plan"],
            "chars": len(text),
            "max_chars": auth_context["max_chars"],
        },
    )
    result = await run_check(
        content=text,
        model=request.model,
        api_source=request.api_source,
        plan=auth_context["plan"],
        can_remote_review=auth_context["can_remote_review"],
        task_id=task_id,
    )
    result["task_id"] = task_id
    record_task_event(
        task_id,
        "api.scan.return",
        status="success",
        details={
            "label": result.get("label"),
            "ai_probability": result.get("ai_probability"),
            "confidence": result.get("confidence"),
        },
    )
    finish_task(
        task_id,
        {
            "label": result.get("label"),
            "ai_probability": result.get("ai_probability"),
            "confidence": result.get("confidence"),
            "review_used": result.get("review", {}).get("used", False),
            "assessment_status": result.get("assessment_status"),
            "warnings": result.get("warnings", []),
            "probability_status": result.get("probability", {}).get("status"),
            "calibrated": result.get("calibrated", False),
        },
    )
    return result


async def _execute_reduce(task_id: str, text: str, request: ScanRequest, auth_context: dict) -> dict:
    _log("reduce", task_id, request, len(text))
    record_task_event(
        task_id,
        "api.reduce.accept",
        details={
            "source": request.request_source,
            "plan": auth_context["plan"],
            "chars": len(text),
            "max_chars": auth_context["max_chars"],
        },
    )
    result = await run_reduce(
        content=text,
        model=request.model,
        api_source=request.api_source,
        plan=auth_context["plan"],
        can_remote_review=auth_context["can_remote_review"],
        task_id=task_id,
    )
    result["task_id"] = task_id
    record_task_event(
        task_id,
        "api.reduce.return",
        status="success",
        details={
            "rewrite": result.get("rewrite"),
            "ai_probability": result.get("ai_probability"),
            "ai_reduced_probability": result.get("ai_reduced_probability"),
            "quality_score": result.get("quality_score"),
            "detection_status_before": result.get("detection_status_before"),
            "detection_status_after": result.get("detection_status_after"),
        },
    )
    finish_task(
        task_id,
        {
            "rewrite": result.get("rewrite"),
            "ai_probability": result.get("ai_probability"),
            "ai_reduced_probability": result.get("ai_reduced_probability"),
            "quality_score": result.get("quality_score"),
            "detection_status_before": result.get("detection_status_before"),
            "detection_status_after": result.get("detection_status_after"),
        },
    )
    return result


@router.post("/scan", tags=["检测"], summary="检测文本 AI 风格风险",
             responses={200: {"model": ScanResponse, "description": "检测已返回；模型是否成功调用、是否证据不足需查看对应字段。"}, **error_responses(task=True, rate_limited=True)})
async def scan_document(request: ScanRequest, auth_context: dict = Security(_verify_token)):
    """清洗 → 语言/文体识别 → 统计特征 → 分块 Qwen 判断（与可选全文 PPL 测量并行）→ 评分融合与可选校准 → 可选 Azure 复核。"""
    text = _validate_request_text("scan", request, auth_context)
    task_id = _start_request_task("scan", request, auth_context, len(text))
    try:
        return await _execute_scan(task_id, text, request, auth_context)
    except ValueError as exc:
        logger.warning("task=%s step=api.scan.parse_error error=%s", task_id, exc)
        record_task_event(task_id, "api.scan.parse_error", status="failed", details={"error_type": type(exc).__name__})
        fail_task(task_id, "engine_parse_error")
        raise HTTPException(status_code=502, detail="底层引擎返回了无法解析的格式，请重试。", headers={"X-Task-ID": task_id})
    except Exception as exc:
        logger.exception("task=%s step=api.scan.error error=%s", task_id, exc)
        record_task_event(task_id, "api.scan.error", status="failed", details={"error_type": type(exc).__name__})
        fail_task(task_id, "engine_error")
        raise HTTPException(status_code=500, detail=f"检测引擎服务异常: {str(exc)}", headers={"X-Task-ID": task_id})


@router.post("/reduce", tags=["改写"], summary="改写文本并执行前后复检",
             responses={200: {"model": ReduceResponse, "description": "返回最终保留文本及前后风险分；rewrite=false 可表示失败或回滚。"}, **error_responses(task=True, forbidden=True, rate_limited=True)})
async def reduce_document(request: ScanRequest, auth_context: dict = Security(_verify_token)):
    """仅 Pro/管理员可用；Free 返回403。支持超长文本高风险分块改写、防截断校验、无效改写跳过冗余复检与回滚保护。"""
    text = _validate_request_text("reduce", request, auth_context)
    task_id = _start_request_task("reduce", request, auth_context, len(text))
    try:
        return await _execute_reduce(task_id, text, request, auth_context)
    except ValueError as exc:
        logger.warning("task=%s step=api.reduce.parse_error error=%s", task_id, exc)
        record_task_event(task_id, "api.reduce.parse_error", status="failed", details={"error_type": type(exc).__name__})
        fail_task(task_id, "engine_parse_error")
        raise HTTPException(status_code=502, detail="底层引擎返回了无法解析的格式，请重试。", headers={"X-Task-ID": task_id})
    except Exception as exc:
        logger.exception("task=%s step=api.reduce.error error=%s", task_id, exc)
        record_task_event(task_id, "api.reduce.error", status="failed", details={"error_type": type(exc).__name__})
        fail_task(task_id, "engine_error")
        raise HTTPException(status_code=500, detail=f"降 AI 引擎服务异常: {str(exc)}", headers={"X-Task-ID": task_id})


def _spawn_background_job(kind: str, task_id: str, text: str, request: ScanRequest, auth_context: dict) -> None:
    _store_job_state(task_id, {"status": "running", "client_id": auth_context["client_id"], "task_type": kind})

    async def runner() -> None:
        try:
            if kind == "scan":
                payload = await _execute_scan(task_id, text, request, auth_context)
            else:
                payload = await _execute_reduce(task_id, text, request, auth_context)
            _store_job_state(task_id, {
                "status": "success",
                "client_id": auth_context["client_id"],
                "task_type": kind,
                "payload": payload,
            })
        except ValueError as exc:
            logger.warning("task=%s step=api.%s.parse_error error=%s", task_id, kind, exc)
            record_task_event(task_id, f"api.{kind}.parse_error", status="failed", details={"error_type": type(exc).__name__})
            fail_task(task_id, "engine_parse_error")
            _store_job_state(task_id, {
                "status": "failed",
                "client_id": auth_context["client_id"],
                "task_type": kind,
                "http_status": 502,
                "detail": "底层引擎返回了无法解析的格式，请重试。",
            })
        except asyncio.CancelledError:
            record_task_event(task_id, f"api.{kind}.cancelled", status="failed", details={"error_type": "CancelledError"})
            fail_task(task_id, "engine_error")
            _store_job_state(task_id, {
                "status": "failed",
                "client_id": auth_context["client_id"],
                "task_type": kind,
                "http_status": 500,
                "detail": "作业已取消。",
            })
            raise
        except Exception as exc:
            logger.exception("task=%s step=api.%s.error error=%s", task_id, kind, exc)
            record_task_event(task_id, f"api.{kind}.error", status="failed", details={"error_type": type(exc).__name__})
            fail_task(task_id, "engine_error")
            label = "检测引擎服务异常" if kind == "scan" else "降 AI 引擎服务异常"
            _store_job_state(task_id, {
                "status": "failed",
                "client_id": auth_context["client_id"],
                "task_type": kind,
                "http_status": 500,
                "detail": f"{label}: {str(exc)}",
            })
        finally:
            _BACKGROUND_JOBS.pop(task_id, None)

    _BACKGROUND_JOBS[task_id] = asyncio.create_task(runner())


@router.post("/jobs/scan", status_code=202, tags=["异步作业"], summary="异步提交文本检测作业",
             responses={202: {"model": JobSubmitResponse}, **error_responses(task=True, rate_limited=True)})
async def submit_scan_job(request: ScanRequest, auth_context: dict = Security(_verify_token)):
    """立即返回 202 与 task_id，避免长文本或 CPU 评分触发网关超时。"""
    text = _validate_request_text("scan", request, auth_context)
    task_id = _start_request_task("scan", request, auth_context, len(text))
    _spawn_background_job("scan", task_id, text, request, auth_context)
    return {
        "task_id": task_id,
        "task_type": "scan",
        "status": "running",
        "poll_url": f"/api/tasks/{task_id}",
        "result_url": f"/api/jobs/{task_id}/result",
    }


@router.post("/jobs/reduce", status_code=202, tags=["异步作业"], summary="异步提交降 AI 改写作业",
             responses={202: {"model": JobSubmitResponse}, **error_responses(task=True, forbidden=True, rate_limited=True)})
async def submit_reduce_job(request: ScanRequest, auth_context: dict = Security(_verify_token)):
    """仅 Pro/管理员可用。立即返回 202 与 task_id，后台执行完整检测与改写。"""
    text = _validate_request_text("reduce", request, auth_context)
    task_id = _start_request_task("reduce", request, auth_context, len(text))
    _spawn_background_job("reduce", task_id, text, request, auth_context)
    return {
        "task_id": task_id,
        "task_type": "reduce",
        "status": "running",
        "poll_url": f"/api/tasks/{task_id}",
        "result_url": f"/api/jobs/{task_id}/result",
    }


@router.get("/jobs/{task_id}/result", tags=["异步作业"], summary="获取异步作业完整结果",
            responses={
                200: {"description": "作业已完成，返回完整检测或改写结果。"},
                202: {"model": JobResultPendingResponse, "description": "作业仍在执行中，返回实时阶段与进度。"},
                **error_responses(forbidden=True, missing=True),
            })
async def get_job_result(task_id: str, auth_context: dict = Security(_verify_token)):
    """需使用原作业调用方 Token 或管理员 Token；完整正文结果仅短时驻留内存，不落盘 SQLite。"""
    entry = _get_job_state(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="异步作业结果不存在或已过期，请通过 /api/tasks/{task_id} 查看脱敏摘要。")
    if not auth_context["can_view_all_tasks"] and entry["client_id"] != auth_context["client_id"]:
        raise HTTPException(status_code=403, detail="无权访问其他调用方的作业完整结果。")
    if entry["status"] == "running":
        task = get_task(task_id, client_id=None)
        progress = task["result"] if task else {"stage": "accepted", "progress": 0, "message": "任务执行中",
                                                "scan_phase": None, "completed_chunks": 0, "total_chunks": 0}
        return JSONResponse(status_code=202, content={"task_id": task_id, "status": "running", "result": progress})
    if entry["status"] == "failed":
        raise HTTPException(status_code=entry.get("http_status", 500), detail=entry.get("detail", "作业处理失败"),
                            headers={"X-Task-ID": task_id})
    return entry["payload"]


@router.get("/tasks", tags=["任务日志"], summary="查询任务列表",
            responses={200: {"model": TaskListResponse}, **error_responses(authenticated=False)})
async def task_history(
    request: Request,
    limit: int = Query(default=200, ge=1, le=200, description="返回条数上限，实际条数受服务端任务保留数量限制。"),
    offset: int = Query(default=0, ge=0, description="分页偏移量，可遍历全部保留的任务。"),
    source: Literal["demo", "test", "api"] | None = Query(default=None),
    task_type: Literal["scan", "reduce"] | None = Query(default=None),
    status: Literal["running", "success", "failed"] | None = Query(default=None),
    search: str | None = Query(default=None, max_length=100, description="按任务 ID 搜索。"),
):
    """按创建时间倒序返回最近任务的脱敏摘要，不包含原文、完整检测报告或改写内容。"""
    client_id, can_view_all = _task_query_scope(request)
    return {
        **query_tasks(client_id, limit=limit, offset=offset, source=source,
                      task_type=task_type, status=status, search=search),
        "can_view_all_tasks": can_view_all,
        "retention_limit": TASK_LOG_MAX_RECORDS,
    }


@router.get("/tasks/{task_id}", tags=["任务日志"], summary="轮询任务进度、结果摘要与执行轨迹",
            responses={200: {"model": TaskDetailResponse}, **error_responses(missing=True, authenticated=False)})
async def task_detail(task_id: str, request: Request):
    """查询进行中或已结束任务，适合轮询执行进度。不存在或已过期任务返回404。"""
    client_id, _ = _task_query_scope(request)
    task = get_task(task_id, client_id=client_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务记录不存在或已过期")
    return task
