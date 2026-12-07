from __future__ import annotations

import json
import os
import queue
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services.task_progress import task_progress


TASK_LOG_DB_PATH = Path(os.getenv("TASK_LOG_DB_PATH", "data/task_logs.db"))
TASK_LOG_MAX_RECORDS = max(20, int(os.getenv("TASK_LOG_MAX_RECORDS", "200")))

_LOCK = threading.RLock()
_INITIALIZED = False
_CONN: sqlite3.Connection | None = None
_CONN_PATH: Path | None = None
_EVENT_QUEUE: queue.Queue = queue.Queue()
_WRITER_THREAD: threading.Thread | None = None
_SENSITIVE_KEYS = {
    "content",
    "text",
    "prompt",
    "user_prompt",
    "system_prompt",
    "messages",
    "original",
    "reduced",
    "revised",
}
_IDENTIFIER_KEYS = {"model", "target_model", "requested_model", "deployment", "requested_api_source"}
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,159}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None = None) -> str:
    return (value or _now()).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _open_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=5, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL DEFAULT 'unknown',
            task_type TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            plan TEXT NOT NULL,
            requested_api_source TEXT,
            requested_model TEXT,
            char_count INTEGER NOT NULL DEFAULT 0,
            result_summary TEXT,
            error_code TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            duration_ms INTEGER
        );

        CREATE TABLE IF NOT EXISTS task_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            step TEXT NOT NULL,
            status TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TEXT NOT NULL,
            elapsed_ms INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY(task_id) REFERENCES tasks(task_id) ON DELETE CASCADE,
            UNIQUE(task_id, sequence)
        );

        CREATE INDEX IF NOT EXISTS idx_tasks_created_at
            ON tasks(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_task_events_task_sequence
            ON task_events(task_id, sequence);
        """
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
    if "client_id" not in columns:
        connection.execute("ALTER TABLE tasks ADD COLUMN client_id TEXT NOT NULL DEFAULT 'unknown'")


def _get_connection() -> sqlite3.Connection:
    """复用持久 SQLite WAL 连接，路径切换或重置时自动平滑重连。"""
    global _INITIALIZED, _CONN, _CONN_PATH
    target_path = Path(TASK_LOG_DB_PATH)
    with _LOCK:
        if _CONN is not None and (_CONN_PATH != target_path or not _INITIALIZED):
            try:
                _CONN.close()
            except Exception:
                pass
            _CONN = None
            _CONN_PATH = None
        if _CONN is None:
            _CONN = _open_connection(target_path)
            _CONN_PATH = target_path
            _ensure_schema(_CONN)
            _INITIALIZED = True
        elif not _INITIALIZED:
            _ensure_schema(_CONN)
            _INITIALIZED = True
        return _CONN


def _initialize() -> None:
    _get_connection()


def _write_events_batch(batch: list[tuple[Path, str, str, str | None, dict[str, Any], datetime]]) -> None:
    with _LOCK:
        current_target = Path(TASK_LOG_DB_PATH)
        relevant = [item for item in batch if item[0] == current_target]
        if not relevant:
            return
        connection = _get_connection()
        with connection:
            for _, task_id, step, status, safe_details, now in relevant:
                task = connection.execute(
                    "SELECT created_at FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if not task:
                    continue
                created_at = datetime.fromisoformat(task["created_at"].replace("Z", "+00:00"))
                elapsed_ms = max(0, int((now - created_at).total_seconds() * 1000))
                sequence = connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM task_events WHERE task_id = ?",
                    (task_id,),
                ).fetchone()[0]
                connection.execute(
                    """
                    INSERT INTO task_events (
                        task_id, sequence, step, status, details, created_at, elapsed_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        sequence,
                        step,
                        _event_status(step, status),
                        json.dumps(safe_details, ensure_ascii=False, separators=(",", ":")),
                        _iso(now),
                        elapsed_ms,
                    ),
                )
                connection.execute(
                    "UPDATE tasks SET updated_at = ? WHERE task_id = ?",
                    (_iso(now), task_id),
                )


def _writer_loop() -> None:
    while True:
        first = _EVENT_QUEUE.get()
        batch = [first]
        try:
            while len(batch) < 32:
                try:
                    batch.append(_EVENT_QUEUE.get_nowait())
                except queue.Empty:
                    break
            try:
                _write_events_batch(batch)
            except Exception:
                # Never kill the background writer on transient SQLite errors.
                pass
        finally:
            for _ in batch:
                _EVENT_QUEUE.task_done()


def _ensure_writer() -> None:
    global _WRITER_THREAD
    if _WRITER_THREAD is not None and _WRITER_THREAD.is_alive():
        return
    with _LOCK:
        if _WRITER_THREAD is None or not _WRITER_THREAD.is_alive():
            _WRITER_THREAD = threading.Thread(target=_writer_loop, name="task-log-writer", daemon=True)
            _WRITER_THREAD.start()


def flush_task_logs() -> None:
    """等待后台事件队列落盘，确保查询和终态更新强一致。"""
    if _WRITER_THREAD is not None and _WRITER_THREAD.is_alive():
        _EVENT_QUEUE.join()


def close_task_log() -> None:
    """应用关闭时刷盘并关闭持久数据库连接。"""
    global _CONN, _CONN_PATH, _INITIALIZED
    flush_task_logs()
    with _LOCK:
        if _CONN is not None:
            try:
                _CONN.close()
            except Exception:
                pass
        _CONN = None
        _CONN_PATH = None
        _INITIALIZED = False


def _safe_value(key: str, value: Any) -> Any:
    """Only persist operational metadata; user text and prompts are always removed."""
    if key.lower() in _SENSITIVE_KEYS:
        return "[内容已隐藏]"
    if key.lower() in _IDENTIFIER_KEYS and isinstance(value, str) and not _SAFE_IDENTIFIER_RE.fullmatch(value):
        return "[自定义值已隐藏]"
    if isinstance(value, BaseException):
        return value.__class__.__name__
    if isinstance(value, dict):
        return {str(k): _safe_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_value(key, item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value[:240] if isinstance(value, str) else value
    return str(value)[:240]


def _safe_details(details: dict[str, Any] | None) -> dict[str, Any]:
    return {str(key): _safe_value(str(key), value) for key, value in (details or {}).items()}


def _event_status(step: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    lowered = step.lower()
    if any(part in lowered for part in ("failure", "error", "rollback")):
        return "failed"
    if "skip" in lowered:
        return "skipped"
    if any(part in lowered for part in ("finish", "complete", "merge", "return")):
        return "success"
    if any(part in lowered for part in ("start", "call", "accept", "trigger")):
        return "running"
    return "info"


def start_task(
    task_id: str,
    client_id: str,
    task_type: str,
    source: str,
    plan: str,
    requested_api_source: str | None,
    requested_model: str | None,
    char_count: int,
) -> None:
    flush_task_logs()
    now = _iso()
    normalized_source = source if source in {"demo", "test", "api"} else "api"
    with _LOCK:
        connection = _get_connection()
        with connection:
            connection.execute(
                """
                INSERT INTO tasks (
                    task_id, client_id, task_type, source, status, plan,
                    requested_api_source, requested_model, char_count,
                    result_summary, error_code, created_at, updated_at, duration_ms
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, NULL, NULL, ?, ?, NULL)
                """,
                (
                    task_id,
                    client_id,
                    task_type,
                    normalized_source,
                    plan,
                    _safe_value("requested_api_source", requested_api_source),
                    _safe_value("requested_model", requested_model),
                    char_count,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                DELETE FROM tasks
                WHERE task_id IN (
                    SELECT task_id FROM tasks
                    ORDER BY created_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (TASK_LOG_MAX_RECORDS,),
            )


def record_task_event(
    task_id: str | None,
    step: str,
    *,
    status: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """非阻塞入队写入脱敏事件，不阻塞 FastAPI 异步事件循环；读取或结束任务前自动刷盘。"""
    if not task_id:
        return
    _ensure_writer()
    _EVENT_QUEUE.put((Path(TASK_LOG_DB_PATH), task_id, step, status, _safe_details(details), _now()))


def finish_task(task_id: str, result_summary: dict[str, Any]) -> None:
    _finish_task(task_id, status="success", result_summary=result_summary, error_code=None)


def fail_task(task_id: str, error_code: str) -> None:
    _finish_task(task_id, status="failed", result_summary=None, error_code=error_code)


def _finish_task(
    task_id: str,
    *,
    status: str,
    result_summary: dict[str, Any] | None,
    error_code: str | None,
) -> None:
    flush_task_logs()
    now = _now()
    with _LOCK:
        connection = _get_connection()
        with connection:
            task = connection.execute(
                "SELECT created_at FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not task:
                return
            created_at = datetime.fromisoformat(task["created_at"].replace("Z", "+00:00"))
            duration_ms = max(0, int((now - created_at).total_seconds() * 1000))
            connection.execute(
                """
                UPDATE tasks
                SET status = ?, result_summary = ?, error_code = ?, updated_at = ?, duration_ms = ?
                WHERE task_id = ?
                """,
                (
                    status,
                    json.dumps(_safe_details(result_summary), ensure_ascii=False, separators=(",", ":"))
                    if result_summary is not None
                    else None,
                    error_code,
                    _iso(now),
                    duration_ms,
                    task_id,
                ),
            )


def _task_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item.pop("client_id", None)
    raw_summary = item.pop("result_summary", None)
    item["result"] = json.loads(raw_summary) if raw_summary else None
    item["returned_at"] = item["updated_at"] if item["status"] != "running" else None
    return item


def list_tasks(client_id: str | None, limit: int = 30) -> list[dict[str, Any]]:
    return query_tasks(client_id, limit=limit)["items"]


def query_tasks(
    client_id: str | None,
    *,
    limit: int = 30,
    offset: int = 0,
    source: str | None = None,
    task_type: str | None = None,
    status: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """Filter and paginate the entire retained history within the caller's scope."""
    _initialize()
    safe_limit = max(1, min(limit, TASK_LOG_MAX_RECORDS))
    clauses, params = [], []
    for column, value in (("client_id", client_id), ("source", source),
                          ("task_type", task_type), ("status", status)):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if search:
        clauses.append("instr(lower(task_id), lower(?)) > 0")
        params.append(search)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    flush_task_logs()
    with _LOCK:
        connection = _get_connection()
        total = connection.execute("SELECT COUNT(*) FROM tasks" + where, params).fetchone()[0]
        rows = connection.execute(
            "SELECT * FROM tasks" + where + " ORDER BY created_at DESC, task_id DESC LIMIT ? OFFSET ?",
            [*params, safe_limit, max(0, offset)],
        ).fetchall()
    return {"items": [_task_row(row) for row in rows], "total": total}


def _execution_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """从脱敏事件中汇总模型调用尝试、成功与失败状态。"""
    primary_provider = "ollama"
    configured_local_models: list[str] = []
    local_models: list[str] = []
    heuristic_chunks = 0
    local_attempts = 0
    local_successes = 0
    local_failures = 0
    remote_review_attempts = 0
    remote_review_successes = 0
    remote_review_failures = 0
    remote: dict[str, dict[str, Any]] = {}

    def append_unique(items: list[str], value: Any) -> None:
        if isinstance(value, str) and value and value not in items and value != "default":
            items.append(value)

    for event in events:
        step = event["step"]
        details = event.get("details", {})
        if step == "scan.start":
            primary_provider = details.get("scan_source", "ollama")
            append_unique(configured_local_models, details.get("scan_model"))
        elif step == "judge.route.qwen":
            primary_provider = details.get("provider", primary_provider)
            append_unique(local_models, details.get("model"))
            local_attempts += 1
        elif step == "judge.qwen.finish":
            append_unique(local_models, details.get("model"))
            local_successes += 1
        elif step == "judge.qwen.fallback":
            append_unique(local_models, details.get("model"))
            local_failures += 1
        elif step == "judge.route.heuristic":
            heuristic_chunks += 1

        if step in {"provider.azure.call", "provider.azure.success", "provider.azure.failure"}:
            provider_key = "azure"
            model = details.get("deployment")
        elif step in {
            "provider.openrouter.call",
            "provider.openrouter.proxy_call",
            "provider.openrouter.success",
            "provider.openrouter.failure",
        }:
            provider_key = "openrouter"
            model = details.get("model")
        else:
            continue

        provider = remote.setdefault(
            provider_key,
            {
                "provider": provider_key,
                "display_name": "Microsoft Azure GPT" if provider_key == "azure" else "OpenRouter",
                "models": [],
                "purposes": [],
                "attempts": 0,
                "successes": 0,
                "failures": 0,
            },
        )
        append_unique(provider["models"], model)
        append_unique(provider["purposes"], details.get("purpose"))

        if step.endswith(".call") or step.endswith(".proxy_call"):
            provider["attempts"] += 1
            if details.get("purpose") == "remote_review":
                remote_review_attempts += 1
        elif step.endswith(".success"):
            provider["successes"] += 1
            if details.get("purpose") == "remote_review":
                remote_review_successes += 1
        elif step.endswith(".failure"):
            provider["failures"] += 1
            if details.get("purpose") == "remote_review":
                remote_review_failures += 1

    def call_status(attempts: int, successes: int, failures: int) -> str:
        if attempts == 0:
            return "not_called"
        if successes > 0 and failures > 0:
            return "partial"
        if successes >= attempts and failures == 0:
            return "success"
        if failures >= attempts and successes == 0:
            return "failed"
        # 兼容新增终态日志之前产生的历史任务；不能把“发起调用”误报为成功。
        return "unknown"

    local_status = call_status(local_attempts, local_successes, local_failures)
    for provider in remote.values():
        provider["calls"] = provider["attempts"]  # 保留旧前端字段兼容性
        provider["pending"] = max(
            provider["attempts"] - provider["successes"] - provider["failures"], 0
        )
        provider["status"] = call_status(
            provider["attempts"], provider["successes"], provider["failures"]
        )

    return {
        "local": {
            "provider": primary_provider,
            "display_name": "阿里云百炼 / Qwen" if primary_provider == "bailian" else "Ollama / Qwen",
            "called": local_attempts > 0,
            "models": local_models,
            "configured_models": configured_local_models,
            "calls": local_attempts,
            "attempts": local_attempts,
            "successes": local_successes,
            "failures": local_failures,
            "pending": max(local_attempts - local_successes - local_failures, 0),
            "status": local_status,
            "heuristic_chunks": heuristic_chunks,
        },
        "third_party": list(remote.values()),
        "detection_modes": [
            {
                "key": "local_qwen",
                "name": "百炼 Qwen 判别" if primary_provider == "bailian" else "本地 Qwen 判别",
                "description": "分块交给配置的 Qwen 提供方判断，并融合统计特征得分。",
                "count": local_attempts,
                "attempts": local_attempts,
                "successes": local_successes,
                "failures": local_failures,
                "active": local_attempts > 0,
            },
            {
                "key": "statistics",
                "name": "统计直算",
                "description": "短文本或结构化分块跳过模型，直接计算统计特征。",
                "count": heuristic_chunks,
                "active": heuristic_chunks > 0,
            },
            {
                "key": "qwen_fallback",
                "name": "Qwen 失败回退",
                "description": "Qwen 调用失败后，自动回退到统计特征计算。",
                "count": local_failures,
                "active": local_failures > 0,
            },
            {
                "key": "remote_review",
                "name": "远端大模型复核",
                "description": "边界或低置信度结果由 Azure GPT 复核。",
                "count": remote_review_attempts,
                "successes": remote_review_successes,
                "failures": remote_review_failures,
                "active": remote_review_attempts > 0,
            },
        ],
    }


def get_task(task_id: str, client_id: str | None) -> dict[str, Any] | None:
    flush_task_logs()
    with _LOCK:
        connection = _get_connection()
        if client_id is None:
            task = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        else:
            task = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND client_id = ?",
                (task_id, client_id),
            ).fetchone()
        if not task:
            return None
        events = connection.execute(
            """
            SELECT sequence, step, status, details, created_at, elapsed_ms
            FROM task_events
            WHERE task_id = ?
            ORDER BY sequence ASC
            """,
            (task_id,),
        ).fetchall()

    result = _task_row(task)
    result["events"] = [
        {
            **{key: event[key] for key in ("sequence", "step", "status", "created_at", "elapsed_ms")},
            "details": json.loads(event["details"]),
        }
        for event in events
    ]
    result["execution_summary"] = _execution_summary(result["events"])
    result["result"] = task_progress(result)
    return result
