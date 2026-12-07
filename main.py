from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv


load_dotenv()  # 必须在其他业务模块 import 前执行

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from api.detect import api_description, cancel_background_jobs, router as detect_router
from services.bailian_client import BAILIAN_MODEL
from services.checker import (
    API_SOURCE,
    AZURE_DEFAULT_MODEL,
    ENGINE_VERSION,
    OLLAMA_DEFAULT_MODEL,
    OPENROUTER_DEFAULT_MODEL,
    close_remote_clients,
)
from services.model_client import DETECTION_PROVIDER, close_model_client, default_model, start_model_client
from services.probability_client import close_probability_client, start_probability_client
from services.task_log import close_task_log


@asynccontextmanager
async def lifespan(app: FastAPI):
    await start_model_client()
    await start_probability_client()
    try:
        yield
    finally:
        await cancel_background_jobs()
        await close_model_client()
        await close_probability_client()
        await close_remote_clients()
        close_task_log()


app = FastAPI(title="AIGC Checker Engine", version=ENGINE_VERSION, description=api_description(), lifespan=lifespan,
              openapi_tags=[{"name": "检测", "description": "文本风险分、原文实测指标、可选校准与 Azure 条件复核。"},
                            {"name": "改写", "description": "Pro 改写（支持长文本分块改写）、前后复检与回滚保护。"},
                            {"name": "异步作业", "description": "非阻塞提交检测/改写作业并获取完整结果，避免长请求网关超时。"},
                            {"name": "任务日志", "description": "查询保留任务的脱敏记录与执行进度（支持 TASKS_REQUIRE_AUTH 按需鉴权）。"}])
app.include_router(detect_router, prefix="/api")

_DEMO_PAGE = Path(__file__).with_name("web") / "demo.html"
_TASKS_PAGE = Path(__file__).with_name("web") / "tasks.html"
_FLOWCHART_PAGE = Path(__file__).with_name("web") / "flowchart.html"
_SCAN_FLOWCHART_PAGE = Path(__file__).with_name("web") / "scan-flowchart.html"
_TOKEN_SCRIPT = Path(__file__).with_name("web") / "daily-token.js"
_EXECUTION_SCRIPT = Path(__file__).with_name("web") / "execution-log.js"
_HISTORY_SCRIPT = Path(__file__).with_name("web") / "task-history.js"

_ASSET_CACHE: dict[Path, tuple[int, str]] = {}


def _read_asset_cached(path: Path) -> str:
    """按文件 mtime 缓存前端模板与脚本，减少磁盘重复读取且支持开发期热更新。"""
    mtime = path.stat().st_mtime_ns
    cached = _ASSET_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    content = path.read_text(encoding="utf-8")
    _ASSET_CACHE[path] = (mtime, content)
    return content


@app.get("/health", include_in_schema=False)
async def health():
    """容器存活检查，不调用模型服务。"""
    return {"status": "ok"}


def _render_demo_page(initial_view: str = "demo") -> str:
    """加载前端页面并注入非敏感运行配置；绝不把真实 Token 写进 HTML。"""
    html = _read_asset_cached(_DEMO_PAGE)
    active_model = default_model()
    replacements = {
        "__DAILY_TOKEN_SCRIPT__": _read_asset_cached(_TOKEN_SCRIPT),
        "__EXECUTION_LOG_SCRIPT__": _read_asset_cached(_EXECUTION_SCRIPT),
        "__TASK_HISTORY_SCRIPT__": _read_asset_cached(_HISTORY_SCRIPT),
        "__INITIAL_VIEW__": initial_view,
        "__API_SOURCE__": DETECTION_PROVIDER,
        "__DEFAULT_MODEL__": active_model,
        "__OLLAMA_DEFAULT_MODEL__": OLLAMA_DEFAULT_MODEL,
        "__BAILIAN_DEFAULT_MODEL__": BAILIAN_MODEL,
        "__AZURE_DEFAULT_MODEL__": AZURE_DEFAULT_MODEL,
        "__OPENROUTER_DEFAULT_MODEL__": OPENROUTER_DEFAULT_MODEL,
    }
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value)
    return html


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def get_demo_page():
    return HTMLResponse(content=_render_demo_page("demo"), headers={"Cache-Control": "no-store"})


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
async def get_demo_alias():
    return HTMLResponse(content=_render_demo_page("demo"), headers={"Cache-Control": "no-store"})


@app.get("/demo/flow", include_in_schema=False)
async def get_demo_flowchart():
    return FileResponse(_FLOWCHART_PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/demo/flow/scan", include_in_schema=False)
async def get_scan_flowchart():
    return FileResponse(_SCAN_FLOWCHART_PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/test", response_class=HTMLResponse, include_in_schema=False)
async def get_test_page():
    return HTMLResponse(content=_render_demo_page("test"), headers={"Cache-Control": "no-store"})


@app.get("/tasks", response_class=HTMLResponse, include_in_schema=False)
async def get_tasks_page():
    html = _read_asset_cached(_TASKS_PAGE).replace(
        "__DAILY_TOKEN_SCRIPT__", _read_asset_cached(_TOKEN_SCRIPT)
    )
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})
