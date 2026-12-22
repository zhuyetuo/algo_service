import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy import text

from config import settings
from db.client import init_db, close_db, AsyncSessionLocal
from log import setup_logging

setup_logging()
from modules.inference.handler import router as inference_router
from modules.assessment.evaluator import router as assessment_router
from modules.assessment.skin_ml import get_skin_ensemble_status
from scheduler.jobs import start_scheduler, stop_scheduler


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    start_scheduler()
    yield
    stop_scheduler()
    await close_db()


app = FastAPI(
    title="Algo Service",
    version="0.2.0",
    description="宠物项圈皮肤健康评估服务（行为识别已迁移至端侧，服务端专职每日皮肤健康评估与个体基线更新）",
    lifespan=lifespan,
)

app.include_router(inference_router, prefix="/api/v1/inference", tags=["inference (disabled-edge)"])
app.include_router(assessment_router, prefix="/api/v1/assessment", tags=["assessment"])


@app.get("/health", tags=["ops"])
async def health():
    need_td = bool(settings.enable_server_behavior_inference or settings.enable_tdengine_env_sync)
    skin_st = get_skin_ensemble_status()
    result = {
        "status": "ok",
        "mysql": "ok",
        "tdengine": "ok" if need_td else "disabled",
        "behavior_inference": "server" if settings.enable_server_behavior_inference else "disabled (edge_on_device)",
        "skin_model": skin_st,
    }

    # 检测 MySQL
    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception as e:
        result["mysql"] = str(e)
        result["status"] = "degraded"

    # 仅在开启服务端原始 IMU 推理或 TDengine 环境同步时检测 TDengine
    if need_td:
        try:
            url = f"http://{settings.td_host}:{settings.td_port}/rest/sql"
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.post(
                    url,
                    content="SELECT SERVER_VERSION()",
                    auth=(settings.td_user, settings.td_password),
                )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
        except Exception as e:
            result["tdengine"] = str(e)
            result["status"] = "degraded"

    if not skin_st.get("available"):
        result["status"] = "degraded"

    return result
