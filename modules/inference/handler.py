from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import numpy as np

from config import settings
from modules.inference.labels import BehaviorLabel

router = APIRouter()


class ImuSample(BaseModel):
    ts_ms: int    # UTC 毫秒时间戳
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


class BehaviorEvent(BaseModel):
    behavior_type: int   # BehaviorLabel 枚举值
    behavior_name: str   # 人类可读的行为名称
    start_time: int      # UTC 毫秒
    end_time: int        # UTC 毫秒
    confidence: float


class InferenceRequest(BaseModel):
    device_sn: str
    samples: list[ImuSample] = Field(..., min_length=1)


class InferenceResponse(BaseModel):
    device_sn: str
    events: list[BehaviorEvent]
    scratch_count: int


_LABEL_NAMES = {
    BehaviorLabel.UNKNOWN:  "unknown",
    BehaviorLabel.MOVEMENT: "movement",
    BehaviorLabel.SLEEP:    "sleep",
    BehaviorLabel.SCRATCH:  "scratch",
    BehaviorLabel.NOT_WORN: "not_worn",
}


@router.get("/status")
async def inference_status():
    """查看服务端行为识别开关状态（默认已屏蔽，改由项圈端侧推理）。"""
    return {
        "server_behavior_inference_enabled": bool(settings.enable_server_behavior_inference),
        "mode": "server_tdengine" if settings.enable_server_behavior_inference else "edge_on_device",
        "detail": (
            "服务端行为识别开启中"
            if settings.enable_server_behavior_inference
            else "服务端行为识别已屏蔽：当前由项圈端侧直接完成行为识别并上报事件"
        ),
    }


@router.post("/predict", response_model=InferenceResponse)
async def predict(req: InferenceRequest):
    """接收 IMU 采样数据，返回行为事件列表及抓挠次数（默认已屏蔽，需显式开启 ENABLE_SERVER_BEHAVIOR_INFERENCE=true）。"""
    if not settings.enable_server_behavior_inference:
        raise HTTPException(
            status_code=503,
            detail="服务端行为识别已屏蔽（已切换为项圈端侧推理，无需调用服务端 /predict）",
        )

    from modules.inference.model import get_classifier

    try:
        clf = get_classifier()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    samples_sorted = sorted(req.samples, key=lambda s: s.ts_ms)
    base_ts_ms = samples_sorted[0].ts_ms

    data = np.array(
        [[s.ax, s.ay, s.az, s.gx, s.gy, s.gz] for s in samples_sorted],
        dtype=np.float32,
    )

    raw_events = clf.predict(data, base_ts_ms)
    events = [
        BehaviorEvent(
            behavior_type=e["behavior_type"],
            behavior_name=_LABEL_NAMES.get(e["behavior_type"], "unknown"),
            start_time=e["start_time"],
            end_time=e["end_time"],
            confidence=e["confidence"],
        )
        for e in raw_events
    ]
    scratch_count = sum(1 for e in events if e.behavior_type == BehaviorLabel.SCRATCH)
    return InferenceResponse(
        device_sn=req.device_sn,
        events=events,
        scratch_count=scratch_count,
    )
