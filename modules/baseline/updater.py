"""
个体抓挠健康基线更新模块（对齐最新 30 天绿灯中位数 + 新戴项圈适应期尖峰剥离 + 经验贝叶斯收缩）。

更新策略：
- 仅使用绿灯有效佩戴天（wear_minutes >= skin_green_wear_minutes 且 data_quality = 0），黄灯/红灯天绝不污染基线；
- 满 5 个绿灯天自动剔除前 1~2 天高于后续稳态中位数 1.5x 的新戴项圈不适应高抓挠；
- 1~6 个绿灯天向健康犬群体先验（0.65 次/有效佩戴小时）做经验贝叶斯收缩，>=7 天完全使用个体 30 天绿灯中位数；
- 基线结果写入 pet_dog_scratch_baseline.pet_skin_baseline（wpeb_mean 存储次/有效佩戴小时基线，baseline_mean 存储折算日抓挠次数基线）。
"""
from __future__ import annotations

import time

import numpy as np
from loguru import logger
from sqlalchemy import text

from config import settings
from db.client import AsyncSessionLocal
from modules.assessment.skin_ml import HistoricalDayPoint, compute_personal_baseline_rate


async def _update_one(device_id: int) -> None:
    async with AsyncSessionLocal() as db:
        tname = f"d_{device_id}"
        exists = (await db.execute(text("""
            SELECT COUNT(*) FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :tbl
        """), {"schema": settings.pg_schema_assessment, "tbl": tname})).scalar()
        if not exists:
            return

        a_tbl = f"`{settings.pg_schema_assessment}`.`{tname}`"
        rows = (await db.execute(text(f"""
            SELECT stat_date_ts, scratch_count, wear_minutes, data_quality
            FROM {a_tbl}
            WHERE data_quality = 0
            ORDER BY stat_date_ts DESC
            LIMIT 45
        """))).fetchall()
        if not rows:
            return

        latest_ts = int(rows[0].stat_date_ts) + 86_400_000
        hist = [
            HistoricalDayPoint(
                stat_date_ts=int(r.stat_date_ts),
                wear_minutes=int(r.wear_minutes or 0),
                scratch_count=int(r.scratch_count or 0),
                data_quality=int(r.data_quality or 0),
            )
            for r in rows
        ]
        base_rate_h, n_g30, total_green = compute_personal_baseline_rate(
            history=hist,
            today_ts=latest_ts,
            today_qt="red",
            today_rate=0.0,
        )

        green_rows = [r for r in rows if int(r.wear_minutes or 0) >= settings.skin_green_wear_minutes]
        avg_wear_h = (
            float(np.median([float(r.wear_minutes) / 60.0 for r in green_rows]))
            if green_rows
            else 18.0
        )
        cur_mean = round(base_rate_h * max(avg_wear_h, 16.0), 2)
        counts = [float(r.scratch_count or 0) for r in green_rows[:30]]
        cur_std = round(max(float(np.std(counts)) if len(counts) >= 3 else 0.0, settings.baseline_std_floor), 2)
        rates_h = [
            float(r.scratch_count or 0) / max(1.0, float(r.wear_minutes) / 60.0)
            for r in green_rows[:30]
        ]
        rate_std = round(max(float(np.std(rates_h)) if len(rates_h) >= 3 else 0.0, 0.25), 4)

        confidence = round(min(total_green / 7.0, 1.0), 2)
        phase = (
            0 if total_green < 3 else
            1 if total_green < 7 else
            2 if total_green < 30 else 3
        )
        now_ms = int(time.time() * 1000)

        await db.execute(text(f"""
            INSERT INTO `{settings.pg_schema_baseline}`.pet_skin_baseline
                (device_id, baseline_mean, baseline_std, temp_coef,
                 valid_days, eval_phase, confidence,
                 wpeb_mean, wpeb_std, last_updated_ts, created_at)
            VALUES
                (:did, :mean, :std, 0.0,
                 :valid_days, :phase, :confidence,
                 :rate_h, :rate_std, :now_ms, :now_ms)
            ON DUPLICATE KEY UPDATE
                baseline_mean   = VALUES(baseline_mean),
                baseline_std    = VALUES(baseline_std),
                valid_days      = VALUES(valid_days),
                eval_phase      = VALUES(eval_phase),
                confidence      = VALUES(confidence),
                wpeb_mean       = VALUES(wpeb_mean),
                wpeb_std        = VALUES(wpeb_std),
                last_updated_ts = VALUES(last_updated_ts)
        """), {
            "did":        device_id,
            "mean":       cur_mean,
            "std":        cur_std,
            "valid_days": min(n_g30, 30),
            "phase":      phase,
            "confidence": confidence,
            "rate_h":     round(base_rate_h, 4),
            "rate_std":   rate_std,
            "now_ms":     now_ms,
        })
        await db.commit()
        logger.info(
            "基线更新完成 device={} rate_per_h={:.4f} count_equiv={:.2f} green_30d={} phase={}",
            device_id, base_rate_h, cur_mean, n_g30, phase,
        )


async def run_baseline_update() -> None:
    """对所有注册设备刷新 30 天绿灯个体基线。"""
    async with AsyncSessionLocal() as db:
        devices = (await db.execute(text(
            "SELECT device_id FROM device_sync_state"
        ))).fetchall()

    for row in devices:
        try:
            await _update_one(int(row.device_id))
        except Exception:
            logger.exception("基线更新失败 device={}", row.device_id)
