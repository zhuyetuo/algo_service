"""
每日硬件行为 C 评分评估模块（16/19 维三模型融合评估算法，输出 C0 / C1 / C2 + c_value + is_red_flag）。

职责边界：
- 算法侧仅基于端侧上报的行为事件（pet_dog_behavior.d_{device_id}）输出硬件行为等级 C0 / C1 / C2、
  C 评分 c_value (0~100) 与红旗标记 is_red_flag；
- 综合皮肤等级 S 由后端结合 C 等级及其他维度（问卷、复查等）判定，本服务不输出 S 等级。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone as dt_tz
import json
import time

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db.client import AsyncSessionLocal, ensure_petos_cscore_table, get_session
from modules.assessment.queries import summarize_day_behavior_intervals
from modules.assessment.skin_ml import (
    BehaviorCEvalResult,
    HistoricalDayPoint,
    evaluate_daily_c_score,
)
from timezones import canonical_name as canonical_tz, resolve as resolve_tz

router = APIRouter()


# ---------------------------------------------------------------------------
# 兼容旧单测与历史子分项计算的辅助函数
# ---------------------------------------------------------------------------

@dataclass
class PhaseThreshold:
    z: float
    consec: int
    avg_z: float


def get_threshold(valid_days: int) -> PhaseThreshold | None:
    if valid_days < 3:
        return None
    if valid_days < 14:
        return PhaseThreshold(
            settings.phase1_threshold_z,
            settings.phase1_threshold_consec,
            settings.phase1_threshold_avgz,
        )
    if valid_days < 30:
        return PhaseThreshold(
            settings.phase2_threshold_z,
            settings.phase2_threshold_consec,
            settings.phase2_threshold_avgz,
        )
    return PhaseThreshold(
        settings.phase3_threshold_z,
        settings.phase3_threshold_consec,
        settings.phase3_threshold_avgz,
    )


def eval_phase(valid_days: int) -> int:
    if valid_days < 3:
        return 0
    if valid_days < 14:
        return 1
    if valid_days < 30:
        return 2
    return 3


def _calc_s1(zscore: float) -> float:
    if zscore <= 0:
        return 0.0
    return min(zscore / 4.0 * 25.0, 25.0)


def _calc_s2(wpeb: float, wpeb_mean: float, wpeb_std: float) -> float:
    std_eff = max(wpeb_std, settings.baseline_std_floor_wpeb)
    z = (wpeb - wpeb_mean) / std_eff
    if z <= 0:
        return 0.0
    return min(z / 4.0 * 25.0, 25.0)


def _calc_s3(night_scratch_count: int, night_sleep_segments: int) -> float:
    if night_scratch_count == 0:
        scratch_score = 0
    elif night_scratch_count <= 2:
        scratch_score = 5
    elif night_scratch_count <= 5:
        scratch_score = 9
    else:
        scratch_score = 12

    if night_sleep_segments <= 1:
        frag_score = 0
    elif night_sleep_segments <= 3:
        frag_score = 3
    else:
        frag_score = 8

    return float(scratch_score + frag_score)


def _calc_s4(avg_temp: float | None, worn_loose_minutes: float) -> float:
    if avg_temp is None or worn_loose_minutes > 240:
        return 0.0
    if avg_temp < 38.0:
        return 0.0
    if avg_temp < 39.2:
        return 2.0
    if avg_temp <= 39.7:
        return 6.0
    return 10.0


def _calc_s6(env_temp: float | None, env_humidity: float | None) -> float:
    score = 0.0
    if env_temp is not None:
        if env_temp > 30:
            score -= 2
        elif env_temp < 10:
            score += 1
    if env_humidity is not None:
        if env_humidity < 40:
            score += 2
        elif env_humidity > 80:
            score -= 1
    return float(max(-5.0, min(5.0, score)))


def _day_start_utc_ms(ts_ms: int, tz_name: str | None) -> int:
    if not tz_name or tz_name == "UTC":
        return (ts_ms // 86_400_000) * 86_400_000
    tz = resolve_tz(tz_name)
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=dt_tz.utc).astimezone(tz)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def _date_str_to_day_start_ms(date_str: str, tz_name: str | None) -> int:
    tz = resolve_tz(tz_name)
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=tz)
    return int(dt.timestamp() * 1000)


def _ts_to_local_date(ts_ms: int, tz_name: str | None) -> str:
    tz = resolve_tz(tz_name)
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=dt_tz.utc).astimezone(tz)
    return dt.strftime("%Y-%m-%d")


def _score_to_level(score: float) -> int:
    return min(int(score // 10), 10)


def _sleep_status(sleep_ratio: float, wear_min: int) -> int:
    if wear_min < 120:
        return 0
    if sleep_ratio >= 0.25:
        return 0
    if sleep_ratio >= 0.10:
        return 1
    return 2


def _move_status(active_ratio: float, wear_min: int) -> int:
    if wear_min < 120:
        return 0
    if 0.15 <= active_ratio <= 0.65:
        return 0
    if 0.05 <= active_ratio < 0.15 or 0.65 < active_ratio <= 0.80:
        return 1
    return 2


def _scratch_status(alert_level: int) -> int:
    if alert_level == 0:
        return 0
    if alert_level == 1:
        return 1
    return 2


def _get_alert_level(consec: int) -> int:
    if consec >= 5:
        return 3
    if consec >= 3:
        return 2
    if consec >= 2:
        return 1
    return 0


# ---------------------------------------------------------------------------
# 数据库辅助：绑定上下文解析、评估分表扩展列（纯 C 命名）、历史轨迹加载
# ---------------------------------------------------------------------------

async def _resolve_device_context(
    db: AsyncSession,
    device_id: int,
    user_timezone: str | None = None,
    bind_id: int | None = None,
    pet_id: int | None = None,
) -> tuple[str, int | None, int]:
    tz_out = user_timezone
    bid_out = bind_id
    pid_out = int(pet_id or 0)

    if not tz_out or pid_out == 0 or bid_out is None:
        try:
            row = (await db.execute(text(f"""
                SELECT dbh.bind_id,
                       COALESCE(dbh.pet_id, d.pet_id, 0) AS pet_id,
                       NULLIF(lp.timezone, '') AS lp_tz,
                       NULLIF(u.timezone, '')  AS u_tz
                FROM {settings.biz_schema}.device d
                LEFT JOIN {settings.biz_schema}.device_bind_history dbh
                       ON dbh.device_id = d.id AND dbh.bind_status = 1 AND dbh.deleted_at IS NULL
                LEFT JOIN {settings.biz_schema}.learning_period lp
                       ON lp.pet_id = COALESCE(dbh.pet_id, d.pet_id) AND lp.deleted_at IS NULL
                LEFT JOIN {settings.biz_schema}.`user` u
                       ON u.id = COALESCE(dbh.user_id, d.user_id)
                WHERE d.id = :did
                ORDER BY dbh.bind_id DESC
                LIMIT 1
            """), {"did": device_id})).fetchone()
            if row:
                if bid_out is None and row.bind_id is not None:
                    bid_out = int(row.bind_id)
                if pid_out == 0 and row.pet_id is not None:
                    pid_out = int(row.pet_id)
                if not tz_out:
                    tz_out = row.lp_tz or row.u_tz
        except Exception:
            await db.rollback()

    return canonical_tz(tz_out, default="UTC"), bid_out, pid_out


_ASSESS_C_COLS = [
    ("c_level", "VARCHAR(4) DEFAULT 'C0'"),
    ("c_value", "DECIMAL(8,2) DEFAULT 0.00"),
    ("is_red_flag", "TINYINT(1) DEFAULT 0"),
    ("p_c0", "DECIMAL(6,4) DEFAULT 1.0000"),
    ("p_c1", "DECIMAL(6,4) DEFAULT 0.0000"),
    ("p_c2", "DECIMAL(6,4) DEFAULT 0.0000"),
    ("reason_brief", "VARCHAR(512) DEFAULT ''"),
    ("reason_detail", "TEXT DEFAULT NULL"),
    ("quality_tier", "VARCHAR(12) DEFAULT 'green'"),
    ("scratch_per_h", "DECIMAL(10,4) DEFAULT 0.0000"),
    ("baseline_rate_per_h", "DECIMAL(10,4) DEFAULT 0.6500"),
    ("model_version", "VARCHAR(64) DEFAULT ''"),
]


async def _ensure_assessment_table(db: AsyncSession, device_id: int) -> str:
    tname = f"d_{device_id}"
    a_tbl = f"`{settings.pg_schema_assessment}`.`{tname}`"
    await db.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {a_tbl} (
            stat_date_ts        BIGINT        PRIMARY KEY,
            local_date          VARCHAR(12),
            user_timezone       VARCHAR(64),
            scratch_count       INT           NOT NULL DEFAULT 0,
            scratch_duration    BIGINT        NOT NULL DEFAULT 0,
            scratch_avg_dur     INT           NOT NULL DEFAULT 0,
            scratch_max_dur     INT           NOT NULL DEFAULT 0,
            night_scratch_count INT           NOT NULL DEFAULT 0,
            wpeb_score          DECIMAL(10,4) NOT NULL DEFAULT 0,
            avg_humidity        DECIMAL(5,1),
            baseline_mean       DECIMAL(6,2),
            baseline_std        DECIMAL(6,2),
            temp_coef           DECIMAL(5,3),
            temp_effect         DECIMAL(6,2),
            zscore              DECIMAL(6,2),
            avg_zscore          DECIMAL(6,2),
            consec_abnormal     INT           NOT NULL DEFAULT 0,
            eval_phase          SMALLINT      NOT NULL DEFAULT 0,
            threshold_z         DECIMAL(4,2),
            threshold_consec    SMALLINT,
            threshold_avgz      DECIMAL(4,2),
            valid_days          INT           NOT NULL DEFAULT 0,
            is_abnormal         SMALLINT      NOT NULL DEFAULT 0,
            alert_level         SMALLINT      NOT NULL DEFAULT 0,
            alert_reason        VARCHAR(512),
            s1_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            s2_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            s3_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            s4_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            s5_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            s6_score            DECIMAL(5,1)  NOT NULL DEFAULT 0,
            total_score         DECIMAL(6,1)  NOT NULL DEFAULT 0,
            health_level        SMALLINT      NOT NULL DEFAULT 0,
            data_quality        SMALLINT      NOT NULL DEFAULT 0,
            wear_minutes        INT           NOT NULL DEFAULT 0,
            worn_loose_minutes  DECIMAL(8,1)  NOT NULL DEFAULT 0,
            c_level             VARCHAR(4)    DEFAULT 'C0',
            c_value             DECIMAL(8,2)  DEFAULT 0.00,
            is_red_flag         TINYINT(1)    DEFAULT 0,
            p_c0                DECIMAL(6,4)  DEFAULT 1.0000,
            p_c1                DECIMAL(6,4)  DEFAULT 0.0000,
            p_c2                DECIMAL(6,4)  DEFAULT 0.0000,
            reason_brief        VARCHAR(512)  DEFAULT '',
            reason_detail       TEXT          DEFAULT NULL,
            quality_tier        VARCHAR(12)   DEFAULT 'green',
            scratch_per_h       DECIMAL(10,4) DEFAULT 0.0000,
            baseline_rate_per_h DECIMAL(10,4) DEFAULT 0.6500,
            model_version       VARCHAR(64)   DEFAULT '',
            created_at          BIGINT        NOT NULL,
            updated_at          BIGINT        NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """))
    await db.commit()

    existing_cols_rows = (await db.execute(text("""
        SELECT COLUMN_NAME, CHARACTER_MAXIMUM_LENGTH
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :tbl
    """), {"schema": settings.pg_schema_assessment, "tbl": tname})).fetchall()
    existing_cols = {r.COLUMN_NAME: r.CHARACTER_MAXIMUM_LENGTH for r in existing_cols_rows}

    altered = False
    # 清理早期测试产生的 S 命名列
    for old_s_col in ("skin_tier", "p_s0", "p_s1", "p_s2"):
        if old_s_col in existing_cols:
            await db.execute(text(f"ALTER TABLE {a_tbl} DROP COLUMN `{old_s_col}`"))
            altered = True

    for col_name, col_ddl in _ASSESS_C_COLS:
        if col_name not in existing_cols:
            await db.execute(text(f"ALTER TABLE {a_tbl} ADD COLUMN `{col_name}` {col_ddl}"))
            altered = True
    if (existing_cols.get("alert_reason") or 0) < 512:
        await db.execute(text(f"ALTER TABLE {a_tbl} MODIFY COLUMN `alert_reason` VARCHAR(512) DEFAULT NULL"))
        altered = True
    if (existing_cols.get("user_timezone") or 0) < 64:
        await db.execute(text(f"ALTER TABLE {a_tbl} MODIFY COLUMN `user_timezone` VARCHAR(64) DEFAULT NULL"))
        altered = True
    if altered:
        await db.commit()
    return a_tbl


async def _fetch_behavior_window(
    db: AsyncSession,
    device_id: int,
    start_ms: int,
    end_ms: int,
) -> tuple[list[tuple[int, int, int, float]], str | None]:
    tname = f"d_{device_id}"
    exists = (await db.execute(text("""
        SELECT COUNT(*) FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :tbl
    """), {"schema": settings.pg_schema_behavior, "tbl": tname})).scalar()
    if not exists:
        return [], None

    b_tbl = f"`{settings.pg_schema_behavior}`.`{tname}`"
    rows = (await db.execute(text(f"""
        SELECT ts_start, ts_end, behavior, confidence, user_timezone
        FROM {b_tbl}
        WHERE ts_end > :start_ms AND ts_start < :end_ms
        ORDER BY ts_start
    """), {"start_ms": start_ms, "end_ms": end_ms})).fetchall()

    evs: list[tuple[int, int, int, float]] = []
    row_tz: str | None = None
    for r in rows:
        evs.append((
            int(r.ts_start),
            int(r.ts_end),
            int(r.behavior),
            float(r.confidence) if r.confidence is not None else 0.8,
        ))
        if not row_tz and getattr(r, "user_timezone", None):
            row_tz = str(r.user_timezone)
    return evs, row_tz


# ---------------------------------------------------------------------------
# 单设备日度硬件行为 C 评分评估主流程
# ---------------------------------------------------------------------------

async def assess_device(
    db: AsyncSession,
    device_id: int,
    stat_date_ts: int,
    user_timezone: str | None = None,
    bind_id: int | None = None,
    pet_id: int | None = None,
) -> BehaviorCEvalResult:
    """读取端侧行为事件，执行最新 16/19 维融合 C 评分评估（C0/C1/C2）并写入业务库与评估分库。"""
    tz_resolved, bind_resolved, pet_resolved = await _resolve_device_context(
        db, device_id, user_timezone=user_timezone, bind_id=bind_id, pet_id=pet_id
    )

    a_tbl = await _ensure_assessment_table(db, device_id)
    day_end_ts = stat_date_ts + 86_400_000
    hist_start_ts = stat_date_ts - 35 * 86_400_000

    all_events, ev_tz = await _fetch_behavior_window(db, device_id, hist_start_ts, day_end_ts)
    if not user_timezone and ev_tz:
        tz_resolved = canonical_tz(ev_tz, default=tz_resolved)

    hist_map: dict[int, HistoricalDayPoint] = {}
    prev_rows = (await db.execute(text(f"""
        SELECT stat_date_ts, wear_minutes, scratch_count, consec_abnormal, data_quality
        FROM {a_tbl}
        WHERE stat_date_ts >= :h_start AND stat_date_ts < :day_start
        ORDER BY stat_date_ts ASC
    """), {"h_start": hist_start_ts, "day_start": stat_date_ts})).fetchall()
    for r in prev_rows:
        hist_map[int(r.stat_date_ts)] = HistoricalDayPoint(
            stat_date_ts=int(r.stat_date_ts),
            wear_minutes=int(r.wear_minutes or 0),
            scratch_count=int(r.scratch_count or 0),
            consec_abnormal=int(r.consec_abnormal or 0),
            data_quality=int(r.data_quality if r.data_quality is not None else 0),
        )

    if all_events:
        bridge_ms = int(settings.skin_wear_bridge_gap_minutes * 60_000)
        day_buckets: dict[int, list[tuple[int, int, int, float]]] = {}
        for ev in all_events:
            if ev[0] >= stat_date_ts:
                continue
            d_ts = _day_start_utc_ms(ev[0], tz_resolved)
            if hist_start_ts <= d_ts < stat_date_ts and d_ts not in hist_map:
                day_buckets.setdefault(d_ts, []).append(ev)
        for d_ts, d_evs in sorted(day_buckets.items()):
            st = summarize_day_behavior_intervals(d_evs, d_ts, d_ts + 86_400_000, max_bridge_gap_ms=bridge_ms)
            w_min = int(round(st.wear_ms / 60_000.0))
            dq = 0 if w_min >= settings.skin_green_wear_minutes else (2 if w_min >= settings.skin_yellow_wear_minutes else 1)
            hist_map[d_ts] = HistoricalDayPoint(
                stat_date_ts=d_ts,
                wear_minutes=w_min,
                scratch_count=st.scratch_count,
                consec_abnormal=0,
                data_quality=dq,
            )

    history_points = sorted(hist_map.values(), key=lambda x: x.stat_date_ts)

    today_events = [
        ev for ev in all_events
        if ev[1] > (stat_date_ts - 6 * 3_600_000) and ev[0] < day_end_ts
    ]

    res = evaluate_daily_c_score(
        behavior_events=today_events,
        stat_date_ts=stat_date_ts,
        user_timezone=tz_resolved,
        history=history_points,
    )

    day_stats = summarize_day_behavior_intervals(
        today_events,
        day_start_ms=stat_date_ts,
        day_end_ms=day_end_ts,
        max_bridge_gap_ms=int(settings.skin_wear_bridge_gap_minutes * 60_000),
    )

    local_date_str = _ts_to_local_date(stat_date_ts, tz_resolved)
    now_ms = int(time.time() * 1000)

    wear_h_eff = max(res.wear_minutes / 60.0, 16.0)
    bl_count_equiv = round(res.baseline_rate_per_h * wear_h_eff, 2)
    z_equiv = round(float(res.features.get("zn_rate", 0.0)), 2) if res.data_quality != 1 else None
    dim1_score = round(min(25.0, max(0.0, float(res.features.get("zn_rate", 0.0)) * 6.0)), 1)
    dim2_score = round(min(25.0, res.probabilities[1] * 12.0 + res.probabilities[2] * 25.0), 1)
    dim3_score = round(min(20.0, res.night_scratch_count * 3.0 + res.rest_interrupt_count * 4.0), 1)
    total_score = round(res.c_value, 1)
    health_level = _score_to_level(total_score)
    loose_minutes = round(day_stats.loose_ms / 60_000.0, 1)

    # 1) 写入 pet_dog_skin_assessment.d_{device_id}
    await db.execute(text(f"""
        INSERT INTO {a_tbl} (
            stat_date_ts, local_date, user_timezone,
            scratch_count, scratch_duration, scratch_avg_dur, scratch_max_dur,
            night_scratch_count,
            baseline_mean, baseline_std, temp_coef,
            temp_effect, zscore, avg_zscore,
            consec_abnormal,
            eval_phase, threshold_z, threshold_consec, threshold_avgz,
            valid_days,
            is_abnormal, alert_level, alert_reason,
            data_quality, wear_minutes, worn_loose_minutes,
            wpeb_score,
            s1_score, s2_score, s3_score, s4_score, s5_score, s6_score,
            total_score, health_level,
            c_level, c_value, is_red_flag, p_c0, p_c1, p_c2,
            reason_brief, reason_detail, quality_tier,
            scratch_per_h, baseline_rate_per_h, model_version,
            created_at, updated_at
        ) VALUES (
            :stat_date_ts, :local_date, :user_timezone,
            :scratch_count, :scratch_dur, :scratch_avg_dur, :scratch_max_dur,
            :night_count,
            :bl_mean, :bl_std, 0.0,
            0.0, :zscore, :avg_zscore,
            :consec_abnormal,
            :phase, NULL, NULL, NULL,
            :valid_days,
            :is_abnormal, :alert_level, :alert_reason,
            :data_quality, :wear_minutes, :worn_loose_minutes,
            :wpeb_score,
            :dim1_score, :dim2_score, :dim3_score, 0.0, 0.0, 0.0,
            :total_score, :health_level,
            :c_level, :c_value, :is_red_flag, :p_c0, :p_c1, :p_c2,
            :reason_brief, :reason_detail, :quality_tier,
            :scratch_per_h, :baseline_rate_per_h, :model_version,
            :now_ms, :now_ms
        )
        ON DUPLICATE KEY UPDATE
            local_date          = VALUES(local_date),
            user_timezone       = VALUES(user_timezone),
            scratch_count       = VALUES(scratch_count),
            scratch_duration    = VALUES(scratch_duration),
            scratch_avg_dur     = VALUES(scratch_avg_dur),
            scratch_max_dur     = VALUES(scratch_max_dur),
            night_scratch_count = VALUES(night_scratch_count),
            baseline_mean       = VALUES(baseline_mean),
            zscore              = VALUES(zscore),
            avg_zscore          = VALUES(avg_zscore),
            consec_abnormal     = VALUES(consec_abnormal),
            eval_phase          = VALUES(eval_phase),
            valid_days          = VALUES(valid_days),
            is_abnormal         = VALUES(is_abnormal),
            alert_level         = VALUES(alert_level),
            alert_reason        = VALUES(alert_reason),
            data_quality        = VALUES(data_quality),
            wear_minutes        = VALUES(wear_minutes),
            worn_loose_minutes  = VALUES(worn_loose_minutes),
            wpeb_score          = VALUES(wpeb_score),
            s1_score            = VALUES(s1_score),
            s2_score            = VALUES(s2_score),
            s3_score            = VALUES(s3_score),
            total_score         = VALUES(total_score),
            health_level        = VALUES(health_level),
            c_level             = VALUES(c_level),
            c_value             = VALUES(c_value),
            is_red_flag         = VALUES(is_red_flag),
            p_c0                = VALUES(p_c0),
            p_c1                = VALUES(p_c1),
            p_c2                = VALUES(p_c2),
            reason_brief        = VALUES(reason_brief),
            reason_detail       = VALUES(reason_detail),
            quality_tier        = VALUES(quality_tier),
            scratch_per_h       = VALUES(scratch_per_h),
            baseline_rate_per_h = VALUES(baseline_rate_per_h),
            model_version       = VALUES(model_version),
            updated_at          = VALUES(updated_at)
    """), {
        "stat_date_ts":        stat_date_ts,
        "local_date":          local_date_str,
        "user_timezone":       tz_resolved,
        "scratch_count":       res.scratch_count,
        "scratch_dur":         int(round(res.scratch_duration_sec * 1000)),
        "scratch_avg_dur":     day_stats.scratch_avg_ms,
        "scratch_max_dur":     day_stats.scratch_max_ms,
        "night_count":         res.night_scratch_count,
        "bl_mean":             bl_count_equiv,
        "bl_std":              settings.baseline_std_floor,
        "zscore":              z_equiv,
        "avg_zscore":          round(res.ema3_rate_per_h, 2) if res.data_quality != 1 else None,
        "consec_abnormal":     res.consec_abnormal,
        "phase":               res.eval_phase,
        "valid_days":          res.valid_days_30d,
        "is_abnormal":         int(res.is_abnormal),
        "alert_level":         res.alert_level,
        "alert_reason":        res.alert_reason,
        "data_quality":        res.data_quality,
        "wear_minutes":        res.wear_minutes,
        "worn_loose_minutes":  loose_minutes,
        "wpeb_score":          round(res.scratch_per_h, 4),
        "dim1_score":          dim1_score,
        "dim2_score":          dim2_score,
        "dim3_score":          dim3_score,
        "total_score":         total_score,
        "health_level":        health_level,
        "c_level":             res.c_level,
        "c_value":             res.c_value,
        "is_red_flag":         int(res.is_red_flag),
        "p_c0":                res.probabilities[0],
        "p_c1":                res.probabilities[1],
        "p_c2":                res.probabilities[2],
        "reason_brief":        res.reason_brief,
        "reason_detail":       res.reason_detail,
        "quality_tier":        res.quality_tier,
        "scratch_per_h":       res.scratch_per_h,
        "baseline_rate_per_h": res.baseline_rate_per_h,
        "model_version":       res.model_version,
        "now_ms":              now_ms,
    })

    # 2) 同步更新个体基线表 pet_dog_scratch_baseline.pet_skin_baseline
    bl_conf = round(min(res.total_green_days / 7.0, 1.0), 2)
    await db.execute(text(f"""
        INSERT INTO `{settings.pg_schema_baseline}`.pet_skin_baseline
            (device_id, baseline_mean, baseline_std, temp_coef,
             valid_days, eval_phase, confidence,
             wpeb_mean, wpeb_std, last_updated_ts, created_at)
        VALUES
            (:did, :b_mean, :b_std, 0.0,
             :v_days, :phase, :conf,
             :rate_h, 0.25, :now_ms, :now_ms)
        ON DUPLICATE KEY UPDATE
            baseline_mean   = VALUES(baseline_mean),
            valid_days      = VALUES(valid_days),
            eval_phase      = VALUES(eval_phase),
            confidence      = VALUES(confidence),
            wpeb_mean       = VALUES(wpeb_mean),
            last_updated_ts = VALUES(last_updated_ts)
    """), {
        "did":    device_id,
        "b_mean": bl_count_equiv,
        "b_std":  settings.baseline_std_floor,
        "v_days": min(res.valid_days_30d, 30),
        "phase":  res.eval_phase,
        "conf":   bl_conf,
        "rate_h": res.baseline_rate_per_h,
        "now_ms": now_ms,
    })
    await db.commit()

    # 3) 写入业务库统一 C 评分表 hiccpet_petos.algo_skin_assessment
    if settings.enable_petos_skin_table_write:
        await _write_petos_c_assessment(
            db=db,
            device_id=device_id,
            pet_id=pet_resolved,
            bind_id=bind_resolved,
            local_date=local_date_str,
            stat_date_ts=stat_date_ts,
            user_timezone=tz_resolved,
            res=res,
        )

    # 4) 可选：直接写入 hiccpet_petos.protocol_c_score_record（供后端 protocol-ctos 状态机消费）
    if settings.enable_petos_c_score_write and pet_resolved > 0 and res.data_quality != 1:
        await _write_petos_c_score(
            db=db,
            device_id=device_id,
            pet_id=pet_resolved,
            local_date=local_date_str,
            res=res,
        )

    # 5) 写入每日行为汇总 pet_dog_daily_summary.d_{device_id}
    await _write_daily_summary(
        db=db,
        device_id=device_id,
        stat_date_ts=stat_date_ts,
        day_stats=day_stats,
        night_scratch_count=res.night_scratch_count,
        wear_minutes=res.wear_minutes,
        worn_loose_minutes=loose_minutes,
        alert_level=res.alert_level,
        local_date=local_date_str,
        user_timezone=tz_resolved,
        now_ms=now_ms,
        bind_id=bind_resolved,
    )

    logger.info(
        "C评分评估完成 device={} pet={} date={} c_level={} c_value={:.1f} red_flag={} probs={} "
        "quality={}({}m) scratch={}({:.2f}/h vs base {:.2f}/h)",
        device_id, pet_resolved, local_date_str, res.c_level, res.c_value, res.is_red_flag,
        res.probabilities, res.quality_tier, res.wear_minutes, res.scratch_count,
        res.scratch_per_h, res.baseline_rate_per_h,
    )
    return res


async def _write_petos_c_assessment(
    db: AsyncSession,
    device_id: int,
    pet_id: int,
    bind_id: int | None,
    local_date: str,
    stat_date_ts: int,
    user_timezone: str,
    res: BehaviorCEvalResult,
) -> None:
    """将每日硬件行为 C 评分结果（C0/C1/C2）幂等写入业务库 hiccpet_petos.algo_skin_assessment。"""
    try:
        await ensure_petos_cscore_table(db)
        feat_json = json.dumps(
            {k: round(float(v), 5) for k, v in res.features.items()},
            ensure_ascii=False,
        )
        await db.execute(text(f"""
            INSERT INTO `{settings.biz_schema}`.`algo_skin_assessment` (
                device_id, pet_id, bind_id, stat_date, stat_date_ts, user_timezone,
                c_level, c_idx, c_value, is_red_flag, p_c0, p_c1, p_c2,
                reason_brief, reason_detail,
                alert_level, is_abnormal, alert_reason,
                quality_tier, data_quality, wear_minutes,
                scratch_count, scratch_duration_sec, scratch_max_dur_sec,
                scratch_per_h, ema3_rate_per_h, baseline_rate_per_h,
                cluster_count, night_scratch_count, deep_night_count, rest_interrupt_count,
                consec_abnormal, eval_phase, valid_days_30d, total_green_days,
                features_json, model_version
            ) VALUES (
                :device_id, :pet_id, :bind_id, :stat_date, :stat_date_ts, :user_timezone,
                :c_level, :c_idx, :c_value, :is_red_flag, :p_c0, :p_c1, :p_c2,
                :reason_brief, :reason_detail,
                :alert_level, :is_abnormal, :alert_reason,
                :quality_tier, :data_quality, :wear_minutes,
                :scratch_count, :scratch_duration_sec, :scratch_max_dur_sec,
                :scratch_per_h, :ema3_rate_per_h, :baseline_rate_per_h,
                :cluster_count, :night_scratch_count, :deep_night_count, :rest_interrupt_count,
                :consec_abnormal, :eval_phase, :valid_days_30d, :total_green_days,
                :features_json, :model_version
            )
            ON DUPLICATE KEY UPDATE
                pet_id               = VALUES(pet_id),
                bind_id              = COALESCE(VALUES(bind_id), bind_id),
                stat_date_ts         = VALUES(stat_date_ts),
                user_timezone        = VALUES(user_timezone),
                c_level              = VALUES(c_level),
                c_idx                = VALUES(c_idx),
                c_value              = VALUES(c_value),
                is_red_flag          = VALUES(is_red_flag),
                p_c0                 = VALUES(p_c0),
                p_c1                 = VALUES(p_c1),
                p_c2                 = VALUES(p_c2),
                reason_brief         = VALUES(reason_brief),
                reason_detail        = VALUES(reason_detail),
                alert_level          = VALUES(alert_level),
                is_abnormal          = VALUES(is_abnormal),
                alert_reason         = VALUES(alert_reason),
                quality_tier         = VALUES(quality_tier),
                data_quality         = VALUES(data_quality),
                wear_minutes         = VALUES(wear_minutes),
                scratch_count        = VALUES(scratch_count),
                scratch_duration_sec = VALUES(scratch_duration_sec),
                scratch_max_dur_sec  = VALUES(scratch_max_dur_sec),
                scratch_per_h        = VALUES(scratch_per_h),
                ema3_rate_per_h      = VALUES(ema3_rate_per_h),
                baseline_rate_per_h  = VALUES(baseline_rate_per_h),
                cluster_count        = VALUES(cluster_count),
                night_scratch_count  = VALUES(night_scratch_count),
                deep_night_count     = VALUES(deep_night_count),
                rest_interrupt_count = VALUES(rest_interrupt_count),
                consec_abnormal      = VALUES(consec_abnormal),
                eval_phase           = VALUES(eval_phase),
                valid_days_30d       = VALUES(valid_days_30d),
                total_green_days     = VALUES(total_green_days),
                features_json        = VALUES(features_json),
                model_version        = VALUES(model_version)
        """), {
            "device_id":            device_id,
            "pet_id":               pet_id,
            "bind_id":              bind_id,
            "stat_date":            local_date,
            "stat_date_ts":         stat_date_ts,
            "user_timezone":        user_timezone,
            "c_level":              res.c_level,
            "c_idx":                res.c_idx,
            "c_value":              res.c_value,
            "is_red_flag":          int(res.is_red_flag),
            "p_c0":                 res.probabilities[0],
            "p_c1":                 res.probabilities[1],
            "p_c2":                 res.probabilities[2],
            "reason_brief":         res.reason_brief,
            "reason_detail":        res.reason_detail,
            "alert_level":          res.alert_level,
            "is_abnormal":          int(res.is_abnormal),
            "alert_reason":         res.alert_reason,
            "quality_tier":         res.quality_tier,
            "data_quality":         res.data_quality,
            "wear_minutes":         res.wear_minutes,
            "scratch_count":        res.scratch_count,
            "scratch_duration_sec": res.scratch_duration_sec,
            "scratch_max_dur_sec":  res.scratch_max_dur_sec,
            "scratch_per_h":        res.scratch_per_h,
            "ema3_rate_per_h":      res.ema3_rate_per_h,
            "baseline_rate_per_h":  res.baseline_rate_per_h,
            "cluster_count":        res.cluster_count,
            "night_scratch_count":  res.night_scratch_count,
            "deep_night_count":     res.deep_night_count,
            "rest_interrupt_count": res.rest_interrupt_count,
            "consec_abnormal":      res.consec_abnormal,
            "eval_phase":           res.eval_phase,
            "valid_days_30d":       res.valid_days_30d,
            "total_green_days":     res.total_green_days,
            "features_json":        feat_json,
            "model_version":        res.model_version,
        })
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("写入 {}.algo_skin_assessment 失败 device={} date={}",
                         settings.biz_schema, device_id, local_date)


async def _write_petos_c_score(
    db: AsyncSession,
    device_id: int,
    pet_id: int,
    local_date: str,
    res: BehaviorCEvalResult,
) -> None:
    """可选：将模型评估 C0/C1/C2 直接写入 hiccpet_petos.protocol_c_score_record。"""
    try:
        detail = json.dumps({
            "source": "algo_service_c_ml",
            "model_version": res.model_version,
            "c_level": res.c_level,
            "c_value": res.c_value,
            "probabilities": res.probabilities,
            "quality_tier": res.quality_tier,
            "scratch_per_h": res.scratch_per_h,
            "baseline_rate_per_h": res.baseline_rate_per_h,
            "reason_brief": res.reason_brief,
            "reason_detail": res.reason_detail,
            "alert_reason": res.alert_reason,
        }, ensure_ascii=False)
        await db.execute(text(f"""
            UPDATE `{settings.biz_schema}`.`protocol_c_score_record`
            SET deleted_at = NOW(3), updated_at = NOW(3)
            WHERE device_id = :did AND stat_date = :sdate AND deleted_at IS NULL
        """), {"did": device_id, "sdate": local_date})
        await db.execute(text(f"""
            INSERT INTO `{settings.biz_schema}`.`protocol_c_score_record`
                (pet_id, device_id, scratch_data_id, stat_date, c_value, c_level, is_red_flag, sub_scores_detail)
            VALUES
                (:pid, :did, NULL, :sdate, :c_val, :c_lvl, :red_flag, :detail)
        """), {
            "pid":      pet_id,
            "did":      device_id,
            "sdate":    local_date,
            "c_val":    res.c_value,
            "c_lvl":    res.c_level,
            "red_flag": int(res.is_red_flag),
            "detail":   detail,
        })
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("写入 protocol_c_score_record 失败 device={} date={}", device_id, local_date)


async def _write_daily_summary(
    db: AsyncSession,
    device_id: int,
    stat_date_ts: int,
    day_stats,
    night_scratch_count: int,
    wear_minutes: int,
    worn_loose_minutes: float,
    alert_level: int,
    local_date: str,
    user_timezone: str | None,
    now_ms: int,
    bind_id: int | None = None,
) -> None:
    s_tbl = f"`{settings.pg_schema_daily_summary}`.`d_{device_id}`"
    await db.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {s_tbl} (
            stat_date_ts        BIGINT        NOT NULL COMMENT '当天当地零点 UTC ms',
            local_date          VARCHAR(12)   DEFAULT NULL,
            user_timezone       VARCHAR(64)   DEFAULT NULL,
            sleep_min           INT           NOT NULL DEFAULT 0 COMMENT '睡眠分钟',
            move_min            INT           NOT NULL DEFAULT 0 COMMENT '运动分钟',
            scratch_min         INT           NOT NULL DEFAULT 0 COMMENT '抓挠分钟',
            scratch_count       INT           NOT NULL DEFAULT 0 COMMENT '抓挠次数',
            scratch_avg_sec     INT           NOT NULL DEFAULT 0 COMMENT '平均每次秒',
            scratch_max_sec     INT           NOT NULL DEFAULT 0 COMMENT '最长一次秒',
            night_scratch_count INT           NOT NULL DEFAULT 0 COMMENT '夜间(22~06)抓挠次数',
            wear_min            INT           NOT NULL DEFAULT 0 COMMENT '有效佩戴分钟',
            loose_min           DECIMAL(8,1)  NOT NULL DEFAULT 0.0 COMMENT '松动分钟',
            off_min             INT           NOT NULL DEFAULT 0 COMMENT '脱落/未佩戴分钟',
            sleep_ratio         DECIMAL(4,3)  DEFAULT NULL COMMENT '睡眠/佩戴',
            active_ratio        DECIMAL(4,3)  DEFAULT NULL COMMENT '运动/佩戴',
            sleep_status        TINYINT       NOT NULL DEFAULT 0 COMMENT '0=绿 1=黄 2=红',
            move_status         TINYINT       NOT NULL DEFAULT 0 COMMENT '0=绿 1=黄 2=红',
            scratch_status      TINYINT       NOT NULL DEFAULT 0 COMMENT '0=绿 1=黄 2=红',
            bind_id             BIGINT        DEFAULT NULL,
            created_at          BIGINT        NOT NULL,
            updated_at          BIGINT        NOT NULL,
            PRIMARY KEY (stat_date_ts)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='每日行为汇总'
    """))

    sleep_min = int(round(day_stats.sleep_ms / 60_000.0))
    move_min = int(round(day_stats.move_ms / 60_000.0))
    scratch_min = int(round(day_stats.scratch_ms / 60_000.0))
    loose_min = float(worn_loose_minutes)
    explicit_off_min = int(round(day_stats.off_ms / 60_000.0))
    off_min = max(explicit_off_min, max(0, 1440 - wear_minutes - int(loose_min)))

    sleep_ratio = round(min(1.0, sleep_min / wear_minutes), 3) if wear_minutes > 0 else None
    active_ratio = round(min(1.0, move_min / wear_minutes), 3) if wear_minutes > 0 else None

    s_status = _sleep_status(sleep_ratio or 0.0, wear_minutes)
    m_status = _move_status(active_ratio or 0.0, wear_minutes)
    k_status = _scratch_status(alert_level)

    await db.execute(text(f"""
        INSERT INTO {s_tbl} (
            stat_date_ts, local_date, user_timezone,
            sleep_min, move_min, scratch_min,
            scratch_count, scratch_avg_sec, scratch_max_sec, night_scratch_count,
            wear_min, loose_min, off_min,
            sleep_ratio, active_ratio,
            sleep_status, move_status, scratch_status,
            bind_id, created_at, updated_at
        ) VALUES (
            :stat_date_ts, :local_date, :user_timezone,
            :sleep_min, :move_min, :scratch_min,
            :scratch_count, :scratch_avg_sec, :scratch_max_sec, :night_scratch_count,
            :wear_min, :loose_min, :off_min,
            :sleep_ratio, :active_ratio,
            :sleep_status, :move_status, :scratch_status,
            :bind_id, :now_ms, :now_ms
        )
        ON DUPLICATE KEY UPDATE
            local_date          = VALUES(local_date),
            user_timezone       = VALUES(user_timezone),
            sleep_min           = VALUES(sleep_min),
            move_min            = VALUES(move_min),
            scratch_min         = VALUES(scratch_min),
            scratch_count       = VALUES(scratch_count),
            scratch_avg_sec     = VALUES(scratch_avg_sec),
            scratch_max_sec     = VALUES(scratch_max_sec),
            night_scratch_count = VALUES(night_scratch_count),
            wear_min            = VALUES(wear_min),
            loose_min           = VALUES(loose_min),
            off_min             = VALUES(off_min),
            sleep_ratio         = VALUES(sleep_ratio),
            active_ratio        = VALUES(active_ratio),
            sleep_status        = VALUES(sleep_status),
            move_status         = VALUES(move_status),
            scratch_status      = VALUES(scratch_status),
            bind_id             = COALESCE(VALUES(bind_id), bind_id),
            updated_at          = VALUES(updated_at)
    """), {
        "stat_date_ts":        stat_date_ts,
        "local_date":          local_date,
        "user_timezone":       user_timezone or "UTC",
        "sleep_min":           sleep_min,
        "move_min":            move_min,
        "scratch_min":         scratch_min,
        "scratch_count":       day_stats.scratch_count,
        "scratch_avg_sec":     day_stats.scratch_avg_ms // 1000,
        "scratch_max_sec":     day_stats.scratch_max_ms // 1000,
        "night_scratch_count": night_scratch_count,
        "wear_min":            wear_minutes,
        "loose_min":           loose_min,
        "off_min":             off_min,
        "sleep_ratio":         sleep_ratio,
        "active_ratio":        active_ratio,
        "sleep_status":        s_status,
        "move_status":         m_status,
        "scratch_status":      k_status,
        "bind_id":             bind_id,
        "now_ms":              now_ms,
    })
    await db.commit()


async def run_batch_assessment(stat_date_ts: int | None = None) -> None:
    """对所有活跃绑定设备执行每日硬件行为 C 评分评估。"""
    now_ms = int(time.time() * 1000)

    async with AsyncSessionLocal() as db:
        devices = (await db.execute(text(
            "SELECT device_id, pet_id, bind_id, user_timezone FROM device_sync_state"
        ))).fetchall()

    for row in devices:
        did = int(row.device_id)
        tz = row.user_timezone or "UTC"
        pid = int(row.pet_id) if getattr(row, "pet_id", None) else None
        bid = int(row.bind_id) if getattr(row, "bind_id", None) else None

        if stat_date_ts is not None:
            target_days = [stat_date_ts]
        else:
            today_ts = _day_start_utc_ms(now_ms, tz)
            target_days = [today_ts - 86_400_000, today_ts]

        for d_ts in target_days:
            async with AsyncSessionLocal() as db:
                try:
                    await assess_device(db, did, d_ts, tz, bind_id=bid, pet_id=pid)
                except Exception:
                    logger.exception("C评分评估失败 device={} day_ts={}", did, d_ts)


# ---------------------------------------------------------------------------
# REST 接口：查询 C 评分报告 / 按需触发评估 / 无状态事件直接评估
# ---------------------------------------------------------------------------

class AssessmentReport(BaseModel):
    device_id: int
    stat_date_ts: int
    local_date: str | None = None
    c_level: str = "C0"           # 核心输出：C0 / C1 / C2
    c_idx: int = 0                # 0=C0, 1=C1, 2=C2
    c_value: float = 0.0          # 核心输出：0~100 硬件行为C评分
    is_red_flag: bool = False     # 核心输出：红旗标记
    probabilities: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])  # [p_c0, p_c1, p_c2]
    reason_brief: str = ""        # 核心输出1：简单说明为什么判定为当前C结果
    reason_detail: str = ""       # 核心输出2：更加详细的分维度解释说明
    quality_tier: str = "green"
    data_quality: int = 0
    wear_minutes: int = 0
    scratch_count: int = 0
    scratch_per_h: float = 0.0
    baseline_rate_per_h: float = 0.65
    zscore: float | None = None
    is_abnormal: bool = False
    alert_level: int = 0
    alert_reason: str | None = None
    eval_phase: int = 0
    valid_days: int = 0
    confidence: float = 0.0
    total_score: float = 0.0
    health_level: int = 0
    model_version: str = ""


class TriggerAssessmentRequest(BaseModel):
    stat_date: str | None = Field(default=None, description="本地日期 YYYY-MM-DD（为空则取该设备最新行为日期或今日）")
    stat_date_ts: int | None = Field(default=None, description="当地零点 UTC 毫秒时间戳（优先于 stat_date）")
    user_timezone: str | None = None


class BehaviorEventInput(BaseModel):
    ts_start: int
    ts_end: int
    behavior: int
    confidence: float = 0.85


class HistoricalDayInput(BaseModel):
    stat_date_ts: int
    wear_minutes: int
    scratch_count: int
    consec_abnormal: int = 0
    data_quality: int = 0


class StatelessEvalRequest(BaseModel):
    stat_date_ts: int
    user_timezone: str = "UTC"
    events: list[BehaviorEventInput]
    history: list[HistoricalDayInput] = Field(default_factory=list)
    mxacc: dict[str, float] | None = None


@router.get("/report/{device_id}", response_model=AssessmentReport)
async def get_report(
    device_id: int,
    stat_date: str | None = None,
    db: AsyncSession = Depends(get_session),
):
    """返回指定设备最新一天（或指定 local_date）的硬件行为 C 评分评估报告（仅输出 C0/C1/C2）。"""
    tname = f"d_{device_id}"
    exists = (await db.execute(text("""
        SELECT COUNT(*) FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :tbl
    """), {"schema": settings.pg_schema_assessment, "tbl": tname})).scalar()
    if not exists:
        raise HTTPException(status_code=404, detail="暂无评估数据")

    await _ensure_assessment_table(db, device_id)
    a_tbl = f"`{settings.pg_schema_assessment}`.`{tname}`"
    where_clause = "WHERE d.local_date = :sdate" if stat_date else ""
    sql = text(f"""
        SELECT {int(device_id)} AS device_id,
               d.stat_date_ts, d.local_date,
               d.scratch_count, d.zscore,
               d.is_abnormal, d.alert_level, d.alert_reason,
               d.eval_phase, d.valid_days,
               b.confidence,
               d.total_score, d.health_level,
               d.c_level, d.c_value, d.is_red_flag,
               d.p_c0, d.p_c1, d.p_c2,
               d.reason_brief, d.reason_detail,
               d.quality_tier, d.data_quality, d.wear_minutes,
               d.scratch_per_h, d.baseline_rate_per_h, d.model_version
        FROM   {a_tbl} d
        LEFT JOIN `{settings.pg_schema_baseline}`.pet_skin_baseline b ON b.device_id = :did
        {where_clause}
        ORDER BY d.stat_date_ts DESC
        LIMIT 1
    """)
    params = {"did": device_id}
    if stat_date:
        params["sdate"] = stat_date
    row = (await db.execute(sql, params)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="暂无评估数据")

    c_lvl = str(row.c_level or "C0")
    c_idx = {"C0": 0, "C1": 1, "C2": 2}.get(c_lvl, 0)
    c_val = float(row.c_value if row.c_value is not None else (row.total_score or 0.0))
    return AssessmentReport(
        device_id=int(row.device_id),
        stat_date_ts=int(row.stat_date_ts),
        local_date=row.local_date,
        c_level=c_lvl,
        c_idx=c_idx,
        c_value=c_val,
        is_red_flag=bool(row.is_red_flag),
        probabilities=[
            float(row.p_c0 if row.p_c0 is not None else 1.0),
            float(row.p_c1 if row.p_c1 is not None else 0.0),
            float(row.p_c2 if row.p_c2 is not None else 0.0),
        ],
        reason_brief=str(row.reason_brief or row.alert_reason or ""),
        reason_detail=str(row.reason_detail or row.reason_brief or row.alert_reason or ""),
        quality_tier=str(row.quality_tier or ("red" if int(row.data_quality or 0) == 1 else "green")),
        data_quality=int(row.data_quality or 0),
        wear_minutes=int(row.wear_minutes or 0),
        scratch_count=int(row.scratch_count or 0),
        scratch_per_h=float(row.scratch_per_h or 0.0),
        baseline_rate_per_h=float(row.baseline_rate_per_h or settings.skin_pop_healthy_rate),
        zscore=float(row.zscore) if row.zscore is not None else None,
        is_abnormal=bool(row.is_abnormal),
        alert_level=int(row.alert_level or 0),
        alert_reason=row.alert_reason,
        eval_phase=int(row.eval_phase or 0),
        valid_days=int(row.valid_days or 0),
        confidence=float(row.confidence or 0.0),
        total_score=float(row.total_score or c_val),
        health_level=int(row.health_level or 0),
        model_version=str(row.model_version or ""),
    )


@router.post("/trigger/{device_id}", response_model=AssessmentReport)
async def trigger_device_assessment(
    device_id: int,
    req: TriggerAssessmentRequest | None = None,
    db: AsyncSession = Depends(get_session),
):
    """按需立即对单台设备执行端侧行为读取 + 最新 C 评分评估（C0/C1/C2）并落库。"""
    tz_resolved, bind_id, pet_id = await _resolve_device_context(
        db, device_id, user_timezone=(req.user_timezone if req else None)
    )

    if req and req.stat_date_ts is not None:
        day_ts = int(req.stat_date_ts)
    elif req and req.stat_date:
        day_ts = _date_str_to_day_start_ms(req.stat_date, tz_resolved)
    else:
        tname = f"d_{device_id}"
        exists = (await db.execute(text("""
            SELECT COUNT(*) FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :tbl
        """), {"schema": settings.pg_schema_behavior, "tbl": tname})).scalar()
        latest_ts = None
        if exists:
            r = (await db.execute(text(
                f"SELECT MAX(ts_start) AS mx, MAX(user_timezone) AS tz FROM `{settings.pg_schema_behavior}`.`{tname}`"
            ))).fetchone()
            if r and r.mx:
                latest_ts = int(r.mx)
                if not (req and req.user_timezone) and r.tz:
                    tz_resolved = canonical_tz(str(r.tz), default=tz_resolved)
        day_ts = _day_start_utc_ms(latest_ts or int(time.time() * 1000), tz_resolved)

    await assess_device(db, device_id, day_ts, tz_resolved, bind_id=bind_id, pet_id=pet_id)
    return await get_report(device_id, stat_date=_ts_to_local_date(day_ts, tz_resolved), db=db)


@router.post("/evaluate-events")
async def evaluate_events_stateless(req: StatelessEvalRequest):
    """无状态即时评估接口：直接传入端侧行为片段列表与历史摘要，返回 16/19 维特征及 C0/C1/C2 评估结果。"""
    evs = [(e.ts_start, e.ts_end, e.behavior, e.confidence) for e in req.events]
    hist = [
        HistoricalDayPoint(
            stat_date_ts=h.stat_date_ts,
            wear_minutes=h.wear_minutes,
            scratch_count=h.scratch_count,
            consec_abnormal=h.consec_abnormal,
            data_quality=h.data_quality,
        )
        for h in req.history
    ]
    res = evaluate_daily_c_score(
        behavior_events=evs,
        stat_date_ts=req.stat_date_ts,
        user_timezone=req.user_timezone,
        history=hist,
        mxacc=req.mxacc,
    )
    return {
        "c_level": res.c_level,
        "c_idx": res.c_idx,
        "c_value": res.c_value,
        "is_red_flag": res.is_red_flag,
        "probabilities": list(res.probabilities),
        "p_c0": res.probabilities[0],
        "p_c1": res.probabilities[1],
        "p_c2": res.probabilities[2],
        "reason_brief": res.reason_brief,
        "reason_detail": res.reason_detail,
        "alert_level": res.alert_level,
        "is_abnormal": res.is_abnormal,
        "alert_reason": res.alert_reason,
        "quality_tier": res.quality_tier,
        "data_quality": res.data_quality,
        "wear_minutes": res.wear_minutes,
        "scratch_count": res.scratch_count,
        "scratch_duration_sec": res.scratch_duration_sec,
        "scratch_max_dur_sec": res.scratch_max_dur_sec,
        "scratch_per_h": res.scratch_per_h,
        "ema3_rate_per_h": res.ema3_rate_per_h,
        "baseline_rate_per_h": res.baseline_rate_per_h,
        "cluster_count": res.cluster_count,
        "night_scratch_count": res.night_scratch_count,
        "deep_night_count": res.deep_night_count,
        "rest_interrupt_count": res.rest_interrupt_count,
        "consec_abnormal": res.consec_abnormal,
        "eval_phase": res.eval_phase,
        "valid_days_30d": res.valid_days_30d,
        "total_green_days": res.total_green_days,
        "features": res.features,
        "model_version": res.model_version,
    }
