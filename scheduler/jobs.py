"""
调度器任务配置。

端侧行为识别模式（默认 enable_server_behavior_inference=False）：
  device_binding_sync — 定期从业务库 hiccpet_petos.device_bind_history 同步活跃设备绑定、pet_id 与时区
                        （绝不连接已弃用的 TDengine，也不加载服务端行为识别模型）
  batch_assessment    — 每日定时从端侧结果库 pet_dog_behavior 读取行为事件，执行皮肤评估并写入
                        hiccpet_petos.algo_skin_assessment 与 pet_dog_skin_assessment
  baseline_update     — 每日定时刷新 30 天绿灯个体抓挠基线
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone as dt_tz
import time

import aiomysql
import numpy as np
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import OperationalError as SAOperationalError

from config import settings
from db.client import AsyncSessionLocal
from modules.assessment.evaluator import assess_device, run_batch_assessment
from modules.baseline.updater import run_baseline_update
from modules.inference.labels import LABEL_ZH
from timezones import canonical_name as canonical_tz, resolve as resolve_tz

MAX_RETRIES = 3
_BEHAVIOR_ZH = LABEL_ZH

_scheduler = BackgroundScheduler()
_main_loop: asyncio.AbstractEventLoop | None = None


def _run(coro_fn, *args, **kwargs):
    """从同步的 APScheduler 线程中运行异步函数。"""
    def wrapper():
        if _main_loop is None:
            logger.error("主事件循环未初始化，跳过任务 {}", coro_fn.__name__)
            return
        future = asyncio.run_coroutine_threadsafe(coro_fn(*args, **kwargs), _main_loop)
        try:
            future.result()
        except Exception:
            logger.exception("调度任务 {} 抛出异常", coro_fn.__name__)
    return wrapper


def _day_start_utc_ms(ts_ms: int, tz_name: str | None) -> int:
    """返回 ts_ms 所在本地日期的零点对应 UTC 毫秒时间戳。"""
    if not tz_name or tz_name == "UTC":
        return (ts_ms // 86_400_000) * 86_400_000
    tz = resolve_tz(tz_name)
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=dt_tz.utc).astimezone(tz)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def _ts_to_local_str(ts_ms: int, tz_name: str | None, date_only: bool = False) -> str:
    """UTC 毫秒时间戳 → 用户本地时间字符串（"%Y-%m-%d %H:%M:%S" 或 "%Y-%m-%d"）。"""
    tz = resolve_tz(tz_name)
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=dt_tz.utc).astimezone(tz)
    return dt.strftime("%Y-%m-%d") if date_only else dt.strftime("%Y-%m-%d %H:%M:%S")


async def sync_active_device_bindings() -> list[tuple[int, str, str, int | None, int | None]]:
    """从业务库 hiccpet_petos 同步活跃绑定（device_id, pet_id, bind_id, timezone）至 device_sync_state。"""
    now_ms = int(time.time() * 1000)
    async with AsyncSessionLocal() as db:
        try:
            bindings = (await db.execute(text(f"""
                SELECT dbh.bind_id,
                       dbh.device_id,
                       dbh.pet_id,
                       d.device_sn,
                       dbh.user_id,
                       COALESCE(NULLIF(lp.timezone, ''), NULLIF(u.timezone, ''), 'UTC') AS timezone
                FROM {settings.biz_schema}.device_bind_history dbh
                JOIN {settings.biz_schema}.device d ON dbh.device_id = d.id
                JOIN {settings.biz_schema}.`user` u ON dbh.user_id = u.id
                LEFT JOIN {settings.biz_schema}.learning_period lp
                       ON lp.pet_id = dbh.pet_id AND lp.deleted_at IS NULL
                WHERE dbh.bind_status = 1 AND dbh.deleted_at IS NULL
            """))).fetchall()
        except (SAOperationalError, aiomysql.OperationalError) as e:
            await db.rollback()
            logger.warning("MySQL 无法连接 {}:{} — 跳过设备绑定同步 ({})",
                           settings.db_host, settings.db_port, e.__class__.__name__)
            return []
        except Exception:
            await db.rollback()
            logger.exception("同步活跃设备绑定异常")
            return []

    if not bindings:
        return []

    out: list[tuple[int, str, str, int | None, int | None]] = []
    async with AsyncSessionLocal() as db:
        for b in bindings:
            did = int(b.device_id)
            pid = int(b.pet_id) if getattr(b, "pet_id", None) is not None else None
            tz = canonical_tz(b.timezone or "UTC", default="UTC")
            sn = b.device_sn or ""
            bid = int(b.bind_id) if getattr(b, "bind_id", None) else None
            await db.execute(text("""
                INSERT INTO device_sync_state
                    (device_id, user_id, pet_id, user_timezone, device_sn, bind_id,
                     last_processed_ts, last_sync_at, updated_at)
                VALUES (:did, :uid, :pid, :tz, :sn, :bid, 0, :now, :now)
                ON DUPLICATE KEY UPDATE
                    user_id       = VALUES(user_id),
                    pet_id        = VALUES(pet_id),
                    user_timezone = VALUES(user_timezone),
                    device_sn     = VALUES(device_sn),
                    bind_id       = VALUES(bind_id),
                    updated_at    = VALUES(updated_at)
            """), {
                "did": did,
                "uid": int(b.user_id),
                "pid": pid,
                "tz":  tz,
                "sn":  sn,
                "bid": bid,
                "now": now_ms,
            })
            out.append((did, sn, tz, bid, pid))
        await db.commit()

    if settings.enable_tdengine_env_sync:
        sem = asyncio.Semaphore(settings.device_concurrency)

        async def _env_only(did: int, sn: str, tz: str, bid: int | None) -> None:
            async with sem:
                try:
                    await _sync_env_for_device(did, sn, tz, bid)
                except Exception as e:
                    logger.warning("设备 {} 环境同步跳过: {}", did, e)

        await asyncio.gather(*[_env_only(did, sn, tz, bid) for did, sn, tz, bid, _ in out])

    logger.info("活跃设备绑定同步完成，共 {} 台设备", len(out))
    return out


def start_scheduler():
    global _main_loop
    _main_loop = asyncio.get_event_loop()
    if settings.enable_server_behavior_inference:
        _scheduler.add_job(
            _run(run_inference_cycle),
            IntervalTrigger(seconds=settings.fetch_interval_sec),
            id="inference_cycle",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
    else:
        _scheduler.add_job(
            _run(sync_active_device_bindings),
            IntervalTrigger(seconds=max(60, settings.device_sync_interval_sec)),
            id="device_binding_sync",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        _main_loop.create_task(sync_active_device_bindings())

    _scheduler.add_job(
        _run(run_batch_assessment),
        CronTrigger.from_crontab(settings.assessment_cron),
        id="batch_assessment",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    _scheduler.add_job(
        _run(run_baseline_update),
        CronTrigger.from_crontab(settings.baseline_update_cron),
        id="baseline_update",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    _scheduler.start()
    if settings.enable_server_behavior_inference:
        logger.info(
            "调度器已启动（服务端行为识别开启） — 推理每 {} 秒执行，评估 {}，基线更新 {}",
            settings.fetch_interval_sec,
            settings.assessment_cron,
            settings.baseline_update_cron,
        )
    else:
        logger.info(
            "调度器已启动（端侧行为识别模式：服务端行为推理与已弃用的TDengine已屏蔽） — 绑定同步每 {} 秒，皮肤评估 {}，基线更新 {}",
            settings.device_sync_interval_sec,
            settings.assessment_cron,
            settings.baseline_update_cron,
        )


def stop_scheduler():
    if _scheduler.running:
        _scheduler.shutdown(wait=False)
    logger.info("调度器已停止")


# ---------------------------------------------------------------------------
# 以下为旧版服务端原始 IMU 推理分支（默认屏蔽，仅在 ENABLE_SERVER_BEHAVIOR_INFERENCE=true 时懒加载）
# ---------------------------------------------------------------------------

async def _sync_env_for_device(
    device_id: int,
    device_sn: str,
    user_timezone: str | None,
    bind_id: int | None = None,
) -> None:
    if not settings.enable_tdengine_env_sync:
        return
    from db.tdengine import td_fetch_env

    tbl = f"{settings.pg_schema_environment}.d_{device_id}"
    async with AsyncSessionLocal() as db:
        row = (await db.execute(text("""
            SELECT last_env_ts FROM device_sync_state WHERE device_id = :did
        """), {"did": device_id})).fetchone()
    last_env_ts = int(row.last_env_ts) if row else 0

    env_rows = await asyncio.to_thread(td_fetch_env, device_sn, last_env_ts)
    if not env_rows:
        return

    async with AsyncSessionLocal() as db:
        await db.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {tbl} (
                ts              BIGINT       PRIMARY KEY,
                bind_id         BIGINT,
                env_temp        DECIMAL(5,2),
                env_humidity    DECIMAL(5,1),
                neck_temp       DECIMAL(5,2),
                local_date      VARCHAR(12),
                user_timezone   VARCHAR(32),
                created_at      BIGINT       NOT NULL,
                updated_at      BIGINT       NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        await db.commit()


async def run_inference_cycle() -> None:
    if not settings.enable_server_behavior_inference:
        logger.debug("服务端行为识别已屏蔽（端侧推理模式），跳过 run_inference_cycle")
        return
    from db.tdengine import td_fetch
    from modules.inference.model import get_classifier

    clf = get_classifier()
    bindings = await sync_active_device_bindings()
    now_ms = int(time.time() * 1000)
    for did, sn, tz, bid, pid in bindings:
        async with AsyncSessionLocal() as db:
            row = (await db.execute(text(
                "SELECT last_processed_ts FROM device_sync_state WHERE device_id = :did"
            ), {"did": did})).fetchone()
        last_ts = int(row.last_processed_ts) if row else 0
        imu_rows = await asyncio.to_thread(td_fetch, sn, last_ts)
        if not imu_rows:
            continue
        day_rows_sorted = sorted(imu_rows, key=lambda r: r["ts_ms"])
        data = np.array(
            [[r["ax"], r["ay"], r["az"], r["gx"], r["gy"], r["gz"]] for r in day_rows_sorted],
            dtype=np.float32,
        )
        events = clf.predict(data, day_rows_sorted[0]["ts_ms"], device_id=did)
        tbl = f"{settings.pg_schema_behavior}.d_{did}"
        async with AsyncSessionLocal() as db:
            for ev in events:
                btype = int(ev["behavior_type"])
                dur_sec = round((ev["end_time"] - ev["start_time"]) / 1000.0, 2)
                await db.execute(text(f"""
                    INSERT IGNORE INTO {tbl}
                        (bind_id, ts_start, ts_end, behavior, behavior_label, duration_sec, confidence,
                         local_start, local_end, user_timezone)
                    VALUES
                        (:bind_id, :ts_start, :ts_end, :behavior, :behavior_label, :duration_sec, :confidence,
                         :local_start, :local_end, :tz)
                """), {
                    "bind_id":        bid,
                    "ts_start":       ev["start_time"],
                    "ts_end":         ev["end_time"],
                    "behavior":       btype,
                    "behavior_label": _BEHAVIOR_ZH.get(btype, "未知"),
                    "duration_sec":   dur_sec,
                    "confidence":     ev["confidence"],
                    "local_start":    _ts_to_local_str(ev["start_time"], tz),
                    "local_end":      _ts_to_local_str(ev["end_time"], tz),
                    "tz":             tz,
                })
            max_ts = min(max(r["ts_ms"] for r in day_rows_sorted), now_ms)
            await db.execute(text("""
                UPDATE device_sync_state SET last_processed_ts = :ts, last_sync_at = :now, updated_at = :now
                WHERE device_id = :did
            """), {"ts": max_ts, "now": now_ms, "did": did})
            await db.commit()
        today_ts = _day_start_utc_ms(now_ms, tz)
        async with AsyncSessionLocal() as db:
            await assess_device(db, did, today_ts, tz, bind_id=bid, pet_id=pid)
