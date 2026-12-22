"""纯项圈皮肤健康评估引擎（16/19维特征 + XGBoost/GBDT/RF 三模型软投票融合 + 三档佩戴质量门控 + 30天因果个体基线）。

设计原则（与 smart-label 最新零泄漏皮肤评估模型 skin_1215 同源）：
1. 纯端侧行为事件驱动：无需服务端拉取原始 IMU 波形或依赖 TDengine，仅凭端侧上报至
   pet_dog_behavior.d_{device_id} 的行为事件（活动=1 / 睡觉=2 / 抓挠=3 / 松动=4 / 未佩戴=5）
   即可完整计算 16 维核心特征（若额外传入 m2_acc / m30_acc / m60_acc 则自动切换 19 维融合模型）；
2. 端侧重叠区间求并与静息空档桥接：自动处理抓挠事件嵌套在活动/睡眠段内部的重叠去重，以及离散片段间
   <= 90 分钟的佩戴桥接，避免佩戴时长翻倍或漏计；
3. 抗蓝牙断联三档门控：
   - 绿灯 (>=12h)：正常输出 S0/S1/S2，并纳入 30 天个体绿灯基线；
   - 黄灯 (4~12h)：单向高置信预警（仅 S1/S2 告警，S0 标记观察且绝不污染个体基线）；
   - 红灯 (<4h)  ：有效佩戴不足，跳过评估、不误报、原样保留连抓天数；
4. 冷启动与个体基线：
   - 新戴第 1~2 绿灯天处于项圈适应期（除非极端红旗狂挠，否则仅学习基线不出误报）；
   - 满 5 绿灯天自动剥离前 1~2 天高于稳态 1.5x 的项圈不适应尖峰；
   - 1~6 绿灯天对群体健康先验（0.65 次/h）做经验贝叶斯收缩，>=7 天完全使用个体 30 天中位数基线；
5. 零 pickle 脆弱性：使用 JSON 树结构 + 纯 NumPy 推理，跨 Python / scikit-learn 版本逐位一致（误差 <6e-8）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone as dt_tz
import json
from pathlib import Path
import threading

import numpy as np

from config import settings
from modules.assessment.queries import summarize_day_behavior_intervals
from modules.inference.labels import BehaviorLabel
from timezones import resolve as resolve_tz

TIER_NAMES = {0: "S0", 1: "S1", 2: "S2"}
TIER_LABELS_ZH = {0: "正常", 1: "轻度留意", 2: "建议看兽医"}
C_LEVEL_MAP = {0: "C0", 1: "C1", 2: "C2"}

FEATURE_KEYS_16 = [
    "scratch_per_h",
    "ema3_scratch_per_h",
    "dur_sec_per_h",
    "avg_dur_sec",
    "max_dur_sec",
    "cluster_per_h",
    "burst_ratio",
    "night_ratio",
    "zn_rate",
    "rel_count_ratio",
    "persistence_bridged",
    "wear_ratio",
    "rel_pop_ratio",
    "sec_per_day",
    "deep_night_rate",
    "rest_interrupted_rate",
]

FEATURE_KEYS_19 = FEATURE_KEYS_16 + ["m2_acc", "m30_acc", "m60_acc"]

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict | None = None
_BUNDLE_PATH_LOADED: str | None = None


def _resolve_model_path(raw_path: str | None = None) -> Path:
    p = Path(raw_path or settings.skin_model_path)
    if not p.is_absolute():
        root = Path(__file__).resolve().parents[2]
        p = root / p
    return p


def load_skin_ensemble(raw_path: str | None = None) -> dict:
    global _BUNDLE_CACHE, _BUNDLE_PATH_LOADED
    p = _resolve_model_path(raw_path)
    p_str = str(p)
    if _BUNDLE_CACHE is not None and _BUNDLE_PATH_LOADED == p_str:
        return _BUNDLE_CACHE
    with _BUNDLE_LOCK:
        if _BUNDLE_CACHE is not None and _BUNDLE_PATH_LOADED == p_str:
            return _BUNDLE_CACHE
        if not p.is_file():
            raise FileNotFoundError(f"皮肤评估模型权重不存在: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        _BUNDLE_CACHE = data
        _BUNDLE_PATH_LOADED = p_str
        return data


def get_skin_ensemble_status() -> dict:
    p = _resolve_model_path()
    try:
        b = load_skin_ensemble()
        models = list((b.get("models") or {}).keys())
        return {
            "available": True,
            "version": b.get("version", "unknown"),
            "variants": models,
            "path": str(p),
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e),
            "path": str(p),
        }


# ---------------------------------------------------------------------------
# 纯 NumPy 软投票树模型推理（XGBoost + sklearn GBDT + sklearn RF）
# ---------------------------------------------------------------------------

def _softmax_1d(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z)
    e = np.exp(z_shift)
    return e / np.sum(e)


def _eval_sk_tree(tree_d: dict, x_1d: np.ndarray) -> list[float]:
    node = 0
    f, t, l, r, v = tree_d["f"], tree_d["t"], tree_d["l"], tree_d["r"], tree_d["v"]
    while l[node] != -1:
        if x_1d[f[node]] <= t[node]:
            node = l[node]
        else:
            node = r[node]
    return v[node]


def _eval_xgb_tree(node_d: dict, x_1d: np.ndarray, fmap: dict[str, int]) -> float:
    while "leaf" not in node_d:
        split_f = node_d["split"]
        fidx = int(split_f[1:]) if split_f.startswith("f") and split_f[1:].isdigit() else fmap[split_f]
        val = x_1d[fidx]
        cond = node_d.get("split_condition", 0.0)
        if np.isnan(val):
            nxt = node_d["missing"]
        else:
            nxt = node_d["yes"] if np.float32(val) < np.float32(cond) else node_d["no"]
        for ch in node_d["children"]:
            if ch["nodeid"] == nxt:
                node_d = ch
                break
    return float(node_d["leaf"])


def predict_skin_proba_single(features: dict[str, float], bundle: dict | None = None) -> tuple[np.ndarray, str]:
    """根据特征字典执行 16 维或 19 维三模型融合推理，返回 ([p_s0, p_s1, p_s2], variant_used)。"""
    b = bundle or load_skin_ensemble()
    has_mxacc = any(float(features.get(k) or 0.0) > 1e-6 for k in ("m2_acc", "m30_acc", "m60_acc"))
    variant = "19feat" if (has_mxacc and "19feat" in b["models"]) else "16feat"
    m_dict = b["models"][variant]
    fkeys: list[str] = m_dict["feature_keys"]
    fmap = {k: i for i, k in enumerate(fkeys)}
    x = np.array([float(features.get(k, 0.0)) for k in fkeys], dtype=np.float32)

    n_cls = len(m_dict["classes"])
    w_xgb, w_gbdt, w_rf = m_dict["voting_weights"]

    # 1) XGBoost multi:softprob
    z_xgb = np.array(m_dict["xgb"]["raw_base_score"], dtype=np.float64)
    for ti, tr in enumerate(m_dict["xgb"]["trees"]):
        z_xgb[ti % n_cls] += _eval_xgb_tree(tr, x, fmap)
    p_xgb = _softmax_1d(z_xgb)

    # 2) GradientBoostingClassifier
    z_gbdt = np.array(m_dict["gbdt"]["init"], dtype=np.float64)
    lr = float(m_dict["gbdt"]["lr"])
    for stg in m_dict["gbdt"]["stages"]:
        for ci, tr in enumerate(stg):
            z_gbdt[ci] += lr * _eval_sk_tree(tr, x)[0]
    p_gbdt = _softmax_1d(z_gbdt)

    # 3) RandomForestClassifier
    p_rf = np.zeros(n_cls, dtype=np.float64)
    for tr in m_dict["rf"]["trees"]:
        v = np.array(_eval_sk_tree(tr, x), dtype=np.float64)
        s = v.sum()
        if s > 0:
            v = v / s
        p_rf += v
    p_rf /= max(1, len(m_dict["rf"]["trees"]))

    p_ens = (w_xgb * p_xgb + w_gbdt * p_gbdt + w_rf * p_rf) / (w_xgb + w_gbdt + w_rf)
    return p_ens.astype(np.float64), f"{b.get('version', 'skin_v2')}:{variant}"


# ---------------------------------------------------------------------------
# 佩戴质量门控、30天因果个体基线与 16/19 维特征计算
# ---------------------------------------------------------------------------

def quality_tier_of_minutes(wear_minutes: float) -> str:
    """三档佩戴质量门控：green (>=12h) / yellow (4~12h) / red (<4h)。"""
    if wear_minutes >= settings.skin_green_wear_minutes:
        return "green"
    if wear_minutes >= settings.skin_yellow_wear_minutes:
        return "yellow"
    return "red"


def quality_code_of_tier(qt: str) -> int:
    """映射到 MySQL data_quality 字段：0=绿灯完整，2=黄灯半天佩戴，1=红灯无效跳过。"""
    if qt == "green":
        return 0
    if qt == "yellow":
        return 2
    return 1


@dataclass
class HistoricalDayPoint:
    stat_date_ts: int
    wear_minutes: int
    scratch_count: int
    ema3_rate: float | None = None
    consec_abnormal: int = 0
    data_quality: int = 0


def compute_personal_baseline_rate(
    history: list[HistoricalDayPoint],
    today_ts: int,
    today_qt: str,
    today_rate: float,
    pop_prior: float | None = None,
) -> tuple[float, int, int]:
    """计算因果 30 天绿灯中位数个体基线（次/有效佩戴小时）。

    返回 (base_rate_per_h, n_green_30d, total_green_days)。
    """
    prior = float(pop_prior if pop_prior is not None else settings.skin_pop_healthy_rate)
    green_all: list[tuple[int, float]] = []
    for h in sorted(history, key=lambda r: r.stat_date_ts):
        if h.stat_date_ts >= today_ts:
            continue
        if h.wear_minutes >= settings.skin_green_wear_minutes and h.data_quality == 0:
            wh = max(1.0, h.wear_minutes / 60.0)
            green_all.append((h.stat_date_ts, float(h.scratch_count) / wh))

    if today_qt == "green":
        green_all.append((today_ts, today_rate))

    total_green = len(green_all)
    cutoff_ts = today_ts - 30 * 86_400_000
    rates_30d = [r for ts, r in green_all if ts >= cutoff_ts]

    # 新戴项圈不适应尖峰剥离：若满 >=5 个绿灯天，且前 1~2 天高于后续稳态中位数 1.5x，则剔除
    if len(rates_30d) >= 5:
        later_med = float(np.median(rates_30d[2:]))
        cleaned = [
            r for i, r in enumerate(rates_30d)
            if not (i < 2 and r > max(later_med * 1.5, 0.8))
        ]
        if cleaned:
            rates_30d = cleaned

    n_g30 = len(rates_30d)
    if n_g30 == 0:
        base_rate = prior
    elif n_g30 < 7:
        med_self = float(np.median(rates_30d))
        base_rate = (n_g30 * med_self + 2.0 * prior) / (n_g30 + 2.0)
    else:
        base_rate = float(np.median(rates_30d))

    return max(base_rate, 0.08), n_g30, total_green


def _local_hour(ts_ms: int, tz_name: str | None) -> float:
    tz = resolve_tz(tz_name)
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=dt_tz.utc).astimezone(tz)
    return dt.hour + dt.minute / 60.0


def _local_day_windows_ms(day_start_ms: int, tz_name: str | None) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """返回当地该自然日的 (day_end_ms, night_windows, deep_night_windows)，兼容夏令时 23h/25h 日。"""
    tz = resolve_tz(tz_name)
    dt0 = datetime.fromtimestamp(day_start_ms / 1000.0, tz=dt_tz.utc).astimezone(tz)
    d0 = dt0.replace(hour=0, minute=0, second=0, microsecond=0)
    d_next = (d0 + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    t0 = int(d0.timestamp() * 1000)
    if abs(t0 - day_start_ms) > 3_600_000:
        t0 = day_start_ms
        t_end = day_start_ms + 86_400_000
        t05 = day_start_ms + 5 * 3_600_000
        t06 = day_start_ms + 6 * 3_600_000
        t22 = day_start_ms + 22 * 3_600_000
    else:
        t_end = int(d_next.timestamp() * 1000)
        t05 = int(d0.replace(hour=5).timestamp() * 1000)
        t06 = int(d0.replace(hour=6).timestamp() * 1000)
        t22 = int(d0.replace(hour=22).timestamp() * 1000)
    return t_end, [(t0, t06), (t22, t_end)], [(t0, t05)]


def _overlap_ms(intervals: list[tuple[int, int]], windows: list[tuple[int, int]]) -> int:
    tot = 0
    for s, e in intervals:
        for ws, we in windows:
            a = max(s, ws)
            b = min(e, we)
            if b > a:
                tot += (b - a)
    return tot


@dataclass
class SkinEvalResult:
    skin_tier: str                 # "S0" / "S1" / "S2"
    tier_idx: int                  # 0 / 1 / 2
    c_level: str                   # "C0" / "C1" / "C2"
    probabilities: tuple[float, float, float]
    quality_tier: str              # "green" / "yellow" / "red"
    data_quality: int              # 0=绿, 2=黄, 1=红
    wear_minutes: int
    scratch_count: int
    scratch_duration_sec: float
    scratch_max_dur_sec: float
    eval_phase: int                # 0=适应期(<3绿灯天), 1=初评(3~6天), 2=进阶(7~29天), 3=稳态(>=30天)
    valid_days_30d: int
    total_green_days: int
    baseline_rate_per_h: float     # 个体基线（次/佩戴小时）
    scratch_per_h: float
    ema3_rate_per_h: float
    cluster_count: int
    night_scratch_count: int
    deep_night_count: int
    rest_interrupt_count: int
    consec_abnormal: int
    is_abnormal: bool
    alert_level: int               # 0=正常, 1=轻度留意(S1), 2=建议看兽医(S2), 3=连续重度紧急
    alert_reason: str | None
    behavior_c_score: float        # 0~100 纯行为皮肤风险分（<30 S0, 30~49.9 S1, >=50 S2）
    features: dict[str, float]
    model_version: str


def evaluate_daily_skin(
    behavior_events: list[tuple[int, int, int, float]],
    stat_date_ts: int,
    user_timezone: str | None = None,
    history: list[HistoricalDayPoint] | None = None,
    mxacc: dict[str, float] | None = None,
    max_bridge_gap_minutes: int | None = None,
) -> SkinEvalResult:
    """输入行为事件 [(ts_start_ms, ts_end_ms, behavior_code, confidence), ...] 与历史记录，
    输出完整 S0/S1/S2 皮肤评估结果及兼容 MySQL 表的各项评分。
    """
    hist_sorted = sorted(
        [h for h in (history or []) if h.stat_date_ts < stat_date_ts],
        key=lambda r: r.stat_date_ts,
    )
    day_end_ms, night_wins, deep_night_wins = _local_day_windows_ms(stat_date_ts, user_timezone)
    bridge_ms = int(
        (settings.skin_wear_bridge_gap_minutes if max_bridge_gap_minutes is None else max_bridge_gap_minutes)
        * 60_000
    )

    stats = summarize_day_behavior_intervals(
        behavior_events,
        day_start_ms=stat_date_ts,
        day_end_ms=day_end_ms,
        max_bridge_gap_ms=bridge_ms,
    )

    sleep_code = int(BehaviorLabel.SLEEP)
    lookback_ms = stat_date_ts - 6 * 3_600_000
    all_sleep_segs = sorted(
        (int(s), int(e))
        for s, e, b, _ in behavior_events
        if int(b) == sleep_code and int(e) > max(int(s), lookback_ms) and int(s) < day_end_ms
    )

    wore_ms = stats.wear_ms
    night_wore_ms = _overlap_ms(stats.worn_intervals, night_wins)
    deep_night_wore_ms = _overlap_ms(stats.worn_intervals, deep_night_wins)

    wear_minutes_f = wore_ms / 60_000.0
    wear_minutes_i = int(round(wear_minutes_f))
    wear_h = max(0.0, min(24.0, wear_minutes_f / 60.0))
    qt = quality_tier_of_minutes(wear_minutes_f)
    dq = quality_code_of_tier(qt)

    scratches = stats.scratch_events
    ev_cnt = len(scratches)
    durs_sec = [(e - s) / 1000.0 for s, e, _ in scratches]
    tot_dur_sec = float(sum(durs_sec))
    dur_min = tot_dur_sec / 60.0
    avg_dur_sec = tot_dur_sec / ev_cnt if ev_cnt > 0 else 0.0
    max_dur_sec = float(max(durs_sec, default=0.0))
    rate = ev_cnt / max(wear_h, 1.0) if wear_h > 0 else 0.0

    cluster_cnt = 0
    for i in range(1, ev_cnt):
        if (scratches[i][0] - scratches[i - 1][1]) <= 600_000:
            cluster_cnt += 1

    night_cnt = 0
    deep_night_cnt = 0
    rest_int_cnt = 0
    for s_ts, _, _ in scratches:
        if any(ws <= s_ts < we for ws, we in night_wins):
            night_cnt += 1
        elif _local_hour(s_ts, user_timezone) >= 22.0 or _local_hour(s_ts, user_timezone) < 6.0:
            night_cnt += 1
        if any(ws <= s_ts < we for ws, we in deep_night_wins):
            deep_night_cnt += 1
        elif 0.0 <= _local_hour(s_ts, user_timezone) < 5.0:
            deep_night_cnt += 1

        interrupted = False
        for sl_s, sl_e in all_sleep_segs:
            if sl_s > s_ts:
                break
            if sl_e <= s_ts and (s_ts - sl_e) <= 180_000 and (sl_e - sl_s) >= 300_000:
                interrupted = True
                break
            if sl_s <= s_ts <= sl_e and (s_ts - sl_s) >= 300_000:
                interrupted = True
                break
        if interrupted:
            rest_int_cnt += 1

    base_rate, n_g30, total_green = compute_personal_baseline_rate(
        hist_sorted, stat_date_ts, qt, rate
    )

    if total_green < 3:
        phase = 0
    elif total_green < 7:
        phase = 1
    elif total_green < 30:
        phase = 2
    else:
        phase = 3

    prev_ema = base_rate
    for h in reversed(hist_sorted):
        if h.ema3_rate is not None:
            prev_ema = float(h.ema3_rate)
            break
        if h.wear_minutes >= settings.skin_yellow_wear_minutes and h.data_quality in (0, 2):
            prev_ema = float(h.scratch_count) / max(1.0, h.wear_minutes / 60.0)
            break
    ema3 = prev_ema if qt == "red" else (0.5 * rate + 0.5 * prev_ema)

    prev_streak = 0
    for h in reversed(hist_sorted):
        if h.data_quality == 1:
            continue
        prev_streak = int(h.consec_abnormal)
        break

    if qt == "red":
        empty_feats = {k: 0.0 for k in FEATURE_KEYS_16}
        empty_feats["wear_ratio"] = wear_h / 24.0
        return SkinEvalResult(
            skin_tier="S0",
            tier_idx=0,
            c_level="C0",
            probabilities=(1.0, 0.0, 0.0),
            quality_tier="red",
            data_quality=1,
            wear_minutes=wear_minutes_i,
            scratch_count=ev_cnt,
            scratch_duration_sec=round(tot_dur_sec, 2),
            scratch_max_dur_sec=round(max_dur_sec, 2),
            eval_phase=phase,
            valid_days_30d=n_g30,
            total_green_days=total_green,
            baseline_rate_per_h=round(base_rate, 4),
            scratch_per_h=round(rate, 4),
            ema3_rate_per_h=round(ema3, 4),
            cluster_count=cluster_cnt,
            night_scratch_count=night_cnt,
            deep_night_count=deep_night_cnt,
            rest_interrupt_count=rest_int_cnt,
            consec_abnormal=prev_streak,
            is_abnormal=False,
            alert_level=0,
            alert_reason=f"有效佩戴时长不足4小时({wear_h:.1f}h)，跳过当日皮肤评估",
            behavior_c_score=0.0,
            features=empty_feats,
            model_version="skip:red_wear_gate",
        )

    rel_ratio = (rate + 0.15) / (base_rate + 0.15)
    elevated_prelim = (rel_ratio >= 1.45 and rate >= 0.75) or rate >= 1.6
    if elevated_prelim:
        streak = prev_streak + 1
    else:
        streak = prev_streak if qt == "yellow" else 0

    night_wear_h = max(0.5, night_wore_ms / 3_600_000.0)
    deep_night_wear_h = max(0.5, deep_night_wore_ms / 3_600_000.0)
    zn_rate = (rate - base_rate) / max(0.25, 0.5 * base_rate)

    feats: dict[str, float] = {
        "scratch_per_h": float(rate),
        "ema3_scratch_per_h": float(ema3),
        "dur_sec_per_h": float(tot_dur_sec / max(wear_h, 1.0)),
        "avg_dur_sec": float(avg_dur_sec),
        "max_dur_sec": float(max_dur_sec),
        "cluster_per_h": float(cluster_cnt / max(wear_h, 1.0)),
        "burst_ratio": float(cluster_cnt / max(ev_cnt, 1)),
        "night_ratio": float(night_cnt / max(ev_cnt, 1)),
        "zn_rate": float(zn_rate),
        "rel_count_ratio": float(rel_ratio),
        "persistence_bridged": float(min(streak, 7)),
        "wear_ratio": float(wear_h / 24.0),
        "rel_pop_ratio": float((rate + 0.1) / (settings.skin_pop_healthy_rate + 0.1)),
        "sec_per_day": float(tot_dur_sec * (24.0 / max(wear_h, 4.0))),
        "deep_night_rate": float(deep_night_cnt / deep_night_wear_h),
        "rest_interrupted_rate": float(rest_int_cnt / max(wear_h, 1.0)),
    }
    if mxacc:
        for k in ("m2_acc", "m30_acc", "m60_acc"):
            if mxacc.get(k) is not None:
                feats[k] = float(mxacc[k])

    probs, model_ver = predict_skin_proba_single(feats)
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])
    tier_idx = int(np.argmax(probs))

    if rate < 0.35 and dur_min < 0.75 and max_dur_sec < 18.0:
        tier_idx = 0
    elif (
        (rel_ratio >= 3.0 and rate >= 1.8 and dur_min >= 3.0)
        or (max_dur_sec >= 60.0 and rate >= 1.2)
        or (streak >= 3 and (p2 >= 0.38 or rate >= 2.2))
    ):
        tier_idx = 2
    elif tier_idx == 0 and rel_ratio >= 1.8 and rate >= 1.0 and streak >= 2:
        tier_idx = 1

    extreme_cold_flare = (rate >= 3.5 and dur_min >= 5.0) or max_dur_sec >= 75.0
    if phase == 0 and not extreme_cold_flare:
        return SkinEvalResult(
            skin_tier="S0",
            tier_idx=0,
            c_level="C0",
            probabilities=(round(p0, 4), round(p1, 4), round(p2, 4)),
            quality_tier=qt,
            data_quality=dq,
            wear_minutes=wear_minutes_i,
            scratch_count=ev_cnt,
            scratch_duration_sec=round(tot_dur_sec, 2),
            scratch_max_dur_sec=round(max_dur_sec, 2),
            eval_phase=phase,
            valid_days_30d=n_g30,
            total_green_days=total_green,
            baseline_rate_per_h=round(base_rate, 4),
            scratch_per_h=round(rate, 4),
            ema3_rate_per_h=round(ema3, 4),
            cluster_count=cluster_cnt,
            night_scratch_count=night_cnt,
            deep_night_count=deep_night_cnt,
            rest_interrupt_count=rest_int_cnt,
            consec_abnormal=0,
            is_abnormal=False,
            alert_level=0,
            alert_reason=f"皮肤健康基线学习中（{total_green}/3绿灯天，排除新戴项圈适应期干扰）",
            behavior_c_score=round(min(28.0, 12.0 * p1 + 22.0 * p2), 1),
            features=feats,
            model_version=model_ver,
        )

    if qt == "yellow" and tier_idx == 1 and p1 < 0.50 and rel_ratio < 2.0:
        tier_idx = 0

    skin_tier = TIER_NAMES[tier_idx]
    c_level = C_LEVEL_MAP[tier_idx]
    is_abnormal = tier_idx >= 1

    if is_abnormal:
        final_streak = max(1, streak)
    else:
        final_streak = prev_streak if qt == "yellow" else 0

    raw_risk = 38.0 * p1 + 82.0 * p2 + min(18.0, max(0.0, rel_ratio - 1.0) * 6.0)
    if tier_idx == 0:
        c_score = min(29.0, max(2.0, raw_risk * 0.55))
        alert_level = 0
    elif tier_idx == 1:
        c_score = min(49.0, max(30.0, 30.0 + 19.0 * max(p1, 0.5 * p2)))
        alert_level = 1
    else:
        c_score = min(100.0, max(50.0, 50.0 + 45.0 * max(p2, min(1.0, (rel_ratio - 1.5) / 3.0))))
        alert_level = 3 if final_streak >= 5 else 2

    reasons: list[str] = []
    if tier_idx >= 1:
        if deep_night_cnt >= 2 or feats["deep_night_rate"] >= 0.6:
            reasons.append(f"凌晨深睡抓挠{deep_night_cnt}次")
        if rest_int_cnt >= 2:
            reasons.append(f"打断睡眠/静息{rest_int_cnt}次")
        if rel_ratio >= 1.6:
            reasons.append(f"较自身基线升高{rel_ratio:.1f}倍({rate:.2f}次/h)")
        elif feats["rel_pop_ratio"] >= 1.8:
            reasons.append(f"高于健康犬均值{feats['rel_pop_ratio']:.1f}倍({rate:.2f}次/h)")
        if cluster_cnt >= 3:
            reasons.append(f"密集簇发抓挠{cluster_cnt}次")
        if max_dur_sec >= 25.0:
            reasons.append(f"单次最长{max_dur_sec:.0f}秒")
        if final_streak >= 2:
            reasons.append(f"连续{final_streak}天偏高")
        if qt == "yellow":
            reasons.append(f"半天佩戴({wear_h:.1f}h)单向预警")
        prefix = f"{skin_tier} {TIER_LABELS_ZH[tier_idx]}"
        alert_reason = f"{prefix}：" + ("、".join(reasons[:4]) if reasons else f"模型综合评估风险分 {c_score:.1f}")
    else:
        alert_reason = (
            f"半天佩戴({wear_h:.1f}h)观察中，暂未见明显异常且不计入健康基线"
            if qt == "yellow"
            else None
        )

    return SkinEvalResult(
        skin_tier=skin_tier,
        tier_idx=tier_idx,
        c_level=c_level,
        probabilities=(round(p0, 4), round(p1, 4), round(p2, 4)),
        quality_tier=qt,
        data_quality=dq,
        wear_minutes=wear_minutes_i,
        scratch_count=ev_cnt,
        scratch_duration_sec=round(tot_dur_sec, 2),
        scratch_max_dur_sec=round(max_dur_sec, 2),
        eval_phase=phase,
        valid_days_30d=n_g30,
        total_green_days=total_green,
        baseline_rate_per_h=round(base_rate, 4),
        scratch_per_h=round(rate, 4),
        ema3_rate_per_h=round(ema3, 4),
        cluster_count=cluster_cnt,
        night_scratch_count=night_cnt,
        deep_night_count=deep_night_cnt,
        rest_interrupt_count=rest_int_cnt,
        consec_abnormal=final_streak,
        is_abnormal=is_abnormal,
        alert_level=alert_level,
        alert_reason=alert_reason,
        behavior_c_score=round(c_score, 1),
        features=feats,
        model_version=model_ver,
    )
