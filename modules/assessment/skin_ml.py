"""纯项圈端侧行为驱动 · 硬件行为 C 评分评估引擎（输出 C0 / C1 / C2 + c_value + is_red_flag + 简短/详细双层解释）。

职责边界说明：
- 算法侧仅负责基于项圈端侧行为事件（活动=1 / 睡觉=2 / 抓挠=3 / 松动=4 / 未佩戴=5）评估硬件行为等级
  **C0 / C1 / C2**、行为风险分 **c_value (0~100)**、红旗信号 **is_red_flag**，以及配套的两层可解释文案：
  1) **reason_brief**：一句话简短说明为什么判定为当前 C 结果；
  2) **reason_detail**：包含结论概率、佩戴与基线背景、频次时长偏离、簇发与睡眠打断、判定规则在内的详细说明；
- 综合皮肤协议状态（S 等级）由后端结合本算法输出的 C 等级、宠主问卷及复查状态综合判定，算法侧不输出 S 等级。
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

C_LEVEL_NAMES = {0: "C0", 1: "C1", 2: "C2"}
C_LEVEL_LABELS_ZH = {0: "行为正常", 1: "行为轻度异常", 2: "行为明显异常"}
PHASE_LABELS_ZH = {
    0: "新戴适应学习期(<3绿灯天)",
    1: "基线初评期(3~6绿灯天)",
    2: "基线进阶期(7~29绿灯天)",
    3: "个体基线稳态期(>=30绿灯天)",
}
QUALITY_LABELS_ZH = {
    "green": "绿灯完整佩戴(>=12h，计入个体基线)",
    "yellow": "黄灯半天佩戴(4~12h，仅单向高把握预警，不污染基线)",
    "red": "红灯佩戴不足(<4h，跳过模型评估)",
}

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
            raise FileNotFoundError(f"行为C评分评估模型权重不存在: {p}")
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
            "output_domain": "C0/C1/C2",
            "version": b.get("version", "unknown"),
            "variants": models,
            "path": str(p),
        }
    except Exception as e:
        return {
            "available": False,
            "output_domain": "C0/C1/C2",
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


def predict_c_proba_single(features: dict[str, float], bundle: dict | None = None) -> tuple[np.ndarray, str]:
    """根据特征字典执行 16 维或 19 维三模型融合推理，返回 ([p_c0, p_c1, p_c2], variant_used)。"""
    b = bundle or load_skin_ensemble()
    has_mxacc = any(float(features.get(k) or 0.0) > 1e-6 for k in ("m2_acc", "m30_acc", "m60_acc"))
    variant = "19feat" if (has_mxacc and "19feat" in b["models"]) else "16feat"
    m_dict = b["models"][variant]
    fkeys: list[str] = m_dict["feature_keys"]
    fmap = {k: i for i, k in enumerate(fkeys)}
    x = np.array([float(features.get(k, 0.0)) for k in fkeys], dtype=np.float32)

    n_cls = len(m_dict["classes"])
    w_xgb, w_gbdt, w_rf = m_dict["voting_weights"]

    z_xgb = np.array(m_dict["xgb"]["raw_base_score"], dtype=np.float64)
    for ti, tr in enumerate(m_dict["xgb"]["trees"]):
        z_xgb[ti % n_cls] += _eval_xgb_tree(tr, x, fmap)
    p_xgb = _softmax_1d(z_xgb)

    z_gbdt = np.array(m_dict["gbdt"]["init"], dtype=np.float64)
    lr = float(m_dict["gbdt"]["lr"])
    for stg in m_dict["gbdt"]["stages"]:
        for ci, tr in enumerate(stg):
            z_gbdt[ci] += lr * _eval_sk_tree(tr, x)[0]
    p_gbdt = _softmax_1d(z_gbdt)

    p_rf = np.zeros(n_cls, dtype=np.float64)
    for tr in m_dict["rf"]["trees"]:
        v = np.array(_eval_sk_tree(tr, x), dtype=np.float64)
        s = v.sum()
        if s > 0:
            v = v / s
        p_rf += v
    p_rf /= max(1, len(m_dict["rf"]["trees"]))

    p_ens = (w_xgb * p_xgb + w_gbdt * p_gbdt + w_rf * p_rf) / (w_xgb + w_gbdt + w_rf)
    return p_ens.astype(np.float64), f"{b.get('version', 'cscore_v2')}:{variant}"


predict_skin_proba_single = predict_c_proba_single


# ---------------------------------------------------------------------------
# 佩戴质量门控、30天因果个体基线与双层可解释文案生成
# ---------------------------------------------------------------------------

def quality_tier_of_minutes(wear_minutes: float) -> str:
    if wear_minutes >= settings.skin_green_wear_minutes:
        return "green"
    if wear_minutes >= settings.skin_yellow_wear_minutes:
        return "yellow"
    return "red"


def quality_code_of_tier(qt: str) -> int:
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


def _build_c_explanations(
    *,
    decision_tag: str,
    c_level: str,
    c_idx: int,
    c_value: float,
    is_red_flag: bool,
    probs: tuple[float, float, float],
    qt: str,
    wear_minutes: int,
    wear_h: float,
    phase: int,
    n_g30: int,
    total_green: int,
    base_rate: float,
    rate: float,
    ema3: float,
    rel_ratio: float,
    rel_pop_ratio: float,
    ev_cnt: int,
    tot_dur_sec: float,
    avg_dur_sec: float,
    max_dur_sec: float,
    cluster_cnt: int,
    night_cnt: int,
    deep_night_cnt: int,
    rest_int_cnt: int,
    final_streak: int,
) -> tuple[str, str]:
    """构建 (reason_brief, reason_detail) 双层解释文案（reason_detail 分维度分条输出）。"""
    p0, p1, p2 = probs
    pop_prior = settings.skin_pop_healthy_rate
    phase_zh = PHASE_LABELS_ZH.get(phase, f"阶段{phase}")
    qt_zh = QUALITY_LABELS_ZH.get(qt, qt)
    burst_pct = (cluster_cnt / max(ev_cnt, 1)) * 100.0 if ev_cnt > 0 else 0.0
    rf_txt = "已触发" if is_red_flag else "未触发"

    # 1) 红灯（佩戴 <4h 跳过）
    if decision_tag == "red_gate":
        brief = (
            f"C0（佩戴不足跳过评估）：当日有效佩戴仅 {wear_h:.1f} 小时（<4h 门槛），"
            f"数据不足跳过模型判定，默认维持 C0。"
        )
        detail = "\n".join([
            "1. 评估结论",
            "   - 等级与评分：C0（因佩戴时长不足跳过模型推理，C评分记 0.0 / 100，红旗信号：未触发）",
            "2. 佩戴质量与基线",
            f"   - 当日佩戴：{wear_h:.1f} 小时（{wear_minutes} 分钟）｜{qt_zh}",
            f"   - 个体基线：{base_rate:.2f} 次/h（近30天绿灯 {n_g30} 天 / 累计 {total_green} 天，{phase_zh}；健康犬群体参考 {pop_prior:.2f} 次/h）",
            "3. 抓挠频次与时长（仅短时片段）",
            f"   - 片段统计：记录到抓挠 {ev_cnt} 次｜累计 {tot_dur_sec:.1f} 秒｜单次最长 {max_dur_sec:.1f} 秒",
            "4. 连续性状态",
            f"   - 连续异常：原样保留此前计数（{final_streak} 天），不重置也不累加",
            "5. 判定依据",
            "   - 有效佩戴低于 4 小时采样代表性不足，按门控规则跳过当日模型评估且不计入个体基线，避免短时样本放大假阳性。",
        ])
        return brief, detail

    # 2) 新戴前 1~2 绿灯天适应期保护
    if decision_tag == "phase0_learning":
        brief = (
            f"C0（基线学习期 {total_green}/3 绿灯天）：当日抓挠 {rate:.2f} 次/h（共 {ev_cnt} 次），"
            f"处于新戴项圈适应保护期，暂不判为异常。"
        )
        b145 = base_rate * 1.45
        b180 = base_rate * 1.80
        b300 = base_rate * 3.00
        detail = "\n".join([
            "1. 评估结论",
            f"   - 等级与评分：C0（基线学习期保护，折算 C评分 {c_value:.1f} / 100，红旗信号：未触发）",
            "     · 评分参考：C0 正常 0~29 ｜ C1 轻度异常 30~49 ｜ C2 明显异常 50~100",
            f"   - 模型原始概率：P(C0)={p0:.1%} ｜ P(C1)={p1:.1%} ｜ P(C2)={p2:.1%}",
            "2. 佩戴质量与基线",
            f"   - 当日佩戴：{wear_h:.1f} 小时（{wear_minutes} 分钟）｜{qt_zh}",
            "     · 佩戴分级：绿灯 >=12h 完整佩戴 ｜ 黄灯 4~12h 半天观察 ｜ 红灯 <4h 跳过",
            f"   - 学习进度：第 {total_green} / 3 个有效绿灯天（{phase_zh}）",
            "     · 基线阶段：0~2天 适应学习期 ｜ 3~6天 基线初评期 ｜ 7~29天 基线进阶期 ｜ >=30天 稳态期",
            f"   - 过渡基线：{base_rate:.2f} 次/h（经验贝叶斯收缩值）",
            f"   - 群体参考：健康犬均值 {pop_prior:.2f} 次/h",
            "     · 群体档位：正常 <1.0 次/h ｜ 偏高 1.0~1.8 次/h ｜ 明显偏高 >=1.8 次/h，仅作参考非硬切",
            "3. 抓挠频次与时长",
            f"   - 抓挠频次：共 {ev_cnt} 次（{rate:.2f} 次/h，3日平滑 {ema3:.2f} 次/h）",
            f"   - 相对过渡基线：{rel_ratio:.2f} 倍",
            f"     · 基线倍数参考：正常 <1.45倍/<{b145:.2f}次/h ｜ 关注 1.45~1.8倍/{b145:.2f}~{b180:.2f}次/h ｜ 偏高 1.8~3.0倍/{b180:.2f}~{b300:.2f}次/h ｜ 红旗 >=3.0倍/>={b300:.2f}次/h",
            f"   - 相对健康犬均值：{rel_pop_ratio:.2f} 倍",
            "     · 群体倍数参考：正常 <1.5倍 ｜ 偏高 1.5~2.8倍 ｜ 明显偏高 >=2.8倍，仅作参考非硬切",
            f"   - 抓挠时长：累计 {tot_dur_sec:.1f} 秒｜单次平均 {avg_dur_sec:.1f} 秒｜单次最长 {max_dur_sec:.1f} 秒",
            "     · 时长参考：累计 <45秒 极低护栏 ｜ >=180秒 红旗参与线；单次最长 <18秒 极低护栏 ｜ >=60秒 红旗触发线",
            "4. 簇发与睡眠影响",
            f"   - 密集簇发：10分钟内连续簇发 {cluster_cnt} 次（占比 {burst_pct:.0f}%）",
            f"   - 夜间与睡眠：夜间(22:00-06:00) {night_cnt} 次｜凌晨深睡(00:00-05:00) {deep_night_cnt} 次｜打断持续睡眠 {rest_int_cnt} 次",
            "     · 睡眠打断参考：0次 正常 ｜ 1~2次 关注 ｜ >=3次且>=1.5次/h 红旗触发线",
            "5. 判定依据",
            "   - 注：以上单维区间用于辅助理解与护栏说明，学习期内仅在极端狂挠红旗时穿透保护。",
            "   - 犬只首次佩戴项圈前 1~2 天常有异物适应性抓挠；当日未触发极端狂挠红旗（>=3.5次/h且>=5分钟或单次>=75秒），故输出 C0 并继续建立个体基线。",
        ])
        return brief, detail

    # 按本犬当前基线折算绝对频次参考区间
    b145 = base_rate * 1.45
    b180 = base_rate * 1.80
    b300 = base_rate * 3.00

    # 3) C0 / C1 / C2 通用四维定量块（范围说明单独换行，不加括号）
    sections = [
        "1. 评估结论",
        f"   - 等级与评分：{c_level}（{C_LEVEL_LABELS_ZH[c_idx]}），C评分 {c_value:.1f} / 100，红旗信号：{rf_txt}",
        "     · 评分参考：C0 正常 0~29 ｜ C1 轻度异常 30~49 ｜ C2 明显异常 50~100",
        f"   - 模型融合概率：P(C0)={p0:.1%} ｜ P(C1)={p1:.1%} ｜ P(C2)={p2:.1%}",
        "2. 佩戴质量与基线",
        f"   - 当日佩戴：{wear_h:.1f} 小时（{wear_minutes} 分钟）｜{qt_zh}",
        "     · 佩戴分级：绿灯 >=12h 完整佩戴 ｜ 黄灯 4~12h 半天观察 ｜ 红灯 <4h 跳过",
        f"   - 个体基线：{base_rate:.2f} 次/h（近30天绿灯 {n_g30} 天 / 累计 {total_green} 天，{phase_zh}）",
        f"   - 群体参考：健康犬均值 {pop_prior:.2f} 次/h",
        "     · 群体档位：正常 <1.0 次/h ｜ 偏高 1.0~1.8 次/h ｜ 明显偏高 >=1.8 次/h，仅作参考非硬切",
        "3. 抓挠频次与时长",
        f"   - 抓挠频次：共 {ev_cnt} 次（{rate:.2f} 次/h，3日平滑 {ema3:.2f} 次/h）",
        f"   - 相对自身基线：{rel_ratio:.2f} 倍",
        f"     · 自身基线参考：正常 <1.45倍/<{b145:.2f}次/h ｜ 关注 1.45~1.8倍/{b145:.2f}~{b180:.2f}次/h ｜ 偏高 1.8~3.0倍/{b180:.2f}~{b300:.2f}次/h ｜ 红旗 >=3.0倍/>={b300:.2f}次/h",
        f"   - 相对健康犬均值：{rel_pop_ratio:.2f} 倍",
        "     · 群体倍数参考：正常 <1.5倍 ｜ 偏高 1.5~2.8倍 ｜ 明显偏高 >=2.8倍，仅作参考非硬切",
        f"   - 抓挠时长：累计 {tot_dur_sec:.1f} 秒｜单次平均 {avg_dur_sec:.1f} 秒｜单次最长 {max_dur_sec:.1f} 秒",
        "     · 时长参考：累计 <45秒 极低护栏 ｜ >=180秒 红旗参与线；单次最长 <18秒 极低护栏 ｜ >=60秒 红旗触发线",
        "4. 簇发与睡眠影响",
        f"   - 密集簇发：10分钟内连续簇发 {cluster_cnt} 次（占比 {burst_pct:.0f}%）",
        f"   - 夜间与睡眠：夜间(22:00-06:00) {night_cnt} 次｜凌晨深睡(00:00-05:00) {deep_night_cnt} 次｜打断持续睡眠 {rest_int_cnt} 次",
        "     · 睡眠打断参考：0次 正常 ｜ 1~2次 关注 ｜ >=3次且>=1.5次/h 红旗触发线",
        f"   - 持续性：连续异常 {final_streak} 天",
        "     · 持续性参考：0~1天 单日 ｜ >=2天 偏高可触发C1护栏 ｜ >=3天 偏高可触发C2升级",
    ]

    # 4) C0 各类正常场景
    if c_idx == 0:
        if decision_tag == "quiet_guardrail_c0":
            brief = (
                f"C0 行为正常：全天佩戴 {wear_h:.1f}h 仅抓挠 {ev_cnt} 次（{rate:.2f} 次/h，累计 {tot_dur_sec:.0f} 秒），"
                f"频次与时长均处于极低水平。"
            )
            rule_desc = "当日抓挠频率 <0.35 次/h、总时长 <45 秒且单次最长 <18 秒，命中极低抓挠防误报护栏，确认为 C0 行为正常。"
        elif decision_tag == "yellow_suppressed_c0":
            brief = (
                f"C0 半天佩戴观察中：佩戴 {wear_h:.1f}h 内抓挠 {ev_cnt} 次（{rate:.2f} 次/h），"
                f"未达半天高把握异常阈值，暂维持 C0 观察。"
            )
            rule_desc = "当日为 4~12h 黄灯半天佩戴，轻度波动未达到半天单向高置信预警线（P(C1)≥50% 或相对基线≥2.0倍），按降噪门控维持 C0 且不污染个体基线。"
        elif qt == "yellow":
            brief = (
                f"C0 行为正常（半天佩戴 {wear_h:.1f}h）：期间抓挠 {ev_cnt} 次（{rate:.2f} 次/h，基线 {base_rate:.2f} 次/h），"
                f"未见异常抓挠信号。"
            )
            rule_desc = f"三模型融合以 P(C0)={p0:.1%} 判定行为正常；因佩戴不足 12 小时，当日仅输出结论而不更新 30 天绿灯基线。"
        else:
            if rate <= base_rate * 0.85:
                cmp_txt = f"低于个体基线（{base_rate:.2f} 次/h）"
            elif rate <= base_rate * 1.25:
                cmp_txt = f"与个体基线（{base_rate:.2f} 次/h）基本一致"
            else:
                cmp_txt = f"略高于个体基线（{base_rate:.2f} 次/h）但仍在正常波动范围内"
            brief = f"C0 行为正常：当日抓挠 {ev_cnt} 次（{rate:.2f} 次/h），{cmp_txt}，昼夜与睡眠节律正常。"
            rule_desc = f"16维行为特征经 XGBoost+GBDT+RF 三模型软投票融合推理（P(C0)={p0:.1%} 主导），频次、时长、簇发度及夜间睡眠均未见异常偏离，判定为 C0。"
        detail = "\n".join(sections + [
            "5. 判定依据",
            "   - 注：以上单维区间用于辅助理解与护栏说明，最终等级由模型与规则综合判定，非单维硬切。",
            f"   - {rule_desc}",
        ])
        return brief, detail

    # 5) C1 / C2 异常场景
    highlights: list[str] = []
    if deep_night_cnt >= 2 or (deep_night_cnt >= 1 and c_idx == 2):
        highlights.append(f"凌晨深睡抓挠{deep_night_cnt}次")
    if rest_int_cnt >= 2 or (rest_int_cnt >= 1 and c_idx == 2):
        highlights.append(f"打断睡眠/静息{rest_int_cnt}次")
    if rel_ratio >= 1.6:
        highlights.append(f"较自身基线升高{rel_ratio:.1f}倍({rate:.2f}次/h)")
    elif rel_pop_ratio >= 1.8:
        highlights.append(f"高于健康犬均值{rel_pop_ratio:.1f}倍({rate:.2f}次/h)")
    else:
        highlights.append(f"抓挠频率{rate:.2f}次/h(共{ev_cnt}次)")
    if cluster_cnt >= 3:
        highlights.append(f"密集簇发抓挠{cluster_cnt}次")
    if max_dur_sec >= 25.0:
        highlights.append(f"单次最长{max_dur_sec:.0f}秒")
    if final_streak >= 2:
        highlights.append(f"连续{final_streak}天偏高")
    if qt == "yellow":
        highlights.append(f"半天佩戴({wear_h:.1f}h)单向预警")

    rf_tag = "（触发红旗）" if is_red_flag else ""
    brief = f"{c_level} {C_LEVEL_LABELS_ZH[c_idx]}{rf_tag}：" + "、".join(highlights[:4]) + "。"

    if decision_tag == "red_flag_guardrail_c2":
        rule_desc = (
            "命中红旗强异常规则（相对自身基线激增≥3倍且高频长抓挠、或单次连续狂挠≥60秒、或多次打断持续睡眠），"
            f"结合模型概率 P(C2)={p2:.1%} 直接定级为 C2 明显异常。"
        )
    elif decision_tag == "streak_guardrail_c2":
        rule_desc = f"抓挠已连续 {final_streak} 天持续偏离基线且伴随较高异常倾向（P(C2)={p2:.1%}，频率 {rate:.2f} 次/h），按持续性升级规则判定为 C2。"
    elif decision_tag == "moderate_guardrail_c1":
        rule_desc = f"抓挠频率连续 {final_streak} 天高于自身基线 {rel_ratio:.1f} 倍（{rate:.2f} 次/h），命中持续抬头预警护栏，判定为 C1 轻度异常。"
    else:
        dom_p = p1 if c_idx == 1 else p2
        rule_desc = (
            f"16维行为特征经 XGBoost+GBDT+RF 三模型软投票融合推理（P({c_level})={dom_p:.1%} 主导），"
            f"结合个体基线偏离（{rel_ratio:.2f}x）、簇发强度（{cluster_cnt}次）与夜间睡眠打断（{rest_int_cnt}次），综合判定为 {c_level}。"
        )

    detail = "\n".join(sections + [
        "5. 判定依据",
        "   - 注：以上单维区间用于辅助理解与护栏说明，最终等级由模型与规则综合判定，非单维硬切。",
        f"   - {rule_desc}",
    ])
    return brief, detail


@dataclass
class BehaviorCEvalResult:
    c_level: str                   # "C0" / "C1" / "C2"
    c_idx: int                     # 0=C0 / 1=C1 / 2=C2
    c_value: float                 # 0~100 硬件行为风险评分
    is_red_flag: bool              # 是否触发强红旗信号
    probabilities: tuple[float, float, float]  # (p_c0, p_c1, p_c2)
    reason_brief: str              # 简单说明：一句话解释为什么是该 C 结果（C0/C1/C2 全覆盖）
    reason_detail: str             # 详细说明：分维度定量指标与模型/规则完整判定依据
    quality_tier: str              # "green" / "yellow" / "red"
    data_quality: int              # 0=绿, 2=黄, 1=红
    wear_minutes: int
    scratch_count: int
    scratch_duration_sec: float
    scratch_max_dur_sec: float
    eval_phase: int
    valid_days_30d: int
    total_green_days: int
    baseline_rate_per_h: float
    scratch_per_h: float
    ema3_rate_per_h: float
    cluster_count: int
    night_scratch_count: int
    deep_night_count: int
    rest_interrupt_count: int
    consec_abnormal: int
    is_abnormal: bool
    alert_level: int
    alert_reason: str | None       # 兼容旧字段（异常/门控/学习期填入简短说明，常规稳态C0为None）
    features: dict[str, float]
    model_version: str


def evaluate_daily_c_score(
    behavior_events: list[tuple[int, int, int, float]],
    stat_date_ts: int,
    user_timezone: str | None = None,
    history: list[HistoricalDayPoint] | None = None,
    mxacc: dict[str, float] | None = None,
    max_bridge_gap_minutes: int | None = None,
) -> BehaviorCEvalResult:
    """输入当日端侧行为事件 [(ts_start_ms, ts_end_ms, behavior_code, confidence), ...] 与历史记录，
    输出完整硬件行为 C0/C1/C2 结果以及简短/详细双层解释。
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

    rel_ratio = (rate + 0.15) / (base_rate + 0.15)
    rel_pop_ratio = (rate + 0.1) / (settings.skin_pop_healthy_rate + 0.1)

    if qt == "red":
        empty_feats = {k: 0.0 for k in FEATURE_KEYS_16}
        empty_feats["wear_ratio"] = wear_h / 24.0
        brief, detail = _build_c_explanations(
            decision_tag="red_gate",
            c_level="C0",
            c_idx=0,
            c_value=0.0,
            is_red_flag=False,
            probs=(1.0, 0.0, 0.0),
            qt="red",
            wear_minutes=wear_minutes_i,
            wear_h=wear_h,
            phase=phase,
            n_g30=n_g30,
            total_green=total_green,
            base_rate=base_rate,
            rate=rate,
            ema3=ema3,
            rel_ratio=rel_ratio,
            rel_pop_ratio=rel_pop_ratio,
            ev_cnt=ev_cnt,
            tot_dur_sec=tot_dur_sec,
            avg_dur_sec=avg_dur_sec,
            max_dur_sec=max_dur_sec,
            cluster_cnt=cluster_cnt,
            night_cnt=night_cnt,
            deep_night_cnt=deep_night_cnt,
            rest_int_cnt=rest_int_cnt,
            final_streak=prev_streak,
        )
        return BehaviorCEvalResult(
            c_level="C0",
            c_idx=0,
            c_value=0.0,
            is_red_flag=False,
            probabilities=(1.0, 0.0, 0.0),
            reason_brief=brief,
            reason_detail=detail,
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
            alert_reason=brief,
            features=empty_feats,
            model_version="skip:red_wear_gate",
        )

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
        "rel_pop_ratio": float(rel_pop_ratio),
        "sec_per_day": float(tot_dur_sec * (24.0 / max(wear_h, 4.0))),
        "deep_night_rate": float(deep_night_cnt / deep_night_wear_h),
        "rest_interrupted_rate": float(rest_int_cnt / max(wear_h, 1.0)),
    }
    if mxacc:
        for k in ("m2_acc", "m30_acc", "m60_acc"):
            if mxacc.get(k) is not None:
                feats[k] = float(mxacc[k])

    probs, model_ver = predict_c_proba_single(feats)
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])
    c_idx = int(np.argmax(probs))
    decision_tag = "model_ensemble"

    red_flag_hit = (
        (rel_ratio >= 3.0 and rate >= 1.8 and dur_min >= 3.0)
        or (max_dur_sec >= 60.0 and rate >= 1.2)
        or (rest_int_cnt >= 3 and rate >= 1.5)
    )

    if rate < 0.35 and dur_min < 0.75 and max_dur_sec < 18.0:
        c_idx = 0
        red_flag_hit = False
        decision_tag = "quiet_guardrail_c0"
    elif red_flag_hit:
        c_idx = 2
        decision_tag = "red_flag_guardrail_c2"
    elif streak >= 3 and (p2 >= 0.38 or rate >= 2.2):
        if c_idx != 2:
            decision_tag = "streak_guardrail_c2"
        c_idx = 2
    elif c_idx == 0 and rel_ratio >= 1.8 and rate >= 1.0 and streak >= 2:
        c_idx = 1
        decision_tag = "moderate_guardrail_c1"

    extreme_cold_flare = (rate >= 3.5 and dur_min >= 5.0) or max_dur_sec >= 75.0
    if phase == 0 and not extreme_cold_flare:
        c_val_learn = round(min(28.0, 12.0 * p1 + 22.0 * p2), 1)
        probs_r = (round(p0, 4), round(p1, 4), round(p2, 4))
        brief, detail = _build_c_explanations(
            decision_tag="phase0_learning",
            c_level="C0",
            c_idx=0,
            c_value=c_val_learn,
            is_red_flag=False,
            probs=probs_r,
            qt=qt,
            wear_minutes=wear_minutes_i,
            wear_h=wear_h,
            phase=phase,
            n_g30=n_g30,
            total_green=total_green,
            base_rate=base_rate,
            rate=rate,
            ema3=ema3,
            rel_ratio=rel_ratio,
            rel_pop_ratio=rel_pop_ratio,
            ev_cnt=ev_cnt,
            tot_dur_sec=tot_dur_sec,
            avg_dur_sec=avg_dur_sec,
            max_dur_sec=max_dur_sec,
            cluster_cnt=cluster_cnt,
            night_cnt=night_cnt,
            deep_night_cnt=deep_night_cnt,
            rest_int_cnt=rest_int_cnt,
            final_streak=0,
        )
        return BehaviorCEvalResult(
            c_level="C0",
            c_idx=0,
            c_value=c_val_learn,
            is_red_flag=False,
            probabilities=probs_r,
            reason_brief=brief,
            reason_detail=detail,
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
            alert_reason=brief,
            features=feats,
            model_version=model_ver,
        )

    if qt == "yellow" and c_idx == 1 and p1 < 0.50 and rel_ratio < 2.0:
        c_idx = 0
        decision_tag = "yellow_suppressed_c0"

    c_level = C_LEVEL_NAMES[c_idx]
    is_abnormal = c_idx >= 1
    is_red_flag = bool(c_idx == 2 and (red_flag_hit or p2 >= 0.65))

    if is_abnormal:
        final_streak = max(1, streak)
    else:
        final_streak = prev_streak if qt == "yellow" else 0

    raw_risk = 38.0 * p1 + 82.0 * p2 + min(18.0, max(0.0, rel_ratio - 1.0) * 6.0)
    if c_idx == 0:
        c_val = min(29.0, max(2.0, raw_risk * 0.55))
        alert_level = 0
    elif c_idx == 1:
        c_val = min(49.0, max(30.0, 30.0 + 19.0 * max(p1, 0.5 * p2)))
        alert_level = 1
    else:
        c_val = min(100.0, max(50.0, 50.0 + 45.0 * max(p2, min(1.0, (rel_ratio - 1.5) / 3.0))))
        alert_level = 3 if final_streak >= 5 else 2

    c_val_r = round(c_val, 1)
    probs_r = (round(p0, 4), round(p1, 4), round(p2, 4))
    brief, detail = _build_c_explanations(
        decision_tag=decision_tag,
        c_level=c_level,
        c_idx=c_idx,
        c_value=c_val_r,
        is_red_flag=is_red_flag,
        probs=probs_r,
        qt=qt,
        wear_minutes=wear_minutes_i,
        wear_h=wear_h,
        phase=phase,
        n_g30=n_g30,
        total_green=total_green,
        base_rate=base_rate,
        rate=rate,
        ema3=ema3,
        rel_ratio=rel_ratio,
        rel_pop_ratio=rel_pop_ratio,
        ev_cnt=ev_cnt,
        tot_dur_sec=tot_dur_sec,
        avg_dur_sec=avg_dur_sec,
        max_dur_sec=max_dur_sec,
        cluster_cnt=cluster_cnt,
        night_cnt=night_cnt,
        deep_night_cnt=deep_night_cnt,
        rest_int_cnt=rest_int_cnt,
        final_streak=final_streak,
    )
    alert_reason = brief if (is_abnormal or qt == "yellow") else None

    return BehaviorCEvalResult(
        c_level=c_level,
        c_idx=c_idx,
        c_value=c_val_r,
        is_red_flag=is_red_flag,
        probabilities=probs_r,
        reason_brief=brief,
        reason_detail=detail,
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
        features=feats,
        model_version=model_ver,
    )


SkinEvalResult = BehaviorCEvalResult
evaluate_daily_skin = evaluate_daily_c_score
