"""评估用到的 SQL 与端侧区间聚合规则（不 import 任何重依赖）。

端侧上报至 pet_dog_behavior.d_{device_id} 的行为枚举约定：
  0 = 未知（旧模型低置信度窗口，项圈仍佩戴）
  1 = 活动 / 运动（佩戴）
  2 = 睡觉 / 睡眠（佩戴）
  3 = 抓挠（佩戴；注意端侧上报时 behavior=3 可能嵌套在 behavior=1/2 时间段内部！）
  4 = 松动 / 旧版5类模型未佩戴（非有效佩戴）
  5 = 未佩戴 / 摘下（非佩戴）

因此计算有效佩戴时长与分行为时长时必须注意两点：
1. 排掉未佩戴/松动（behavior IN (4, 5)）；
2. 对嵌套/重叠片段做区间求并（Interval Union），避免抓挠嵌套在活动段内导致佩戴时长重复累加；
   同时对端侧离散片段之间 <= max_bridge_gap_ms 且中间无 4/5 断开的静息空档做桥接（与业务库
   hiccpet_petos.pet_behavior_daily_stat 口径一致）。
"""

from __future__ import annotations

from dataclasses import dataclass

from modules.inference.labels import BehaviorLabel

#: 兼容旧测试与 SQL 查询的未佩戴编码常量
NOT_WEARING = int(BehaviorLabel.NOT_WORN)
OFF_COLLAR = 5
NON_WORN_CODES = (NOT_WEARING, OFF_COLLAR)


def wear_ms_sql(b_tbl: str) -> str:
    """兼容单测的当日有效佩戴毫秒 SQL（排除 behavior=4 与 behavior=5）。"""
    return f"""
        SELECT COALESCE(SUM(ts_end - ts_start), 0) AS wore_ms
        FROM   {b_tbl}
        WHERE  ts_start >= :day_start
          AND  ts_start  < :day_end
          AND  behavior <> :not_worn
          AND  behavior <> {OFF_COLLAR}
    """


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠或首尾相接的时间区间 [(start_ms, end_ms), ...]。"""
    valid = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(
    base: list[tuple[int, int]],
    cut: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """从 base 区间列表中扣除 cut 重叠部分，保证 sleep + move + scratch 互斥不重算。"""
    base_m = merge_intervals(base)
    cut_m = merge_intervals(cut)
    if not base_m or not cut_m:
        return base_m
    out: list[tuple[int, int]] = []
    ci = 0
    nc = len(cut_m)
    for bs, be in base_m:
        cur = bs
        while ci < nc and cut_m[ci][1] <= cur:
            ci += 1
        j = ci
        while j < nc and cut_m[j][0] < be:
            cs, ce = cut_m[j]
            if cs > cur:
                out.append((cur, min(be, cs)))
            cur = max(cur, ce)
            if cur >= be:
                break
            j += 1
        if cur < be:
            out.append((cur, be))
    return out


def sum_intervals(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals if e > s)


def _has_overlap(intervals_sorted: list[tuple[int, int]], gap_s: int, gap_e: int) -> bool:
    for s, e in intervals_sorted:
        if e <= gap_s:
            continue
        if s >= gap_e:
            return False
        return True
    return False


@dataclass
class DayBehaviorIntervalStats:
    wear_ms: int
    sleep_ms: int
    move_ms: int
    scratch_ms: int
    loose_ms: int
    off_ms: int
    scratch_count: int
    scratch_max_ms: int
    scratch_avg_ms: int
    worn_intervals: list[tuple[int, int]]
    sleep_intervals: list[tuple[int, int]]
    scratch_events: list[tuple[int, int, float]]


def summarize_day_behavior_intervals(
    events: list[tuple[int, int, int, float]],
    day_start_ms: int,
    day_end_ms: int,
    max_bridge_gap_ms: int = 90 * 60_000,
) -> DayBehaviorIntervalStats:
    """对当天 [day_start_ms, day_end_ms) 内的端侧行为事件做去重求并与空档桥接汇总。"""
    raw_worn: list[tuple[int, int]] = []
    raw_sleep: list[tuple[int, int]] = []
    raw_move: list[tuple[int, int]] = []
    raw_scratch: list[tuple[int, int]] = []
    raw_loose: list[tuple[int, int]] = []
    raw_off: list[tuple[int, int]] = []
    scratch_events: list[tuple[int, int, float]] = []

    for ts_s, ts_e, bcode, conf in events:
        s_raw, e_raw = int(ts_s), int(ts_e)
        b = int(bcode)
        c = float(conf if conf is not None else 0.7)

        # 抓挠事件次数按起点落在当日 [day_start_ms, day_end_ms) 统计
        if b == int(BehaviorLabel.SCRATCH) and day_start_ms <= s_raw < day_end_ms and e_raw > s_raw:
            scratch_events.append((s_raw, min(e_raw, day_end_ms), c))

        cs = max(day_start_ms, s_raw)
        ce = min(day_end_ms, e_raw)
        if ce <= cs:
            continue

        if b == NOT_WEARING:
            raw_loose.append((cs, ce))
        elif b == OFF_COLLAR:
            raw_off.append((cs, ce))
        else:
            raw_worn.append((cs, ce))
            if b == int(BehaviorLabel.SLEEP):
                raw_sleep.append((cs, ce))
            elif b == int(BehaviorLabel.MOVEMENT):
                raw_move.append((cs, ce))
            elif b == int(BehaviorLabel.SCRATCH):
                raw_scratch.append((cs, ce))

    scratch_Events_sorted = sorted(scratch_events, key=lambda x: x[0])
    scratch_m = merge_intervals(raw_scratch)
    sleep_m = subtract_intervals(raw_sleep, scratch_m)
    move_m = subtract_intervals(subtract_intervals(raw_move, scratch_m), sleep_m)
    loose_m = merge_intervals(raw_loose)
    off_m = merge_intervals(raw_off)
    non_worn_m = merge_intervals(loose_m + off_m)

    # 先对佩戴片段求并并扣除显式松动/未佩戴重叠，再桥接 <= max_bridge_gap_ms 且无 4/5 断开的空档
    worn_union = subtract_intervals(raw_worn, non_worn_m)
    if worn_union and max_bridge_gap_ms > 0:
        bridged: list[tuple[int, int]] = [worn_union[0]]
        for s, e in worn_union[1:]:
            ps, pe = bridged[-1]
            gap = s - pe
            if 0 < gap <= max_bridge_gap_ms and not _has_overlap(non_worn_m, pe, s):
                bridged[-1] = (ps, e)
            else:
                bridged.append((s, e))
        worn_final = bridged
    else:
        worn_final = worn_union

    sc_cnt = len(scratch_Events_sorted)
    sc_durs = [e - s for s, e, _ in scratch_Events_sorted]
    sc_sum_raw = sum(sc_durs)
    sc_max = max(sc_durs, default=0)
    sc_avg = int(sc_sum_raw / sc_cnt) if sc_cnt > 0 else 0

    return DayBehaviorIntervalStats(
        wear_ms=sum_intervals(worn_final),
        sleep_ms=sum_intervals(sleep_m),
        move_ms=sum_intervals(move_m),
        scratch_ms=sum_intervals(scratch_m),
        loose_ms=sum_intervals(loose_m),
        off_ms=sum_intervals(off_m),
        scratch_count=sc_cnt,
        scratch_max_ms=sc_max,
        scratch_avg_ms=sc_avg,
        worn_intervals=worn_final,
        sleep_intervals=merge_intervals(raw_sleep),
        scratch_events=scratch_Events_sorted,
    )
