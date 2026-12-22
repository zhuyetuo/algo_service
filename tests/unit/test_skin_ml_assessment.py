"""最新纯项圈皮肤评估算法与端侧行为模式单元测试。"""
from __future__ import annotations

import os
import sys
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.assessment.queries import summarize_day_behavior_intervals
from modules.assessment.skin_ml import (
    FEATURE_KEYS_16,
    HistoricalDayPoint,
    compute_personal_baseline_rate,
    evaluate_daily_skin,
    load_skin_ensemble,
    predict_skin_proba_single,
)

MIN = 60_000
HOUR = 3_600_000
DAY = 86_400_000
DAY0 = 1797724800000  # 2026-12-20 00:00:00 UTC


class TestIntervalDeduplicationAndBridging:
    def test_nested_scratch_inside_movement_not_double_counted(self):
        """端侧上报中抓挠(3)嵌套在运动(1)片段内部时，佩戴时长不得重复累加。"""
        evs = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.92),                     # 8h 睡眠
            (DAY0 + 8 * HOUR, DAY0 + 14 * HOUR, 1, 0.90),         # 6h 运动
            (DAY0 + 9 * HOUR, DAY0 + 9 * HOUR + 30_000, 3, 0.94), # 嵌套 30s 抓挠
            (DAY0 + 10 * HOUR, DAY0 + 10 * HOUR + 30_000, 3, 0.91),
        ]
        st = summarize_day_behavior_intervals(evs, DAY0, DAY0 + DAY)
        assert st.wear_ms == 14 * HOUR
        assert st.scratch_count == 2
        assert st.scratch_ms == 60_000
        # 运动区间已扣除嵌套的 60s 抓挠，保证 sleep + move + scratch == wear
        assert st.sleep_ms + st.move_ms + st.scratch_ms == st.wear_ms

    def test_gap_bridging_respects_off_collar_and_loose(self):
        """离散佩戴片段间 <=90min 空档自动桥接，但若中间出现松动(4)或摘下(5)则必须断开。"""
        evs_bridged = [
            (DAY0, DAY0 + 2 * HOUR, 2, 0.9),
            (DAY0 + 3 * HOUR, DAY0 + 5 * HOUR, 1, 0.9),  # 间隔 60min <= 90min -> 桥接为 5h
        ]
        st1 = summarize_day_behavior_intervals(evs_bridged, DAY0, DAY0 + DAY, max_bridge_gap_ms=90 * MIN)
        assert st1.wear_ms == 5 * HOUR

        evs_broken = evs_bridged + [
            (DAY0 + 2 * HOUR + 10 * MIN, DAY0 + 2 * HOUR + 50 * MIN, 5, 0.95),  # 中间摘下项圈(behavior=5)
        ]
        st2 = summarize_day_behavior_intervals(evs_broken, DAY0, DAY0 + DAY, max_bridge_gap_ms=90 * MIN)
        assert st2.wear_ms == 4 * HOUR
        assert st2.off_ms == 40 * MIN


class TestSkinEnsembleAndDailyEvaluation:
    def test_ensemble_bundle_16_and_19_variants(self):
        bundle = load_skin_ensemble()
        assert "16feat" in bundle["models"]
        assert "19feat" in bundle["models"]

        f16 = {k: 0.2 for k in FEATURE_KEYS_16}
        p16, ver16 = predict_skin_proba_single(f16, bundle)
        assert p16.shape == (3,)
        assert np.isclose(p16.sum(), 1.0, atol=1e-6)
        assert ver16.endswith(":16feat")

        f19 = dict(f16, m2_acc=0.35, m30_acc=0.18, m60_acc=0.12)
        p19, ver19 = predict_skin_proba_single(f19, bundle)
        assert p19.shape == (3,)
        assert np.isclose(p19.sum(), 1.0, atol=1e-6)
        assert ver19.endswith(":19feat")

    def test_red_wear_gate_skips_without_false_alarm(self):
        """<4h 红灯佩戴应跳过评估、不误报，并保留上一有效天的连续异常计数。"""
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - (i + 1) * DAY, wear_minutes=960, scratch_count=8, consec_abnormal=(2 if i == 0 else 0))
            for i in range(5)
        ]
        evs = [
            (DAY0, DAY0 + 2 * HOUR, 1, 0.9),
            (DAY0 + 10 * MIN, DAY0 + 10 * MIN + 25_000, 3, 0.95),
            (DAY0 + 20 * MIN, DAY0 + 20 * MIN + 25_000, 3, 0.95),
        ]
        res = evaluate_daily_skin(evs, DAY0, "UTC", history=hist)
        assert res.quality_tier == "red"
        assert res.data_quality == 1
        assert res.is_abnormal is False
        assert res.alert_level == 0
        assert res.consec_abnormal == 2

    def test_healthy_green_day_vs_severe_flare_day(self):
        """满基线后：低频健康日判 S0，高频簇发+深夜打断睡眠狂挠日判 S2。"""
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - (10 - i) * DAY, wear_minutes=1080, scratch_count=8)
            for i in range(10)
        ]
        # 1) 健康天：18h 佩戴，仅 4 次短抓挠
        evs_ok = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.95),
            (DAY0 + 8 * HOUR, DAY0 + 18 * HOUR, 1, 0.92),
        ] + [
            (DAY0 + (9 + i * 2) * HOUR, DAY0 + (9 + i * 2) * HOUR + 6_000, 3, 0.85)
            for i in range(4)
        ]
        res_ok = evaluate_daily_skin(evs_ok, DAY0, "UTC", history=hist)
        assert res_ok.quality_tier == "green"
        assert res_ok.skin_tier == "S0"
        assert res_ok.c_level == "C0"
        assert res_ok.alert_level == 0
        assert res_ok.behavior_c_score < 30.0

        # 2) 重度发作天：18h 佩戴，48 次抓挠（含凌晨深睡打断与 >30s 长抓挠簇发）
        evs_flare = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.95),
            (DAY0 + 8 * HOUR, DAY0 + 18 * HOUR, 1, 0.92),
        ]
        for i in range(48):
            s = DAY0 + 1 * HOUR + i * (8 * MIN)
            evs_flare.append((s, s + 28_000, 3, 0.94))
        res_flare = evaluate_daily_skin(evs_flare, DAY0, "UTC", history=hist)
        assert res_flare.skin_tier == "S2"
        assert res_flare.c_level == "C2"
        assert res_flare.is_abnormal is True
        assert res_flare.alert_level >= 2
        assert res_flare.behavior_c_score >= 50.0
        assert res_flare.deep_night_count > 0
        assert res_flare.rest_interrupt_count > 0

    def test_collar_adaptation_spike_stripping_and_yellow_non_pollution(self):
        """前 2 天新戴项圈高抓挠在满 5 绿灯天后自动从基线剥离，且黄灯半天不计入基线。"""
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - 6 * DAY, wear_minutes=960, scratch_count=40),  # Day 1 适应期高尖峰 (2.5/h)
            HistoricalDayPoint(stat_date_ts=DAY0 - 5 * DAY, wear_minutes=960, scratch_count=36),  # Day 2 适应期高尖峰 (2.25/h)
            HistoricalDayPoint(stat_date_ts=DAY0 - 4 * DAY, wear_minutes=960, scratch_count=8),   # 稳态 0.5/h
            HistoricalDayPoint(stat_date_ts=DAY0 - 3 * DAY, wear_minutes=960, scratch_count=8),   # 稳态 0.5/h
            HistoricalDayPoint(stat_date_ts=DAY0 - 2 * DAY, wear_minutes=960, scratch_count=8),   # 稳态 0.5/h
            HistoricalDayPoint(stat_date_ts=DAY0 - 1 * DAY, wear_minutes=360, scratch_count=30, data_quality=2),  # 黄灯狂挠不污染基线
        ]
        base_rate, n_g30, total_green = compute_personal_baseline_rate(hist, DAY0, "green", 0.5)
        assert total_green == 6
        assert n_g30 == 4  # 前2天尖峰被剥离，剩余 4 个稳态绿灯天
        assert base_rate < 0.65


class TestShieldedInferenceAndStatelessAssessmentEndpoints:
    def test_inference_shielded_and_stateless_eval_ok(self):
        with patch("main.init_db", new_callable=AsyncMock), \
             patch("main.close_db", new_callable=AsyncMock), \
             patch("main.start_scheduler"), \
             patch("main.stop_scheduler"):
            import main
            from fastapi.testclient import TestClient
            with TestClient(main.app) as client:
                st = client.get("/api/v1/inference/status")
                assert st.status_code == 200
                assert st.json()["server_behavior_inference_enabled"] is False

                pred = client.post("/api/v1/inference/predict", json={
                    "device_sn": "TEST",
                    "samples": [
                        {"ts_ms": DAY0 + i * 40, "ax": 0.0, "ay": 0.0, "az": 9.8, "gx": 0.0, "gy": 0.0, "gz": 0.0}
                        for i in range(60)
                    ],
                })
                assert pred.status_code == 503

                ev_resp = client.post("/api/v1/assessment/evaluate-events", json={
                    "stat_date_ts": DAY0,
                    "user_timezone": "UTC",
                    "events": [
                        {"ts_start": DAY0, "ts_end": DAY0 + 8 * HOUR, "behavior": 2, "confidence": 0.95},
                        {"ts_start": DAY0 + 8 * HOUR, "ts_end": DAY0 + 16 * HOUR, "behavior": 1, "confidence": 0.90},
                        {"ts_start": DAY0 + 10 * HOUR, "ts_end": DAY0 + 10 * HOUR + 12000, "behavior": 3, "confidence": 0.92},
                    ],
                    "history": [
                        {"stat_date_ts": DAY0 - (i + 1) * DAY, "wear_minutes": 960, "scratch_count": 6}
                        for i in range(7)
                    ],
                })
                assert ev_resp.status_code == 200
                body = ev_resp.json()
                assert body["skin_tier"] == "S0"
                assert body["quality_tier"] == "green"
                assert body["wear_minutes"] == 960
                assert "16feat" in body["model_version"]
