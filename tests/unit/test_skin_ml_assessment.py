"""最新纯项圈硬件行为 C 评分算法（C0 / C1 / C2）与端侧行为模式单元测试。"""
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
    evaluate_daily_c_score,
    load_skin_ensemble,
    predict_c_proba_single,
)

MIN = 60_000
HOUR = 3_600_000
DAY = 86_400_000
DAY0 = 1797724800000  # 2026-12-20 00:00:00 UTC


class TestIntervalDeduplicationAndBridging:
    def test_nested_scratch_inside_movement_not_double_counted(self):
        """端侧上报中抓挠(3)嵌套在运动(1)片段内部时，佩戴时长不得重复累加。"""
        evs = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.92),
            (DAY0 + 8 * HOUR, DAY0 + 14 * HOUR, 1, 0.90),
            (DAY0 + 9 * HOUR, DAY0 + 9 * HOUR + 30_000, 3, 0.94),
            (DAY0 + 10 * HOUR, DAY0 + 10 * HOUR + 30_000, 3, 0.91),
        ]
        st = summarize_day_behavior_intervals(evs, DAY0, DAY0 + DAY)
        assert st.wear_ms == 14 * HOUR
        assert st.scratch_count == 2
        assert st.scratch_ms == 60_000
        assert st.sleep_ms + st.move_ms + st.scratch_ms == st.wear_ms

    def test_gap_bridging_respects_off_collar_and_loose(self):
        evs_bridged = [
            (DAY0, DAY0 + 2 * HOUR, 2, 0.9),
            (DAY0 + 3 * HOUR, DAY0 + 5 * HOUR, 1, 0.9),
        ]
        st1 = summarize_day_behavior_intervals(evs_bridged, DAY0, DAY0 + DAY, max_bridge_gap_ms=90 * MIN)
        assert st1.wear_ms == 5 * HOUR

        evs_broken = evs_bridged + [
            (DAY0 + 2 * HOUR + 10 * MIN, DAY0 + 2 * HOUR + 50 * MIN, 5, 0.95),
        ]
        st2 = summarize_day_behavior_intervals(evs_broken, DAY0, DAY0 + DAY, max_bridge_gap_ms=90 * MIN)
        assert st2.wear_ms == 4 * HOUR
        assert st2.off_ms == 40 * MIN


class TestBehaviorCEnsembleAndEvaluation:
    def test_ensemble_bundle_16_and_19_variants(self):
        bundle = load_skin_ensemble()
        assert "16feat" in bundle["models"]
        assert "19feat" in bundle["models"]

        f16 = {k: 0.2 for k in FEATURE_KEYS_16}
        p16, ver16 = predict_c_proba_single(f16, bundle)
        assert p16.shape == (3,)
        assert np.isclose(p16.sum(), 1.0, atol=1e-6)
        assert ver16.endswith(":16feat")

        f19 = dict(f16, m2_acc=0.35, m30_acc=0.18, m60_acc=0.12)
        p19, ver19 = predict_c_proba_single(f19, bundle)
        assert p19.shape == (3,)
        assert np.isclose(p19.sum(), 1.0, atol=1e-6)
        assert ver19.endswith(":19feat")

    def test_red_wear_gate_skips_without_false_alarm(self):
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - (i + 1) * DAY, wear_minutes=960, scratch_count=8, consec_abnormal=(2 if i == 0 else 0))
            for i in range(5)
        ]
        evs = [
            (DAY0, DAY0 + 2 * HOUR, 1, 0.9),
            (DAY0 + 10 * MIN, DAY0 + 10 * MIN + 25_000, 3, 0.95),
            (DAY0 + 20 * MIN, DAY0 + 20 * MIN + 25_000, 3, 0.95),
        ]
        res = evaluate_daily_c_score(evs, DAY0, "UTC", history=hist)
        assert res.quality_tier == "red"
        assert res.data_quality == 1
        assert res.c_level == "C0"
        assert res.is_abnormal is False
        assert res.alert_level == 0
        assert res.consec_abnormal == 2
        assert "佩戴不足" in res.reason_brief
        assert "1. 评估结论" in res.reason_detail and "5. 判定依据" in res.reason_detail

    def test_healthy_green_day_c0_vs_severe_flare_day_c2(self):
        """满基线后：低频健康日输出 C0，高频簇发+深夜打断睡眠狂挠日输出 C2（不含任何 S 等级字段）。"""
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - (10 - i) * DAY, wear_minutes=1080, scratch_count=8)
            for i in range(10)
        ]
        evs_ok = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.95),
            (DAY0 + 8 * HOUR, DAY0 + 18 * HOUR, 1, 0.92),
        ] + [
            (DAY0 + (9 + i * 2) * HOUR, DAY0 + (9 + i * 2) * HOUR + 6_000, 3, 0.85)
            for i in range(4)
        ]
        res_ok = evaluate_daily_c_score(evs_ok, DAY0, "UTC", history=hist)
        assert res_ok.quality_tier == "green"
        assert res_ok.c_level == "C0"
        assert res_ok.c_idx == 0
        assert res_ok.alert_level == 0
        assert res_ok.c_value < 30.0
        assert not hasattr(res_ok, "skin_tier")
        assert res_ok.reason_brief.startswith("C0 ")
        assert "1. 评估结论" in res_ok.reason_detail and "3. 抓挠频次与时长" in res_ok.reason_detail

        evs_flare = [
            (DAY0, DAY0 + 8 * HOUR, 2, 0.95),
            (DAY0 + 8 * HOUR, DAY0 + 18 * HOUR, 1, 0.92),
        ]
        for i in range(48):
            s = DAY0 + 1 * HOUR + i * (8 * MIN)
            evs_flare.append((s, s + 28_000, 3, 0.94))
        res_flare = evaluate_daily_c_score(evs_flare, DAY0, "UTC", history=hist)
        assert res_flare.c_level == "C2"
        assert res_flare.c_idx == 2
        assert res_flare.is_abnormal is True
        assert res_flare.is_red_flag is True
        assert res_flare.alert_level >= 2
        assert res_flare.c_value >= 50.0
        assert res_flare.alert_reason.startswith("C2 ")
        assert res_flare.reason_brief.startswith("C2 ")
        assert "4. 簇发与睡眠影响" in res_flare.reason_detail and "5. 判定依据" in res_flare.reason_detail

    def test_collar_adaptation_spike_stripping_and_yellow_non_pollution(self):
        hist = [
            HistoricalDayPoint(stat_date_ts=DAY0 - 6 * DAY, wear_minutes=960, scratch_count=40),
            HistoricalDayPoint(stat_date_ts=DAY0 - 5 * DAY, wear_minutes=960, scratch_count=36),
            HistoricalDayPoint(stat_date_ts=DAY0 - 4 * DAY, wear_minutes=960, scratch_count=8),
            HistoricalDayPoint(stat_date_ts=DAY0 - 3 * DAY, wear_minutes=960, scratch_count=8),
            HistoricalDayPoint(stat_date_ts=DAY0 - 2 * DAY, wear_minutes=960, scratch_count=8),
            HistoricalDayPoint(stat_date_ts=DAY0 - 1 * DAY, wear_minutes=360, scratch_count=30, data_quality=2),
        ]
        base_rate, n_g30, total_green = compute_personal_baseline_rate(hist, DAY0, "green", 0.5)
        assert total_green == 6
        assert n_g30 == 4
        assert base_rate < 0.65


class TestShieldedInferenceAndStatelessCEndpoints:
    def test_inference_shielded_and_stateless_c_eval_ok(self):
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
                assert body["c_level"] == "C0"
                assert "skin_tier" not in body
                assert body["reason_brief"].startswith("C0 ")
                assert "5. 判定依据" in body["reason_detail"]
                assert body["quality_tier"] == "green"
                assert body["wear_minutes"] == 960
                assert "16feat" in body["model_version"]
