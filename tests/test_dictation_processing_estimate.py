import time
import unittest

from dictation_processing_estimate import (
    DICTATION_REWARM_EXTRA_DEFAULT_SECONDS,
    DICTATION_SERVER_START_EXTRA_SECONDS,
    estimated_dictation_processing_seconds,
    estimated_dictation_rewarm_extra_seconds,
    updated_dictation_rewarm_extra_seconds,
    wall_times_are_different_local_days,
)


class DictationProcessingEstimateTests(unittest.TestCase):
    def test_full_model_keeps_base_processing_estimate(self):
        estimate = estimated_dictation_processing_seconds(
            model_key="large-v3",
            base_seconds=3.0,
        )

        self.assertEqual(estimate, 3.0)

    def test_turbo_model_scales_processing_estimate_down(self):
        estimate = estimated_dictation_processing_seconds(
            model_key="turbo",
            base_seconds=3.0,
        )

        self.assertAlmostEqual(estimate, 1.26)

    def test_turbo_model_keeps_short_estimate_readable(self):
        estimate = estimated_dictation_processing_seconds(
            model_key="turbo",
            base_seconds=0.5,
        )

        self.assertEqual(estimate, 1.0)

    def test_pending_warmup_counts_remaining_rewarm_time(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=False,
            warmup_started_at=10.0,
            now_monotonic=14.0,
            rewarm_extra_seconds=18.0,
        )

        self.assertEqual(estimate.reason, "warmup_pending")
        self.assertEqual(estimate.extra_seconds, 14.0)

    def test_next_day_after_asr_activity_adds_full_rewarm_extra(self):
        def localtime(value):
            day = 27 if value < 200 else 28
            yday = 208 if value < 200 else 209
            return time.struct_time((2026, 7, day, 0, 0, 0, 0, yday, -1))

        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=100.0,
            now_wall_time=200.0,
            rewarm_extra_seconds=18.0,
            localtime=localtime,
        )

        self.assertEqual(estimate.reason, "new_day_rewarm")
        self.assertEqual(estimate.extra_seconds, 18.0)

    def test_same_day_warm_activity_has_no_extra_time(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=100.0,
            now_wall_time=200.0,
            idle_threshold_seconds=500.0,
        )

        self.assertEqual(estimate.reason, "warm")
        self.assertEqual(estimate.extra_seconds, 0.0)

    def test_long_idle_ramps_rewarm_extra(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=0.0,
            now_wall_time=15.0,
            rewarm_extra_seconds=18.0,
            idle_threshold_seconds=10.0,
            idle_full_seconds=20.0,
        )

        self.assertEqual(estimate.reason, "idle_rewarm")
        self.assertEqual(estimate.extra_seconds, 9.0)

    def test_unhealthy_server_adds_startup_extra(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            server_healthy=False,
            rewarm_extra_seconds=18.0,
        )

        self.assertEqual(estimate.reason, "server_start+server_rewarm")
        self.assertEqual(
            estimate.extra_seconds,
            DICTATION_SERVER_START_EXTRA_SECONDS + 18.0,
        )

    def test_wall_time_day_comparison_uses_local_day(self):
        def localtime(value):
            day = 27 if value < 200 else 28
            yday = 208 if value < 200 else 209
            return time.struct_time((2026, 7, day, 0, 0, 0, 0, yday, -1))

        self.assertTrue(
            wall_times_are_different_local_days(100.0, 200.0, localtime=localtime)
        )

    def test_rewarm_estimate_learns_observed_overhead(self):
        updated = updated_dictation_rewarm_extra_seconds(
            DICTATION_REWARM_EXTRA_DEFAULT_SECONDS,
            expected_without_rewarm_seconds=6.0,
            actual_processing_seconds=23.0,
        )

        self.assertLess(updated, DICTATION_REWARM_EXTRA_DEFAULT_SECONDS)
        self.assertGreater(updated, 16.0)


if __name__ == "__main__":
    unittest.main()
