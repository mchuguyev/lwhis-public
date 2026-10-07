import unittest
from datetime import datetime

from dictation_processing_estimate import (
    DICTATION_REWARM_EXTRA_DEFAULT_SECONDS,
    DICTATION_SERVER_START_EXTRA_SECONDS,
    dictation_estimate_scale_for_model,
    dictation_processing_stats_to_settings,
    dictation_processing_stats_from_settings,
    estimated_dictation_processing_seconds,
    estimated_dictation_rewarm_extra_seconds,
    normalize_dictation_processing_stats,
    legacy_dictation_request_lower_bound,
    observed_dictation_processing_seconds,
    update_dictation_model_estimate_scale,
    updated_dictation_rewarm_extra_seconds,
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

    def test_missing_processing_stats_use_default_scale(self):
        self.assertEqual(dictation_estimate_scale_for_model({}, "turbo"), 1.0)

    def test_old_calibration_is_reset_once_but_historical_count_is_available(self):
        old = {"turbo": {"estimate_scale": 1.15, "sample_count": 2275},
               "large-v3": {"estimate_scale": 0.75, "sample_count": 13},
               "turbo:english_russian": {"estimate_scale": 0.8, "sample_count": 3}}
        self.assertEqual(dictation_processing_stats_from_settings(
            {"dictation_processing_stats": old}), {})
        self.assertEqual(legacy_dictation_request_lower_bound(old), 2275)
        settings = dictation_processing_stats_to_settings({})
        self.assertEqual(settings["dictation_processing_stats_version"], 2)
        self.assertEqual(dictation_processing_stats_from_settings(settings), {})

    def test_new_install_has_no_historical_request_count(self):
        self.assertEqual(legacy_dictation_request_lower_bound({}), 0)

    def test_current_calibration_survives_restart(self):
        stats = update_dictation_model_estimate_scale(
            {}, "turbo", language_mode="english", audio_duration_seconds=4.0,
            expected_seconds=2.0, elapsed_seconds=1.0,
        )
        settings = dictation_processing_stats_to_settings(stats)
        self.assertEqual(dictation_processing_stats_from_settings(settings), stats)

    def test_language_modes_start_independent_of_legacy_model_average(self):
        stats = {"turbo": {"estimate_scale": 1.15, "sample_count": 2273}}
        self.assertEqual(dictation_estimate_scale_for_model(stats, "turbo"), 1.15)
        self.assertEqual(dictation_estimate_scale_for_model(
            stats, "turbo", language_mode="english"), 1.0)
        self.assertEqual(dictation_estimate_scale_for_model(
            stats, "turbo", language_mode="english_russian"), 1.0)

    def test_language_mode_estimates_are_separate_and_follow_recent_samples(self):
        stats = {"turbo": {"estimate_scale": 1.15, "sample_count": 2273}}
        for language_mode, elapsed in (("english", 1.0), ("english_russian", 2.0)):
            stats = update_dictation_model_estimate_scale(
                stats, "turbo", language_mode=language_mode,
                audio_duration_seconds=4.0, expected_seconds=2.0,
                elapsed_seconds=elapsed,
            )
        self.assertAlmostEqual(dictation_estimate_scale_for_model(
            stats, "turbo", language_mode="english"), 0.75)
        self.assertAlmostEqual(dictation_estimate_scale_for_model(
            stats, "turbo", language_mode="english_russian"), 1.0)
        self.assertEqual(stats["turbo"]["sample_count"], 2273)

        for _ in range(30):
            stats = update_dictation_model_estimate_scale(
                stats, "turbo", language_mode="english",
                audio_duration_seconds=4.0, expected_seconds=2.0,
                elapsed_seconds=2.0,
            )
        self.assertGreater(dictation_estimate_scale_for_model(
            stats, "turbo", language_mode="english"), 0.95)
        self.assertLessEqual(stats["turbo:english"]["total_expected_seconds"], 24.0)
        self.assertEqual(stats["turbo:english_russian"]["sample_count"], 1)

    def test_observed_processing_uses_server_runtime_not_queue_or_paste(self):
        result = {"_server_timing": {
            "queue_wait_seconds": 8.0,
            "processing_seconds": 1.25,
        }}
        self.assertEqual(observed_dictation_processing_seconds(
            result, route="server", fallback_seconds=10.0), 1.25)
        self.assertIsNone(observed_dictation_processing_seconds(
            {}, route="server", fallback_seconds=10.0))
        self.assertIsNone(observed_dictation_processing_seconds(
            result, route="in_process_fallback", fallback_seconds=10.0))
        self.assertEqual(observed_dictation_processing_seconds(
            {}, route="in_process", fallback_seconds=1.5), 1.5)

    def test_processing_stats_use_expected_weighted_average(self):
        stats = {
            "turbo": {
                "estimate_scale": 0.5,
                "sample_count": 50,
                "total_audio_seconds": 1000.0,
                "total_expected_seconds": 500.0,
                "total_elapsed_seconds": 250.0,
            }
        }

        updated = update_dictation_model_estimate_scale(
            stats,
            "turbo",
            audio_duration_seconds=100.0,
            expected_seconds=100.0,
            elapsed_seconds=100.0,
        )

        self.assertAlmostEqual(updated["turbo"]["estimate_scale"], 350.0 / 600.0)
        self.assertEqual(updated["turbo"]["sample_count"], 51)
        self.assertEqual(updated["turbo"]["total_audio_seconds"], 1100.0)
        self.assertEqual(updated["turbo"]["total_expected_seconds"], 600.0)
        self.assertEqual(updated["turbo"]["total_elapsed_seconds"], 350.0)

    def test_longer_expected_samples_have_more_weight(self):
        stats = update_dictation_model_estimate_scale(
            {},
            "turbo",
            audio_duration_seconds=10.0,
            expected_seconds=5.0,
            elapsed_seconds=5.0,
        )

        updated = update_dictation_model_estimate_scale(
            stats,
            "turbo",
            audio_duration_seconds=100.0,
            expected_seconds=100.0,
            elapsed_seconds=20.0,
        )

        self.assertAlmostEqual(updated["turbo"]["estimate_scale"], 25.0 / 105.0)

    def test_processing_stats_ignore_tiny_or_invalid_samples(self):
        stats = {"turbo": {"estimate_scale": 0.5, "sample_count": 2}}

        self.assertEqual(
            update_dictation_model_estimate_scale(
                stats,
                "turbo",
                audio_duration_seconds=0.5,
                expected_seconds=5.0,
                elapsed_seconds=3.0,
            ),
            normalize_dictation_processing_stats(stats),
        )
        self.assertEqual(
            update_dictation_model_estimate_scale(
                stats,
                "turbo",
                audio_duration_seconds=5.0,
                expected_seconds=0.0,
                elapsed_seconds=3.0,
            ),
            normalize_dictation_processing_stats(stats),
        )

    def test_processing_stats_to_settings_uses_stable_key(self):
        payload = dictation_processing_stats_to_settings(
            {
                "turbo": {
                    "estimate_scale": 0.42,
                    "sample_count": 3,
                    "total_audio_seconds": 120.0,
                    "total_expected_seconds": 30.0,
                    "total_elapsed_seconds": 12.6,
                }
            }
        )

        self.assertEqual(
            payload["dictation_processing_stats"]["turbo"]["estimate_scale"],
            0.42,
        )
        self.assertEqual(
            payload["dictation_processing_stats"]["turbo"]["sample_count"],
            3,
        )

    def test_pending_warmup_counts_remaining_rewarm_time(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=False,
            warmup_started_at=10.0,
            now_monotonic=14.0,
            rewarm_extra_seconds=18.0,
        )

        self.assertEqual(estimate.reason, "warmup_pending")
        self.assertEqual(estimate.extra_seconds, 14.0)

    def test_crossing_midnight_without_long_idle_does_not_add_rewarm_time(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=datetime(2026, 7, 27, 23, 59).timestamp(),
            now_wall_time=datetime(2026, 7, 28, 0, 1).timestamp(),
            rewarm_extra_seconds=18.0,
        )

        self.assertEqual(estimate.reason, "warm")
        self.assertEqual(estimate.extra_seconds, 0.0)

    def test_same_day_warm_activity_has_no_extra_time(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=100.0,
            now_wall_time=200.0,
            idle_threshold_seconds=500.0,
        )

        self.assertEqual(estimate.reason, "warm")
        self.assertEqual(estimate.extra_seconds, 0.0)

    def test_idle_rewarm_uses_small_fixed_extra(self):
        estimate = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=0.0,
            now_wall_time=15.0,
            rewarm_extra_seconds=18.0,
            idle_threshold_seconds=10.0,
        )

        self.assertEqual(estimate.reason, "idle_rewarm")
        self.assertEqual(estimate.extra_seconds, 1.5)
        long_idle = estimated_dictation_rewarm_extra_seconds(
            model_loaded=True,
            last_asr_completed_wall_time=0.0,
            now_wall_time=24 * 60 * 60.0,
            rewarm_extra_seconds=18.0,
        )
        self.assertEqual(long_idle.extra_seconds, 1.5)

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
