import threading
import unittest
from unittest.mock import Mock, patch

from dictation_queue_status import (
    FIRST_STATUS_CHECK_SECONDS,
    QUEUED_STATUS_POLL_SECONDS,
    SECOND_ATTEMPT_FIRST_STATUS_CHECK_SECONDS,
    UNKNOWN_STATUS_POLL_SECONDS,
    monitor_request_queue,
    start_request_queue_monitor,
)


class DictationQueueStatusTests(unittest.TestCase):
    def test_fast_request_never_queries_status(self):
        stop = threading.Event()
        stop.set()
        get_status = Mock()
        monitor_request_queue(
            "fast", stop, Mock(), Mock(), get_status=get_status,
        )
        get_status.assert_not_called()

    def test_queued_request_announces_once_and_resumes_on_running(self):
        events = []
        get_status = Mock(side_effect=["unknown", "queued", "queued", "running"])
        monitor_request_queue(
            "slow", threading.Event(),
            lambda: events.append("queued"), lambda: events.append("running"),
            first_check_seconds=0, unknown_poll_seconds=0, poll_seconds=0,
            get_status=get_status,
        )
        self.assertEqual(events, ["queued", "running"])
        self.assertEqual(get_status.call_count, 4)

    def test_unqueued_request_announces_running_without_queuing(self):
        events = []
        get_status = Mock(side_effect=["unknown", "running"])
        monitor_request_queue(
            "ready", threading.Event(),
            lambda: events.append("queued"), lambda: events.append("running"),
            first_check_seconds=0, unknown_poll_seconds=0, get_status=get_status,
        )
        self.assertEqual(events, ["running"])

    def test_first_check_and_unknown_status_do_not_wait_for_one_second(self):
        stop = Mock()
        stop.wait.return_value = False
        stop.is_set.return_value = False
        get_status = Mock(side_effect=["unknown", "queued", "running"])
        monitor_request_queue("slow", stop, Mock(), Mock(), get_status=get_status)
        self.assertEqual(
            [call.args[0] for call in stop.wait.call_args_list],
            [FIRST_STATUS_CHECK_SECONDS, UNKNOWN_STATUS_POLL_SECONDS,
             QUEUED_STATUS_POLL_SECONDS],
        )

    def test_unavailable_status_keeps_neutral_hud(self):
        events = []
        monitor_request_queue(
            "old-server", threading.Event(),
            lambda: events.append("queued"), lambda: events.append("running"),
            first_check_seconds=0, get_status=lambda _id: None,
        )
        self.assertEqual(events, [])

    def test_status_failure_after_queue_does_not_guess_processing(self):
        events = []
        get_status = Mock(side_effect=["queued", None])
        monitor_request_queue(
            "slow", threading.Event(),
            lambda: events.append("queued"), lambda: events.append("running"),
            first_check_seconds=0, poll_seconds=0, get_status=get_status,
        )
        self.assertEqual(events, ["queued"])

    def test_in_process_asr_does_not_start_queue_monitor(self):
        with patch.dict("os.environ", {"LWHIS_ASR_DISABLE_SERVER": "1"}), patch(
            "dictation_queue_status.threading.Thread"
        ) as thread:
            self.assertIsNone(start_request_queue_monitor(
                "local", on_queued=Mock(), on_running=Mock(),
            ))
        thread.assert_not_called()

    def test_second_attempt_can_delay_first_status_check_without_delaying_request(self):
        with patch("dictation_queue_status.threading.Thread") as thread:
            stop = start_request_queue_monitor(
                "retry", on_queued=Mock(), on_running=Mock(),
                first_check_seconds=SECOND_ATTEMPT_FIRST_STATUS_CHECK_SECONDS,
            )
        self.assertIsInstance(stop, threading.Event)
        self.assertEqual(
            thread.call_args.kwargs["kwargs"]["first_check_seconds"], 0.25,
        )
        thread.return_value.start.assert_called_once()
