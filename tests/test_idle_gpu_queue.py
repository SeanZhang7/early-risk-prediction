"""Synthetic GPU polling checks. No devices, subprocesses or training are needed."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))

import idle_gpu_queue as queue
from idle_gpu_queue import idle_devices, stable_devices


A = "GPU-aaaaaaaa-1111-2222-3333-444444444444"
B = "GPU-bbbbbbbb-1111-2222-3333-444444444444"
C = "GPU-cccccccc-1111-2222-3333-444444444444"


class IdleDeviceTests(unittest.TestCase):
    def test_limits_are_inclusive_and_independent(self):
        rows = f"{A}, 512, 5\n{B}, 513, 0\n{C}, 0, 6\n"
        self.assertEqual(idle_devices(rows, ""), {A})
        self.assertEqual(idle_devices(f"{A}, 0, 0\n{B}, 42, 2\n", ""), {A, B})

    def test_compute_process_blocks_only_its_uuid_even_when_utilization_is_zero(self):
        rows = f"{C}, 0, 0\n{A}, 5, 0\n{B}, 10, 0\n"
        busy = f"{B}, 10001\n{C}, 10002\n{B}, 10003\n"
        self.assertEqual(idle_devices(rows, busy), {A})
        self.assertEqual(idle_devices(rows, busy + f"{A}, 10004\n"), set())

    def assert_closed(self, rows, busy="", allowed=frozenset()):
        """A bad reading may reject the poll or exclude unverified cards."""
        try:
            devices = idle_devices(rows, busy)
        except ValueError:
            return
        self.assertLessEqual(devices, allowed)

    def test_malformed_gpu_rows_never_make_that_card_available(self):
        self.assert_closed("")
        for bad in (f"{A}, [N/A], 0", f"{A}, 1, [Not Supported]", f"{A}, 20",
                    f"{A}, 0, ", f"{A}, -1, 0", f"{A}, 0, -1", ", 0, 0"):
            with self.subTest(row=bad):
                self.assert_closed(f"{B}, 0, 0\n{bad}\n", allowed={B})

    def test_bad_process_records_do_not_imply_an_idle_gpu(self):
        rows = f"{A}, 5, 0\n{B}, 0, 0\n"
        for bad in (f"{A}, [N/A]", f"{A}, ", f"{A}"):
            with self.subTest(row=bad):
                self.assert_closed(rows, f"{B}, 10001\n{bad}\n")
        # Without a UUID the occupied card cannot be identified.
        self.assert_closed(rows, ", 10001\n")

    def test_stability_requires_three_consecutive_observations_of_the_same_card(self):
        samples = [{A, B}, {A, C}, {A, B, C}, {B, C}, {B, C}, set(), {B}, {B}, {B}]
        expected = [set(), set(), set(), {A}, {C}, {B, C}, set(), set(), set(), {B}]
        for stop, wanted in enumerate(expected):
            with self.subTest(polls=stop):
                self.assertEqual(stable_devices(samples[:stop]), wanted)

    def test_rotating_availability_is_not_three_idle_polls_for_any_card(self):
        self.assertEqual(stable_devices([{A, B}, {B, C}, {C, A}]), set())


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(queue, "QUEUE", self.root))
        self.enterContext(patch.object(queue.time, "sleep"))
        self.snap = self.enterContext(patch.object(queue, "snapshot", return_value=("sample", {A})))

    def state(self):
        return json.loads((self.root / "status.json").read_text())["state"]

    def test_retry_same_stage_and_finish_once(self):
        with patch.object(queue, "execute", side_effect=[queue.YIELD, 0, 0, 0, 0]) as run:
            queue.run()
            queue.run()
        self.assertEqual([(c.args[0], c.args[2]) for c in run.call_args_list],
                         [("ablation", A), ("ablation", A), ("ablation_summary", None),
                          ("shuffle", A), ("shuffle_summary", None)])
        self.assertEqual(self.snap.call_count, 9)
        self.assertEqual(self.state(), "finished")

    def test_error_resets_consecutive_observations(self):
        ok = ("sample", {A})
        self.snap.side_effect = [ok, ok, ValueError("missing"), ok, ok, ok]
        self.assertEqual(queue.wait_for_gpu("ablation"), A)
        self.assertEqual(self.snap.call_count, 6)

    def test_stop_and_resume_skip_completed_stage(self):
        with patch.object(queue, "execute", side_effect=[0, 1]) as run:
            with self.assertRaises(RuntimeError):
                queue.run()
        self.assertEqual(self.state(), "failed")
        stop = self.root / "STOP"
        stop.touch()
        with patch.object(queue, "execute", return_value=0) as run:
            queue.run()
            run.assert_not_called()
            self.assertEqual(self.state(), "stopped")
            stop.unlink()
            queue.run()
        self.assertEqual([c.args[0] for c in run.call_args_list],
                         ["ablation_summary", "shuffle", "shuffle_summary"])

    def test_visible_competitor_only_terminates_our_worker(self):
        with patch.object(queue.subprocess, "Popen") as popen, \
                patch.object(queue, "processes", return_value=f"{A}, 12\n{A}, 13"), \
                (self.root / "lock").open("a") as lock:
            child = popen.return_value.__enter__.return_value
            child.pid = 12
            child.wait.side_effect = [subprocess.TimeoutExpired("test", 30), 0]
            child.poll.return_value = None
            self.assertEqual(queue.execute("ablation", queue.STAGES[0][2], A, lock), queue.YIELD)
            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], A)
            self.assertEqual(env["ERISK_QUEUE_GPU"], A)
            child.terminate.assert_called_once_with()

    def test_recheck_on_timeout_and_hidden_memory(self):
        fake = MagicMock()
        with patch.dict(sys.modules, {"torch": fake}), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=A), \
                patch.object(queue, "processes", return_value=""):
            fake.cuda.is_initialized.return_value = False
            self.snap.side_effect = subprocess.TimeoutExpired("nvidia-smi", 12)
            with self.assertRaises(SystemExit) as raised:
                queue.check_before_fit(A)
            self.assertEqual(raised.exception.code, queue.YIELD)
            fake.cuda.is_initialized.return_value = True
            fake.cuda.mem_get_info.return_value = (8 * 1024**3, 24 * 1024**3)
            fake.cuda.memory_reserved.return_value = 0
            with self.assertRaises(SystemExit) as raised:
                queue.check_before_fit(A)
            self.assertEqual(raised.exception.code, queue.YIELD)
            fake.cuda.memory_reserved.return_value = 15 * 1024**3
            queue.check_before_fit(A)

    def test_submit_sanitizes_environment(self):
        with patch.dict(os.environ, TEST_SECRET="example"), patch.object(queue.subprocess, "run") as at:
            queue.enqueue()
        self.assertEqual(at.call_args.args[0], ["at", "-M", "now"])
        self.assertNotIn("TEST_SECRET", at.call_args.kwargs["env"])
        self.assertIn("idle_gpu_queue.py run", at.call_args.kwargs["input"])


if __name__ == "__main__":
    unittest.main()
