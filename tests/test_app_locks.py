import unittest
from tempfile import TemporaryDirectory
from pathlib import Path


class AppLocksTests(unittest.TestCase):
    def test_acquire_multiple_locks_and_release(self):
        from app_locks import acquire_lock_files

        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "dictation.lock", Path(tmp) / "live.lock"]
            lock = acquire_lock_files(paths)
            lock.release()

            reacquired = acquire_lock_files(paths)
            reacquired.release()

    def test_releases_prior_locks_when_later_lock_is_busy(self):
        from app_locks import AppLockError, acquire_lock_files

        with TemporaryDirectory() as tmp:
            first_path = Path(tmp) / "first.lock"
            second_path = Path(tmp) / "second.lock"
            busy = acquire_lock_files([second_path])

            with self.assertRaises(AppLockError):
                acquire_lock_files([first_path, second_path])

            first_only = acquire_lock_files([first_path])
            first_only.release()
            busy.release()


if __name__ == "__main__":
    unittest.main()
