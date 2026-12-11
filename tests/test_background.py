import os
import sys

from jarvis import background


def test_single_instance_and_log(tmp_path, monkeypatch):
    pid_file, log_file = tmp_path / "jarvis.pid", tmp_path / "jarvis.log"
    out, err = sys.stdout, sys.stderr
    try:
        assert background.enter_background(pid_file, log_file) is True
        print("hello log")
        assert pid_file.read_text() == str(os.getpid())
        # a different live process holding the lock blocks a second copy
        monkeypatch.setattr(background, "running_pid", lambda f: 1)
        assert background.enter_background(pid_file, log_file) is False
    finally:
        sys.stdout.flush()
        sys.stdout, sys.stderr = out, err
    assert "hello log" in log_file.read_text()


def test_stale_pid_file_is_ignored(tmp_path):
    pid_file = tmp_path / "jarvis.pid"
    pid_file.write_text("999999999")
    assert background.running_pid(pid_file) is None
    pid_file.write_text("not a pid")
    assert background.running_pid(pid_file) is None
