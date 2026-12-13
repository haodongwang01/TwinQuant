"""Owned training workers cannot leave detached GPU process sessions behind."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from twinquant.processes import stop_worker


def test_stop_worker_reaps_detached_descendant(tmp_path):
    marker = tmp_path / "child.pid"
    child_code = (
        "import os,signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    parent_code = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}], start_new_session=True); "
        "time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
    child = None
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        child = int(marker.read_text())
        assert os.getsid(child) != os.getsid(process.pid)
        stop_worker(process, grace_seconds=0.1)
        assert process.poll() is not None
        deadline = time.monotonic() + 5
        path = Path(f"/proc/{child}/stat")
        while path.exists() and time.monotonic() < deadline:
            if path.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break
            time.sleep(0.01)
        assert not path.exists() or path.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    finally:
        for pid in (child, process.pid):
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        process.wait()
