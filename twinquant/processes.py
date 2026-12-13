"""Owned subprocess cleanup shared by independent workflow launchers."""

from contextlib import contextmanager
import os
from pathlib import Path
import signal
import time


@contextmanager
def interrupt_on_terminate():
    """SIGTERM must stop the owned worker group just like Ctrl-C."""
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise InterruptedError("Workflow received SIGTERM")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def stop_worker(process, grace_seconds=30):
    """Reap owned descendants even when torchrun gives them new sessions."""
    def identity(pid):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return int(fields[1]), fields[19], fields[0]
        except (FileNotFoundError, ProcessLookupError):
            return None

    records = {}
    for path in Path("/proc").iterdir():
        if path.name.isdecimal():
            value = identity(int(path.name))
            if value is not None:
                records[int(path.name)] = value
    owned = {process.pid}
    while True:
        children = {pid for pid, value in records.items() if value[0] in owned}
        if children <= owned:
            break
        owned.update(children)
    saved = {pid: records[pid][1] for pid in owned if pid in records}

    def alive():
        return [pid for pid, start in saved.items()
                if (value := identity(pid)) is not None and value[1] == start and value[2] != "Z"]

    for pid in alive():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while alive() and time.monotonic() < deadline:
        process.poll()
        time.sleep(0.1)
    for pid in alive():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


