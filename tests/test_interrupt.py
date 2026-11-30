"""Stopping a run, by Ctrl+C or a plain kill, must not leave model servers behind."""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A run in miniature: the real signal handling around a child "server" in the real Servers context.
SCRIPT = """
import sys, time
from rag_eval.__main__ import Servers
from rag_eval.server import start_server, stop_cleanly_on_signals

class Settings:
    gpu_idle_limit_mib = 10**9

class Config:
    settings = Settings()

import rag_eval.__main__ as main
main.gpu_memory_mib = lambda: 0
stop_cleanly_on_signals()
with Servers(Config(), None, None) as servers:
    child = start_server(["sleep", "60"])
    servers.running.append(child)
    print(child.pid, flush=True)
    time.sleep(60)
"""


def alive(pid: int) -> bool:
    status = Path(f"/proc/{pid}/status")
    return status.exists() and "State:\\tZ" not in status.read_text()


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_servers_stop_with_the_run(sent):
    run = subprocess.Popen([sys.executable, "-c", SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    child = int(run.stdout.readline())
    try:
        assert alive(child)
        time.sleep(0.3)
        run.send_signal(sent)
        assert run.wait(timeout=20) != 0
        assert not alive(child)
    finally:
        run.kill()
        if alive(child):
            subprocess.run(["kill", str(child)], check=False)
