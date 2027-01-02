"""A crash or a stalled native call must not take down the verifier."""

from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any, TextIO

from ..errors import FibrinError


class Worker:
    def __init__(self, python: str, role: str, *args: str):
        self.role = role
        self.cmd = [python, "-I", str(Path(__file__).with_name("worker.py")), role, *args]
        self.proc: subprocess.Popen[str] | None = None
        self.replies: queue.Queue[str]
        self.thread: threading.Thread

    @staticmethod
    def _reader(pipe: TextIO, replies: queue.Queue[str]) -> None:
        try:
            for line in pipe:
                replies.put(line)
        finally:
            replies.put("")

    def _read(self, seconds: float) -> str:
        try:
            line = self.replies.get(timeout=seconds)
        except queue.Empty as exc:
            self.close()
            raise FibrinError(f"{self.role} timed out after {seconds:g}s") from exc
        if not line:
            code = self.proc.poll() if self.proc else None
            self.close()
            raise FibrinError(f"{self.role} worker terminated (exit {code})")
        return line.strip()

    def start(self) -> None:
        proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.proc = proc
        self.replies = queue.Queue()
        self.thread = threading.Thread(
            target=self._reader, args=(proc.stdout, self.replies), daemon=True
        )
        self.thread.start()
        if self._read(45) != "ready":
            self.close()
            raise FibrinError(f"unexpected output during {self.role} initialization")

    def request(self, **data: Any) -> Any:
        if self.proc is None:
            self.start()
        assert self.proc and self.proc.stdin
        try:
            self.proc.stdin.write(json.dumps(data, allow_nan=False) + "\n")
            self.proc.stdin.flush()
            reply = json.loads(self._read(10))
        except (OSError, ValueError) as exc:
            self.close()
            raise FibrinError(f"invalid {self.role} reply: {exc}") from exc
        if "error" in reply:
            raise FibrinError(f"{self.role} worker: {reply['error']}")
        return reply["data"]

    def close(self) -> None:
        proc = self.proc
        if not proc:
            return
        self.proc = None
        assert proc.stdin and proc.stdout
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self.thread.join(timeout=1)
        proc.stdout.close()
