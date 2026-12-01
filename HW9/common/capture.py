"""把程式的 stdout 同步記錄下來（tee），之後原封不動地排成終端機截圖。"""
from __future__ import annotations

import io
import sys
from contextlib import contextmanager


class _Tee(io.TextIOBase):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, s):
        self.a.write(s)
        self.b.write(s)
        return len(s)

    def flush(self):
        self.a.flush()


@contextmanager
def capture(cmd: str | None = None):
    buf = io.StringIO()
    if cmd:
        buf.write(f"$ {cmd}\n")
    old = sys.stdout
    sys.stdout = _Tee(old, buf)
    try:
        yield buf
    finally:
        sys.stdout = old
