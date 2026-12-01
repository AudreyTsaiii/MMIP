"""Function 註冊表：每個 Function 有名稱、用途說明、參數說明，ReAct 系統提示詞由這裡自動產生。"""
from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from common.llm import ROOT

WS = ROOT / "workspace"
WS.mkdir(exist_ok=True)


def ws_path(p: str) -> Path:
    """把參數中的檔名轉成 workspace 內的路徑（禁止跳出 workspace）。"""
    path = Path(p)
    if not path.is_absolute():
        path = WS / p
    path = path.resolve()
    if WS.resolve() not in path.parents and path != WS.resolve():
        raise ValueError(f"只能存取 workspace/ 內的檔案：{p}")
    return path


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(WS.resolve()))


@dataclass
class Tool:
    no: int
    name: str
    func: Callable
    purpose: str
    params: dict  # 參數名稱 -> 說明
    example: dict
    expensive: bool = False  # 是否值得快取
    kind: str = "function"

    def describe(self) -> str:
        ps = "; ".join(f"{k}: {v}" for k, v in self.params.items())
        return (f"{self.no}. {self.name} — {self.purpose}\n"
                f"   參數：{ps}\n   範例 Action Input：{json.dumps(self.example, ensure_ascii=False)}")

    def __call__(self, **kw):
        sig = inspect.signature(self.func)
        kw = {k: v for k, v in kw.items() if k in sig.parameters}
        return self.func(**kw)


@dataclass
class Registry:
    tools: dict = field(default_factory=dict)
    cache: object = None  # common.cache.Cache
    log: list = field(default_factory=list)

    def add(self, tool: Tool):
        self.tools[tool.name] = tool
        return self

    def describe(self) -> str:
        return "\n".join(t.describe() for t in sorted(self.tools.values(), key=lambda t: t.no))

    def call(self, name: str, args: dict) -> dict:
        if name not in self.tools:
            return {"error": f"沒有名為 {name} 的 Function，可用的有：{', '.join(self.tools)}"}
        tool = self.tools[name]
        t0 = time.time()
        key = None
        if self.cache is not None and tool.expensive:
            key = self.cache.tool_key(name, args)
            hit = self.cache.get(key)
            if hit is not None and _outputs_exist(hit):
                self.log.append(dict(tool=name, args=args, seconds=round(time.time() - t0, 3), cached=True,
                                     path=hit.get("path")))
                # 回傳與當初「完全相同」的結果（命中與否只記在 log）：
                # 若在 Observation 加上標記，下一步送給 LLM 的 prompt 就會不同，導致後續的 LLM 快取全部失效
                return hit
        try:
            out = tool(**args)
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        dt = time.time() - t0
        self.log.append(dict(tool=name, args=args, seconds=round(dt, 3), cached=False,
                             path=out.get("path") if isinstance(out, dict) else None))
        if key is not None and "error" not in out:
            self.cache.put(key, out)
        return out


def _outputs_exist(out: dict) -> bool:
    for k, v in out.items():
        if k in ("output", "path", "audio") and isinstance(v, str) and not ws_path(v).exists():
            return False
    return True


def build(level: int = 11, cache=None) -> Registry:
    """level=5：作業一的 5 個 Function；8：再加 3 個影像處理；11：再加 取得照片、TTS、STT。"""
    from tools import basic
    reg = Registry(cache=cache)
    for t in basic.TOOLS:
        reg.add(t)
    if level >= 8:
        from tools import image
        for t in image.TOOLS:
            reg.add(t)
    if level >= 11:
        from tools import media
        for t in media.TOOLS:
            reg.add(t)
    return reg
