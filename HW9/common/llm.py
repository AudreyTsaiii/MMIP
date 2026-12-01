"""LLM 後端（Google Gemini API）。

- 主 LLM：Gemini Flash（自動挑選帳號可用的最新 Flash 版本，可用 GEMINI_MODEL 指定）
- 第二個 LLM：Gemma（Google 開源模型，同一把 key 經 Gemini API 呼叫，可用 SECOND_MODEL 指定）
- 每次呼叫都記錄 延遲 / token 數，供實驗統計使用。
- 快取（作業二進階）由 common/cache.py 提供，這裡只在 use_cache=True 時查表。
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = re.split(r"\s+#", v, maxsplit=1)[0]
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

RPM = {"gemini": float(os.environ.get("GEMINI_RPM", "10") or 10), "gemma": 25.0}
_last = {"gemini": 0.0, "gemma": 0.0}


def _throttle(family: str):
    gap = 60.0 / RPM[family]
    wait = _last[family] + gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last[family] = time.time()


_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError("請在 .env 設定 GEMINI_API_KEY")
        _client = genai.Client()
    return _client


def _ver(name: str):
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", name)[:2]]
    return nums + [0] * (2 - len(nums))


_models_cache: list[str] | None = None


def list_models() -> list[str]:
    global _models_cache
    if _models_cache is None:
        _models_cache = [m.name.split("/")[-1] for m in client().models.list()]
    return _models_cache


def resolve(kind: str) -> str:
    """kind: main / second / image / tts / embed"""
    env = {"main": "GEMINI_MODEL", "second": "SECOND_MODEL", "image": "GEMINI_IMAGE_MODEL",
           "tts": "GEMINI_TTS_MODEL", "embed": "GEMINI_EMBED_MODEL"}[kind]
    if os.environ.get(env):
        return os.environ[env]
    names = list_models()
    if kind == "main":
        c = [n for n in names if "flash" in n and not re.search(r"lite|image|tts|live|audio|thinking|exp|preview|latest", n)]
        c = c or [n for n in names if "flash" in n and not re.search(r"image|tts|live|audio", n)]
        return max(c, key=_ver) if c else "gemini-2.5-flash"
    if kind == "second":
        c = [n for n in names if n.startswith("gemma") and n.endswith("-it")]
        # 取最新版本中參數最大的
        def key(n):
            size = re.search(r"(\d+)b", n)
            return _ver(n)[:1] + [float(size.group(1)) if size else 0]
        return max(c, key=key) if c else "gemma-3-27b-it"
    if kind == "image":
        c = [n for n in names if "image" in n and ("flash" in n or "gemini" in n) and "preview-image-generation" not in n]
        return max(c, key=_ver) if c else "gemini-2.5-flash-image"
    if kind == "tts":
        c = [n for n in names if "tts" in n and "flash" in n]
        return max(c, key=_ver) if c else "gemini-2.5-flash-preview-tts"
    if kind == "embed":
        return "gemini-embedding-001" if "gemini-embedding-001" in names else "text-embedding-004"
    raise ValueError(kind)


@dataclass
class CallLog:
    calls: int = 0
    cached: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    seconds: float = 0.0
    history: list = field(default_factory=list)

    def snapshot(self):
        return dict(calls=self.calls, cached=self.cached, in_tokens=self.in_tokens,
                    out_tokens=self.out_tokens, seconds=round(self.seconds, 2))


LOG = CallLog()


class LLM:
    """統一介面：generate(prompt, system, stop) -> str"""

    def __init__(self, which: str = "main", model: str | None = None, temperature: float = 0.0):
        self.model = model or resolve(which)
        self.family = "gemma" if self.model.startswith("gemma") else "gemini"
        self.temperature = temperature
        self.cache = None  # 由外部指定 common.cache.Cache

    def __repr__(self):
        return f"LLM({self.model})"

    def generate(self, prompt: str, system: str | None = None, stop: list[str] | None = None,
                 parts: list | None = None, max_tokens: int = 2048) -> str:
        from google.genai import types
        key = None
        if self.cache is not None:
            key = self.cache.key("llm", self.model, system, prompt, stop, self.temperature)
            hit = self.cache.get(key)
            if hit is not None:
                LOG.cached += 1
                return hit
        contents = prompt
        cfg = dict(temperature=self.temperature, max_output_tokens=max_tokens)
        if stop:
            cfg["stop_sequences"] = stop
        if system:
            if self.family == "gemma":  # Gemma 不支援 system_instruction，改放在對話開頭
                contents = f"{system}\n\n{prompt}"
            else:
                cfg["system_instruction"] = system
        if self.family == "gemini" and re.search(r"2\.5|[3-9]\.\d|-[3-9]-", self.model):
            # 關閉 thinking，讓 ReAct 的推理完整寫在 Thought 欄位裡（也較省 token）
            try:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass
        if parts:
            contents = [*parts, contents]
        for attempt in range(6):
            _throttle(self.family)
            t0 = time.time()
            try:
                try:
                    resp = client().models.generate_content(model=self.model, contents=contents,
                                                            config=types.GenerateContentConfig(**cfg))
                except Exception as e:  # 部分模型不允許關閉 thinking
                    if "thinking" in str(e).lower() and "thinking_config" in cfg:
                        cfg.pop("thinking_config")
                        resp = client().models.generate_content(model=self.model, contents=contents,
                                                                config=types.GenerateContentConfig(**cfg))
                    else:
                        raise
            except Exception as e:
                msg = str(e)
                if re.search(r"429|503|500|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded", msg) and attempt < 5:
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    time.sleep(float(m.group(1)) + 1 if m else 10 * (attempt + 1))
                    continue
                raise
            dt = time.time() - t0
            text = resp.text or ""
            u = getattr(resp, "usage_metadata", None)
            LOG.calls += 1
            LOG.seconds += dt
            if u:
                LOG.in_tokens += u.prompt_token_count or 0
                LOG.out_tokens += u.candidates_token_count or 0
            LOG.history.append(dict(model=self.model, seconds=round(dt, 2),
                                    in_tokens=getattr(u, "prompt_token_count", None),
                                    out_tokens=getattr(u, "candidates_token_count", None)))
            if key is not None:
                self.cache.put(key, text)
            return text
        raise RuntimeError("LLM 重試失敗")
