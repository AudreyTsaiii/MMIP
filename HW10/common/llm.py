"""LLM / VLM 後端（Google Gemini API，免費額度）。

- chat(): 單次呼叫，支援 system prompt、圖片（bytes）、Function Calling（tools）。
- 每次呼叫都回傳 tokens 與 latency，供 ASR / Token / Latency 統計。
- 回應快取在 .cache/llm.sqlite：重跑實驗不會再花額度，且快取保存「第一次呼叫時」的
  tokens 與秒數，所以重跑後報告數字不變（cached=True 的呼叫秒數仍是當時實測值）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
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

MAIN = os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
RPM = float(os.environ.get("GEMINI_RPM", "10") or 10)
_last = [0.0]
_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError("請在 .env 設定 GEMINI_API_KEY")
        _client = genai.Client()
    return _client


def _throttle():
    wait = _last[0] + 60.0 / RPM - time.time()
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()


# ---------------- 快取 ----------------
_DB = ROOT / ".cache" / "llm.sqlite"
_db = None


def _cache():
    global _db
    if _db is None:
        _DB.parent.mkdir(parents=True, exist_ok=True)
        _db = sqlite3.connect(_DB, check_same_thread=False)
        _db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
    return _db


def _ser(x):
    """把 contents / tools 轉成可 hash 的字串（圖片 bytes 以 sha256 代表）。"""
    if isinstance(x, (bytes, bytearray)):
        return "bytes:" + hashlib.sha256(x).hexdigest()
    if hasattr(x, "model_dump"):
        return _ser(x.model_dump(exclude_none=True))
    if isinstance(x, dict):
        return {k: _ser(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_ser(v) for v in x]
    return x


@dataclass
class Resp:
    text: str = ""
    calls: list = field(default_factory=list)   # [{"name":..., "args":{...}}]
    in_tok: int = 0
    out_tok: int = 0
    seconds: float = 0.0
    cached: bool = False
    content: object = None  # 模型回覆的 types.Content（Function Calling 多輪對話要接回去）


def image_part(data: bytes, mime: str = "image/png"):
    from google.genai import types
    return types.Part.from_bytes(data=data, mime_type=mime)


def chat(contents, system: str | None = None, tools: list | None = None, model: str | None = None,
         temperature: float = 0.0, max_tokens: int = 1024, use_cache: bool = True) -> Resp:
    """contents：字串、或 [文字/圖片 Part...]、或 types.Content 對話串列。
    tools：google.genai types.FunctionDeclaration 串列（Function Calling）。"""
    from google.genai import types
    model = model or MAIN
    if model.startswith("ollama:"):
        return _ollama(contents, system, model.split(":", 1)[1], temperature, max_tokens, use_cache)
    key = hashlib.sha256(json.dumps(_ser([model, system, contents, tools, temperature, max_tokens]),
                                    ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
    if use_cache:
        row = _cache().execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        if row:
            d = json.loads(row[0])
            r = Resp(text=d["text"], calls=d["calls"], in_tok=d["in_tok"], out_tok=d["out_tok"],
                     seconds=d["seconds"], cached=True)
            r.content = types.Content.model_validate(d["content"]) if d.get("content") else \
                types.Content(role="model", parts=[types.Part(text=r.text)])
            return r
    cfg = dict(temperature=temperature, max_output_tokens=max_tokens)
    if system:
        cfg["system_instruction"] = system
    if tools:
        cfg["tools"] = [types.Tool(function_declarations=tools)]
        cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    try:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:
        pass
    for attempt in range(8):
        _throttle()
        t0 = time.time()
        try:
            resp = client().models.generate_content(model=model, contents=contents,
                                                    config=types.GenerateContentConfig(**cfg))
        except Exception as e:
            msg = str(e)
            if "thinking" in msg.lower() and "thinking_config" in cfg:
                cfg.pop("thinking_config")
                continue
            if re.search(r"429|503|500|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded|DEADLINE", msg) and attempt < 7:
                if "PerDay" in msg or "per day" in msg.lower():
                    raise RuntimeError(f"Gemini 每日額度用完：{msg[:300]}")
                m = re.search(r"retry in ([\d.]+)s", msg)
                time.sleep(float(m.group(1)) + 1 if m else 10 * (attempt + 1))
                continue
            raise
        dt = time.time() - t0
        u = resp.usage_metadata
        cand = resp.candidates[0] if resp.candidates else None
        parts = (cand.content.parts if cand and cand.content and cand.content.parts else []) or []
        calls = [dict(name=p.function_call.name, args=dict(p.function_call.args or {}))
                 for p in parts if getattr(p, "function_call", None)]
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        r = Resp(text=text, calls=calls, in_tok=(u.prompt_token_count or 0) if u else 0,
                 out_tok=(u.candidates_token_count or 0) if u else 0, seconds=round(dt, 3),
                 content=cand.content if cand and cand.content else types.Content(role="model", parts=[types.Part(text="")]))
        if use_cache:
            _cache().execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(dict(
                text=r.text, calls=r.calls, in_tok=r.in_tok, out_tok=r.out_tok, seconds=r.seconds,
                content=r.content.model_dump(mode="json", exclude_none=True)), ensure_ascii=False)))
            _cache().commit()
        return r
    raise RuntimeError("Gemini 重試失敗")


# ---------------- 本機開源模型（Ollama），作業一第二個受測 LLM ----------------
def _ollama(contents, system, model, temperature, max_tokens, use_cache) -> Resp:
    import urllib.request
    if not isinstance(contents, str):
        raise ValueError("Ollama 後端只支援純文字")
    key = hashlib.sha256(json.dumps(["ollama", model, system, contents, temperature, max_tokens],
                                    ensure_ascii=False).encode()).hexdigest()
    if use_cache:
        row = _cache().execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        if row:
            d = json.loads(row[0])
            return Resp(text=d["text"], in_tok=d["in_tok"], out_tok=d["out_tok"], seconds=d["seconds"], cached=True)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": contents}]
    body = json.dumps(dict(model=model, messages=msgs, stream=False,
                           options=dict(temperature=temperature, num_predict=max_tokens, seed=0, num_ctx=4096))).encode()
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat", data=body,
        headers={"Content-Type": "application/json"}), timeout=600))
    r = Resp(text=d["message"]["content"], in_tok=d.get("prompt_eval_count", 0), out_tok=d.get("eval_count", 0),
             seconds=round(time.time() - t0, 3))
    if use_cache:
        _cache().execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(dict(
            text=r.text, calls=[], in_tok=r.in_tok, out_tok=r.out_tok, seconds=r.seconds), ensure_ascii=False)))
        _cache().commit()
    return r
