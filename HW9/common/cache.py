"""作業二進階：快取（Cache）設計。

兩層快取，都存在 SQLite（.cache/erixnet.sqlite），程式重開也還在：
1. LLM 呼叫快取：key = hash(模型, system prompt, prompt, stop, temperature)
   → 同樣的 ReAct 步驟不用再問一次 LLM。
2. Function 結果快取：key = hash(函數名稱, 參數, 參數中所有檔案的內容 hash)
   → 例如 AI 繪圖、影像拼接、TTS/STT 這種又慢又花額度的函數，同樣輸入直接回傳上次的結果。
   用「檔案內容 hash」而不是檔名，所以圖片被改過就會自動失效，不會拿到過期結果。
另外有語意快取（semantic cache）：把使用者問題轉成 embedding，
與先前問過的問題 cosine 相似度 >= 門檻時，直接回傳先前的最終答案（同一個問題換句話問也能命中）。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from common.llm import ROOT

DB = ROOT / ".cache" / "erixnet.sqlite"


def file_digest(p: str) -> str | None:
    path = Path(p)
    if not path.is_absolute():
        path = ROOT / "workspace" / p
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return None


class Cache:
    def __init__(self, path: Path = DB, namespace: str = "default"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, t REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS sem (q TEXT, vec TEXT, answer TEXT, ns TEXT, t REAL)")
        self.ns = namespace
        self.hits = 0
        self.misses = 0

    def key(self, *parts) -> str:
        raw = json.dumps([self.ns, *parts], ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def tool_key(self, name: str, args: dict) -> str:
        digests = {}
        for v in _strings(args):
            d = file_digest(v)
            if d:
                digests[v] = d
        return self.key("tool", name, args, digests)

    def get(self, k):
        row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?,?)", (k, json.dumps(v, ensure_ascii=False), time.time()))
        self.db.commit()

    def clear(self):
        self.db.execute("DELETE FROM kv")
        self.db.execute("DELETE FROM sem")
        self.db.commit()

    # ---- 語意快取 ----
    def sem_get(self, vec, threshold=0.95):
        import numpy as np
        best, ans, q = -1, None, None
        for qq, v, a in self.db.execute("SELECT q, vec, answer FROM sem WHERE ns=?", (self.ns,)):
            v = np.array(json.loads(v))
            s = float(np.dot(vec, v) / (np.linalg.norm(vec) * np.linalg.norm(v) + 1e-9))
            if s > best:
                best, ans, q = s, a, qq
        if best >= threshold:
            self.hits += 1
            return dict(answer=json.loads(ans), similarity=round(best, 4), matched_question=q)
        return None

    def sem_put(self, question, vec, answer):
        self.db.execute("INSERT INTO sem VALUES (?,?,?,?,?)",
                        (question, json.dumps([float(x) for x in vec]), json.dumps(answer, ensure_ascii=False), self.ns, time.time()))
        self.db.commit()


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def embed(text: str):
    """Gemini embedding（語意快取用）。"""
    import numpy as np
    from google.genai import types
    from common.llm import client, resolve
    r = client().models.embed_content(model=resolve("embed"), contents=text,
                                      config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"))
    return np.array(r.embeddings[0].values)
