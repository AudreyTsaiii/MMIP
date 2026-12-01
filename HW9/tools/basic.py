"""作業一：5 個 Function（Function 1–5）。"""
from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

from common.llm import ROOT
from tools.registry import Tool, rel, ws_path


# 1. 取得目前日期時間 ---------------------------------------------------------
def get_datetime(timezone: str = "Asia/Taipei") -> dict:
    now = datetime.now(ZoneInfo(timezone))
    wd = "一二三四五六日"[now.weekday()]
    return {"timezone": timezone, "datetime": now.strftime("%Y-%m-%d %H:%M:%S"), "date": now.strftime("%Y-%m-%d"),
            "weekday": f"星期{wd}", "utc_offset": now.strftime("%z")}


# 2. 安全計算機 ---------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


_FUNCS = {k: getattr(math, k) for k in ("sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan", "atan2",
                                         "floor", "ceil", "radians", "degrees")}
_FUNCS.update(abs=abs, round=round, min=min, max=max, days_between=_days_between)
_CONST = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONST:
        return _CONST[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"不允許的運算：{ast.dump(node)[:60]}")


def calculator(expression: str) -> dict:
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    val = _eval(ast.parse(expr, mode="eval"))
    if isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
        val = int(val)
    return {"expression": expression, "result": val}


# 3. 單位換算 -----------------------------------------------------------------
_UNITS = {
    # 資料量（以 byte 為基準）
    "bit": ("data", 1 / 8), "B": ("data", 1), "KB": ("data", 1e3), "MB": ("data", 1e6), "GB": ("data", 1e9),
    "TB": ("data", 1e12), "KiB": ("data", 1024), "MiB": ("data", 1024 ** 2), "GiB": ("data", 1024 ** 3),
    "TiB": ("data", 1024 ** 4),
    # 長度（m）
    "nm": ("len", 1e-9), "um": ("len", 1e-6), "mm": ("len", 1e-3), "cm": ("len", 1e-2), "m": ("len", 1),
    "km": ("len", 1e3), "inch": ("len", 0.0254), "ft": ("len", 0.3048), "mile": ("len", 1609.344),
    # 時間（s）
    "ms": ("time", 1e-3), "s": ("time", 1), "min": ("time", 60), "hour": ("time", 3600), "day": ("time", 86400),
    "week": ("time", 604800),
    # 質量（kg）
    "g": ("mass", 1e-3), "kg": ("mass", 1), "lb": ("mass", 0.45359237),
}
_ALIAS = {"byte": "B", "bytes": "B", "秒": "s", "分鐘": "min", "小時": "hour", "天": "day", "h": "hour",
          "公分": "cm", "公尺": "m", "公里": "km", "英吋": "inch", "公斤": "kg", "公克": "g", "sec": "s",
          "hours": "hour", "days": "day", "minute": "min", "minutes": "min", "second": "s", "seconds": "s"}


def unit_convert(value: float, from_unit: str, to_unit: str) -> dict:
    f, t = _ALIAS.get(from_unit, from_unit), _ALIAS.get(to_unit, to_unit)
    if f in ("C", "F", "K") and t in ("C", "F", "K"):
        c = {"C": lambda v: v, "F": lambda v: (v - 32) * 5 / 9, "K": lambda v: v - 273.15}[f](float(value))
        out = {"C": c, "F": c * 9 / 5 + 32, "K": c + 273.15}[t]
        return {"value": value, "from": f, "to": t, "result": round(out, 4)}
    if f not in _UNITS or t not in _UNITS:
        return {"error": f"不支援的單位 {from_unit}->{to_unit}，支援：{', '.join(_UNITS)}, C, F, K"}
    (cf, kf), (ct, kt) = _UNITS[f], _UNITS[t]
    if cf != ct:
        return {"error": f"{f} 與 {t} 不是同一類單位（{cf} vs {ct}）"}
    res = float(value) * kf / kt
    return {"value": value, "from": f, "to": t, "result": float(f"{res:.6g}")}


# 4. 查詢課程筆記（數位影像處理知識庫） ---------------------------------------
_KB = None


def _kb():
    global _KB
    if _KB is None:
        text = (ROOT / "data" / "kb_image_processing.md").read_text(encoding="utf-8")
        secs = re.split(r"\n(?=## )", text)
        _KB = []
        for s in secs:
            m = re.match(r"## \[(D\d+)\] (.+)\n", s)
            if m:
                _KB.append(dict(id=m.group(1), title=m.group(2), body=s[m.end():].strip()))
    return _KB


def _grams(s: str):
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)} | set(re.findall(r"[a-z0-9]+", s))


def search_notes(query: str, top_k: int = 2) -> dict:
    q = _grams(query)
    scored = []
    for d in _kb():
        g = _grams(d["title"] + d["body"])
        sc = len(q & g) / (len(q) + 1e-9) + 0.5 * len(q & _grams(d["title"])) / (len(q) + 1e-9)
        scored.append((sc, d))
    scored.sort(key=lambda x: -x[0])
    res = []
    for sc, d in scored[:int(top_k)]:
        # 只回傳和問題最相關的句子，避免 Observation 太長
        sents = re.split(r"(?<=[。；])", d["body"])
        sents = sorted(sents, key=lambda s: -len(q & _grams(s)))[:3]
        res.append(dict(id=d["id"], title=d["title"], score=round(sc, 3), snippets=[s.strip() for s in sents]))
    return {"query": query, "results": res}


# 5. 存成筆記檔 ---------------------------------------------------------------
def save_note(filename: str, content: str) -> dict:
    if not filename.endswith((".md", ".txt")):
        filename += ".md"
    p = ws_path("notes/" + filename.split("/")[-1])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return {"saved": rel(p), "chars": len(content)}


TOOLS = [
    Tool(1, "get_datetime", get_datetime, "取得指定時區目前的日期、時間與星期（LLM 本身不知道「現在」幾點）",
         {"timezone": "IANA 時區名稱，預設 Asia/Taipei"}, {"timezone": "Asia/Taipei"}),
    Tool(2, "calculator", calculator,
         "精確計算數學算式（支援 + - * / ** sqrt log 等，以及 days_between('YYYY-MM-DD','YYYY-MM-DD') 計算日期相差天數）",
         {"expression": "Python 風格的算式字串"}, {"expression": "1920*1080*3/1024**2"}),
    Tool(3, "unit_convert", unit_convert, "單位換算：資料量(B/KB/MB/GB/KiB/MiB/GiB)、長度、時間(s/min/hour/day)、質量、溫度(C/F/K)",
         {"value": "數值", "from_unit": "原單位", "to_unit": "目標單位"}, {"value": 6220800, "from_unit": "B", "to_unit": "MiB"}),
    Tool(4, "search_notes", search_notes, "搜尋「數位影像處理」課程筆記（取樣量化、色彩空間、濾波、Canny、拼接特徵點、JPEG…），回傳最相關段落",
         {"query": "要查的關鍵字或問題", "top_k": "回傳幾篇，預設 2"}, {"query": "Canny 雙門檻", "top_k": 2}),
    Tool(5, "save_note", save_note, "把整理好的內容存成 workspace/notes/ 下的 Markdown 筆記檔",
         {"filename": "檔名，例如 canny.md", "content": "要寫入的內容"}, {"filename": "summary.md", "content": "# 標題\n內容"}),
]
