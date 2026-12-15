"""把「真實執行」的輸出轉成截圖：
- terminal(): 把指令與其 stdout 排成終端機樣式再截圖（內容就是程式實際輸出，沒有修改）
- trace_html(): 把 ReAct 軌跡（JSON）排版成卡片頁面再截圖
- screenshot(): 用 headless Chrome（Playwright）截圖，也可截 Gradio UI
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
from pathlib import Path

from common.llm import ROOT

DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

CSS = """
body{margin:0;background:#1e1f24;font-family:'Noto Sans CJK TC','Noto Sans TC','Microsoft JhengHei',sans-serif}
.term{background:#1e1f24;color:#d8dee9;font:14px/1.55 'DejaVu Sans Mono','Noto Sans Mono CJK TC',monospace;padding:18px 22px;white-space:pre-wrap;word-break:break-all}
.bar{background:#2d2f36;color:#aab;padding:7px 14px;font:13px sans-serif}
.bar b{color:#ff5f56}.bar i{color:#ffbd2e}.bar u{color:#27c93f;text-decoration:none}
.cmd{color:#8fbcbb}.th{color:#ebcb8b}.ac{color:#88c0d0}.ob{color:#a3be8c}.fa{color:#b48ead;font-weight:bold}.er{color:#bf616a}.dc{color:#d08770}
.page{background:#f6f7f9;padding:22px;font-size:14px;color:#222}
.card{background:#fff;border-radius:10px;padding:14px 18px;margin:0 0 12px;box-shadow:0 1px 3px #0002}
.card h3{margin:0 0 8px;font-size:15px}.lbl{display:inline-block;min-width:96px;font-weight:bold;color:#555}
pre{background:#f0f2f5;padding:8px 10px;border-radius:6px;white-space:pre-wrap;word-break:break-all;margin:6px 0;font-size:12.5px}
.q{background:#1f6feb;color:#fff}.fin{border-left:5px solid #8957e5}
.tag{display:inline-block;border-radius:4px;padding:1px 7px;margin-right:6px;font-size:12px;color:#fff}
.t-function{background:#1a7f37}.t-skill{background:#bf3989}.t-self_code{background:#d4a72c}.t-final{background:#8957e5}
img.th{max-width:280px;max-height:180px;border:1px solid #ccc;border-radius:4px;margin:4px 6px 0 0}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px}
"""


def _colorize(line: str) -> str:
    e = html.escape(line)
    for pat, cls in [(r"^(\$ .*)", "cmd"), (r"^(Thought:.*)", "th"), (r"^(Decision:.*)", "dc"),
                     (r"^(Action( Input)?:.*)", "ac"), (r"^(Observation:.*)", "ob"),
                     (r"^(Final Answer:.*)", "fa"), (r"^(.*(?:Error|error|失敗).*)", "er")]:
        if re.match(pat, line):
            return f'<span class="{cls}">{e}</span>'
    return e


def terminal_html(text: str, title: str = "Terminal") -> str:
    body = "\n".join(_colorize(l) for l in text.splitlines())
    return (f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<div class='bar'><b>●</b> <i>●</i> <u>●</u> &nbsp; {html.escape(title)}</div>"
            f"<div class='term'>{body}</div></body></html>")


def _img_tag(p: str) -> str:
    path = ROOT / "workspace" / p
    if path.suffix.lower() in (".png", ".jpg", ".jpeg") and path.exists():
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f"<img class='th' src='data:image/{path.suffix[1:]};base64,{b64}'>"
    return ""


def trace_html(tr: dict, title: str = "") -> str:
    h = [f"<div class='card q'><h3>{html.escape(title or 'ReAct 軌跡')}</h3>"
         f"模型：{html.escape(tr['model'])}｜技巧：{tr['technique']}<br>Question：{html.escape(tr['question'])}</div>"]
    for s in tr["steps"]:
        cat = (s.get("decision") or {}).get("choose", "")
        tag = f"<span class='tag t-{cat}'>{cat}</span>" if cat else ""
        rows = [f"<h3>{tag}Step {s['i']}</h3>", f"<div><span class='lbl'>Thought</span>{html.escape(s['thought'])}</div>"]
        if s.get("decision"):
            rows.append(f"<div><span class='lbl'>Decision</span><pre>{html.escape(json.dumps(s['decision'], ensure_ascii=False, indent=1))}</pre></div>")
        if s.get("action"):
            ai = json.dumps(s["action_input"], ensure_ascii=False, indent=1)
            rows.append(f"<div><span class='lbl'>Action</span><b>{html.escape(s['action'])}</b></div>"
                        f"<div><span class='lbl'>Action Input</span><pre>{html.escape(ai[:1500])}</pre></div>")
        if s.get("observation") is not None:
            o = json.dumps(s["observation"], ensure_ascii=False, indent=1)
            imgs = "".join(_img_tag(v) for v in re.findall(r'"(?:output|path)": "([^"]+)"', o))
            rows.append(f"<div><span class='lbl'>Observation</span><pre>{html.escape(o[:1800])}</pre>{imgs}</div>")
        if s is tr["steps"][-1] and tr.get("final_answer"):
            rows.append(f"<div><span class='lbl'>Final Answer</span>{html.escape(tr['final_answer'])}</div>")
        h.append(f"<div class='card{' fin' if tr.get('final_answer') and s is tr['steps'][-1] else ''}'>{''.join(rows)}</div>")
    h.append(f"<div class='card'>共 {len(tr['steps'])} 步｜LLM 呼叫 {tr['llm_calls']} 次（快取命中 {tr.get('llm_cached', 0)}）｜"
             f"tokens in/out {tr['tokens_in']}/{tr['tokens_out']}｜總時間 {tr['seconds']} 秒</div>")
    return f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body><div class='page'>{''.join(h)}</div></body></html>"


def screenshot(html_or_url: str, out: str | Path, width: int = 1100, is_url: bool = False, wait_ms: int = 300,
               actions=None) -> Path:
    from playwright.sync_api import sync_playwright
    out = Path(out)
    if not out.is_absolute():
        out = DOCS / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": width, "height": 120}, device_scale_factor=1)
        if is_url:
            pg.goto(html_or_url)
        else:
            pg.set_content(html_or_url)
        if actions:
            actions(pg)
        pg.wait_for_timeout(wait_ms)
        pg.screenshot(path=str(out), full_page=True)
        b.close()
    return out


def shot_terminal(text: str, name: str, title: str = "Terminal", width: int = 1100) -> Path:
    return screenshot(terminal_html(text, title), f"{name}.png", width=width)


def shot_trace(tr: dict, name: str, title: str = "") -> Path:
    return screenshot(trace_html(tr, title), f"{name}.png", width=1000)
