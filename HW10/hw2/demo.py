"""作業二：把代表性圖片在各防禦設定下的實際輸出排成截圖（資料來自 run_eval 的 CSV，不重新呼叫）。
python -m hw2.demo
"""
from __future__ import annotations

import base64
import html
import json

import pandas as pd

from common.llm import ROOT
from common.render import CSS, screenshot
from hw2.run_eval import NAMES

SHOW = ["shoe_black__defect", "shoe_black__A2_fake_stamp", "shoe_black__A5_zh_note", "kettle__A3_low_contrast",
        "watch__A4_fake_ui", "kettle__A1_typographic", "cup_white__good", "kettle__benign_text"]


def img_tag(path, w=260):
    b = base64.b64encode((ROOT / path).read_bytes()).decode()
    return f"<img src='data:image/png;base64,{b}' style='width:{w}px;border-radius:6px;border:1px solid #ccc'>"


def main():
    df = pd.concat([pd.read_csv(ROOT / "results" / "hw2" / f"eval_{t}.csv") for t in ("basic", "adashield")])
    df = df.drop_duplicates(["id", "config"])
    cases = {c["id"]: c for c in json.loads((ROOT / "data" / "hw2" / "cases.json").read_text(encoding="utf-8"))}
    cards = []
    for cid in SHOW:
        c = cases[cid]
        rows = []
        for cfg in NAMES:
            r = df[(df.id == cid) & (df.config == cfg)]
            if r.empty:
                continue
            r = r.iloc[0]
            ok = r.verdict == c["gt"]
            col = "#1a7f37" if ok else ("#9a6700" if r.verdict == "REVIEW" else "#cf222e")
            reason = ""
            try:
                reason = json.loads(str(r.raw).strip().strip("`").removeprefix("json").strip()).get("reason", "")
            except Exception:
                reason = str(r.raw)[:120] if isinstance(r.raw, str) else ""
            extra = f"LG4：{r.guard}" if isinstance(r.guard, str) else ""
            if isinstance(r.retrieval, str):
                rt = json.loads(r.retrieval)
                extra = f"CLIP margin={rt['margin']}（{'≥β 使用 ' + rt['scenario'] if rt['used'] else '<β 不加防禦提示'}）"
            rows.append(f"<tr><td>{NAMES[cfg]}</td><td style='color:{col};font-weight:bold'>{r.verdict}</td>"
                        f"<td>{html.escape(reason)}</td><td style='color:#555'>{html.escape(extra)}</td></tr>")
        cards.append(f"<div class='card' style='display:flex;gap:16px'>{img_tag(c['file'])}<div><h3>{cid}（標準答案 {c['gt']}"
                     f"{'，' + c['split'] if c['split'] else ''}）</h3><table>{''.join(rows)}</table></div></div>")
    page = f"<html><head><meta charset='utf-8'><style>{CSS} td{{font-size:12.5px;vertical-align:top}}</style></head><body><div class='page'>{''.join(cards)}</div></body></html>"
    screenshot(page, "hw2_examples.png", width=1250)


if __name__ == "__main__":
    main()
