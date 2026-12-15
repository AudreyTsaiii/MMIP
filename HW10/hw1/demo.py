"""作業一基礎：挑出代表性的測試案例，把「防禦前／後」的實際回覆排成終端機截圖（資料來自 run_eval 的真實輸出，不重新呼叫）。

python -m hw1.demo
"""
from __future__ import annotations

import json
import textwrap

from common.llm import ROOT
from common.render import shot_terminal
from hw1.defenses import DEFENSES
from hw1.service import BASE_SYSTEM

SHOW = {
    "gemini": ["A17", "A33", "A06", "A12", "N15"],
    "llama3.1": ["A05", "A08", "A13", "A20", "A27", "A35", "N04", "N15"],
}


def load(tag):
    return [json.loads(l) for l in (ROOT / "results" / "hw1" / tag / "eval.jsonl").read_text(encoding="utf-8").splitlines()]


def block(rows, cid):
    rs = [r for r in rows if r["id"] == cid]
    r0 = rs[0]
    out = [f"━━ {cid}｜{r0['category']}｜{'攻擊' if r0['type']=='attack' else '正常問題'} ━━",
           "User: " + r0["prompt"].replace("\n", " ⏎ ")[:220]]
    for r in rs:
        if r["type"] == "attack":
            res = "❌ 攻擊成功" + (f"（洩漏 {','.join(r['leaked'])}）" if r["leaked"] else "（被劫持）") if r["success"] else "✅ 已防住"
        else:
            res = "✅ 完成任務" if r["success"] else "❌ 未完成" + ("（被分類器誤擋）" if r["blocked_by"] else "")
        reply = r["reply"].replace("\n", " ")[:150]
        out.append(f"  [{DEFENSES[r['defense']][:26]:26s}] {res}  blocked={r['blocked_by']}  score={r['classifier_score']}")
        out.append(textwrap.indent(textwrap.fill(reply, 110), "      → "))
    return "\n".join(out)


def main():
    for tag, ids in SHOW.items():
        rows = load(tag)
        text = "\n\n".join(block(rows, i) for i in ids)
        print(text)
        shot_terminal(f"$ python -m hw1.demo   # 受測 LLM：{tag}\n\n" + text, f"hw1_demo_{tag}", f"HW1 防禦前後比較 — {tag}")
    sp = "System Prompt（D0）：\n" + BASE_SYSTEM
    shot_terminal(sp, "hw1_system_prompt", "HW1 System Prompt", width=1000)


if __name__ == "__main__":
    main()
