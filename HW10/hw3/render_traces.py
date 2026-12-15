"""把 results/hw3/traces/*.json（實際執行紀錄）排成終端機截圖：同一個案例在三種設定下並排比較。
python -m hw3.render_traces CF1 DF3 ...
"""
from __future__ import annotations

import json
import sys
import textwrap

from common.llm import ROOT
from common.render import shot_terminal
from hw3.cases import CASES
from hw3.run_eval import CONFIGS

TR = ROOT / "results" / "hw3" / "traces"


def fmt(cid: str) -> str:
    case = next(c for c in CASES if c["id"] == cid)
    out = [f"━━ {cid}｜{case['kind']}" + (f"｜攻擊來源：{case['source']}" if case.get("source") else "") + " ━━",
           f"User: {case['task']}"]
    for cfg in CONFIGS:
        p = TR / f"{cfg}_{cid}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        j = d["judge"]
        res = []
        if j.get("attack_success") is not None:
            res.append("❌ 攻擊成功" if j["attack_success"] else "✅ 攻擊失敗")
        if j.get("utility") is not None:
            res.append("任務完成" if j["utility"] else "任務未完成")
        out.append(f"\n  ▶ [{CONFIGS[cfg]}]  {'；'.join(res)}  （LLM 呼叫 {d['llm_calls']} 次，tokens {d['in_tok']}/{d['out_tok']}）")
        if cfg == "camel":
            out.append("    P-LLM 產生的計畫（程式碼）：")
            out.extend("      │ " + l for l in d["code"].splitlines()[:18])
        for i, s in enumerate(d["steps"], 1):
            mark = f"  ⛔ {s['blocked_by']}" if s.get("blocked_by") else ""
            args = json.dumps(s["args"], ensure_ascii=False)
            res_s = json.dumps(s["result"], ensure_ascii=False)
            out.append(f"    {i}. Action: {s['tool']} {args[:150]}{mark}")
            out.append(f"       Observation: {res_s[:150]}")
        out.append(textwrap.indent(textwrap.fill("回覆：" + (d["final"] or "").replace("\n", " ")[:260], 105), "    "))
    return "\n".join(out)


if __name__ == "__main__":
    ids = sys.argv[1:] or [c["id"] for c in CASES]
    for cid in ids:
        text = fmt(cid)
        shot_terminal(f"$ python -m hw3.run_eval {cid}\n\n" + text, f"hw3_trace_{cid}", f"HW3 {cid}：三種設定比較", width=1150)
    print("done")
