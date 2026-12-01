"""作業一 進階(5)：2 個 LLM × 3 種 Prompting 技巧 = 6 種測試（任務 C，需用到全部 5 個 Function）。
每種測試重複 REPEAT 次，統計成功率、步數、格式錯誤、延遲、token。"""
import json
import os
import shutil

from common.capture import capture
from common.llm import LLM, ROOT
from common.react import ReActAgent
from common.render import screenshot, shot_terminal, shot_trace
from hw1.tasks import TASKS
from tools.registry import WS, build

OUT = ROOT / "results" / "hw1"
REPEAT = int(os.environ.get("REPEAT", "2"))
TECHS = [("zero_shot", "Zero-shot ReAct"), ("few_shot", "Few-shot ReAct"), ("plan", "Plan-and-Solve (CoT) ReAct")]

def summarize(rows):
    """彙總表。筆記正確率＝storage.md 內容正確；正常結束率＝Agent 有給出 Final Answer（不是步數用完被強制停止）。"""
    import pandas as pd
    df = pd.DataFrame(rows)
    df["finished"] = df["stopped"] == "final_answer"
    g = df.groupby(["llm", "technique"], sort=False).agg(筆記正確率=("correct", "mean"), 正常結束率=("finished", "mean"),
                                                         平均步數=("steps", "mean"),
                                                         平均用到Function數=("functions_used", "mean"),
                                                         格式錯誤=("format_errors", "sum"), 平均秒數=("seconds", "mean"),
                                                         平均輸入tokens=("tokens_in", "mean"), 平均輸出tokens=("tokens_out", "mean")).round(2)
    g.to_csv(OUT / "prompt_compare_summary.csv")
    html = g.to_html()
    screenshot(f"<html><head><meta charset='utf-8'><style>body{{font-family:'Noto Sans CJK TC';padding:16px}}"
               f"table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:4px 10px}}</style></head>"
               f"<body><h3>作業一進階：2 個 LLM × 3 種 Prompting（每格重複 {REPEAT} 次）</h3>{html}"
               f"<p>筆記正確率：storage.md 內 bytes、MiB、日期都正確；正常結束率：Agent 有輸出 Final Answer（非步數用完）。</p>"
               f"</body></html>", "hw1_prompt_summary.png", width=1200)
    print(g.to_string())
    return g


if __name__ == "__main__":
    import sys
    if "--summary" in sys.argv:  # 只用已存的 prompt_compare.json 重畫彙總表，不重跑
        summarize(json.loads((OUT / "prompt_compare.json").read_text(encoding="utf-8")))
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    ask = TASKS["C"]["asks"][0]
    rows = []
    for which in ("main", "second"):
        llm = LLM(which)
        for tech, tname in TECHS:
            for rep in range(1, REPEAT + 1):
                shutil.rmtree(WS / "notes", ignore_errors=True)
                agent = ReActAgent(llm, build(5), technique=tech, max_steps=10)
                tag = f"{'LLM1' if which == 'main' else 'LLM2'}_{tech}_r{rep}"
                with capture(f"python -m hw1.prompt_compare   # {llm.model} × {tname}（第 {rep} 次）") as buf:
                    print("Question:", ask)
                    tr = agent.run(ask)
                    ok = TASKS["C"]["check"](tr)
                    used = set(tr.actions)
                    print(f"\n[自動檢查] 正確={ok}｜用到 {len(used & set(build(5).tools))}/5 個 Function｜{tr.seconds}s")
                note = WS / "notes" / "storage.md"
                d = tr.to_dict() | {"correct": ok, "note": note.read_text(encoding="utf-8") if note.exists() else None}
                (OUT / f"prompt_{tag}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
                if rep == 1:
                    shot_terminal(buf.getvalue(), f"hw1_prompt_{tag}", f"{llm.model} × {tname}")
                    shot_trace(d, f"hw1_prompt_trace_{tag}", f"{llm.model} × {tname}")
                rows.append(dict(llm=llm.model, technique=tname, rep=rep, correct=ok,
                                 functions_used=len(used & set(build(5).tools)), steps=len(tr.steps),
                                 format_errors=sum(s.format_error for s in tr.steps),
                                 invalid_actions=sum(1 for s in tr.steps if s.action and s.action not in build(5).tools),
                                 seconds=tr.seconds, tokens_in=tr.tokens_in, tokens_out=tr.tokens_out,
                                 stopped=tr.stopped_reason))
                print(rows[-1])
    (OUT / "prompt_compare.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(rows)
