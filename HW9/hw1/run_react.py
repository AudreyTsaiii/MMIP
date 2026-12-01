"""作業一 基礎(5)+(10)：2 個任務 × 2 種問法，以 ReAct 讓主 LLM 自行決定呼叫哪些 Function。"""
import json
import shutil

from common.capture import capture
from common.llm import LLM, ROOT
from common.react import ReActAgent
from common.render import shot_terminal, shot_trace
from hw1.tasks import TASKS
from tools.registry import WS, build

OUT = ROOT / "results" / "hw1"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    llm = LLM("main")
    rows = []
    for tid in ("A", "B"):
        for k, ask in enumerate(TASKS[tid]["asks"], 1):
            shutil.rmtree(WS / "notes", ignore_errors=True)
            agent = ReActAgent(llm, build(5), technique="zero_shot")
            with capture(f"python -m hw1.run_react   # {TASKS[tid]['name']}，問法 {k}（{llm.model}）") as buf:
                print("Question:", ask)
                tr = agent.run(ask)
                ok = TASKS[tid]["check"](tr)
                print(f"\n[自動檢查] 正確={ok}｜使用的 Function：{tr.actions}｜{tr.seconds}s")
            note = sorted((WS / "notes").glob("*.md")) if (WS / "notes").exists() else []
            d = tr.to_dict() | {"task": tid, "ask_no": k, "correct": ok,
                                "note": {p.name: p.read_text(encoding='utf-8') for p in note}}
            (OUT / f"react_{tid}{k}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            shot_terminal(buf.getvalue(), f"hw1_react_{tid}{k}", f"{TASKS[tid]['name']}｜問法 {k}")
            shot_trace(d, f"hw1_trace_{tid}{k}", f"{TASKS[tid]['name']}｜問法 {k}")
            rows.append(dict(task=tid, ask=k, model=llm.model, correct=ok, steps=len(tr.steps), actions=" → ".join(tr.actions),
                             seconds=tr.seconds, llm_calls=tr.llm_calls))
    (OUT / "react_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(r)
