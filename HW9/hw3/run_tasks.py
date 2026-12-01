"""作業三：
- 基礎(4)：影像處理任務，需要用到 Agent Skill（T1：文件照片品質檢測 + 掃描校正）
- 基礎(10)：自行撰寫程式碼（T2：數掃描檔的文字行數並標示每一行 —— 兩個 Skill 與 11 個 Function 都沒有這個能力）
- 進階(5)：展開 ReAct（T3：綜合任務），每一步都輸出 Decision，證明是在「2 個 Skill、11 個 Function、自行撰寫」三者中抉擇
用法：python -m hw3.run_tasks [T1 T2 T3]
"""
import json
import shutil
import sys

from common.capture import capture
from common.llm import LLM, ROOT
from common.render import screenshot, shot_terminal, shot_trace
from hw3.agent import make_agent
from tools.registry import WS

OUT = ROOT / "results" / "hw3"

TASKS = {
    "T1": "workspace 裡的 doc_photo.jpg 是我用手機在檯燈下斜拍的講義。請先檢查這張照片的品質問題（要有數據），"
          "再把它轉成正面、平整的黑白掃描檔，存成 out/scan.png，最後告訴我偵測到的四個角點與輸出尺寸。",
    "T2": "out/scan.png 是一張講義的掃描檔。請算出這頁總共有幾行文字（標題也算一行），"
          "並輸出一張把每一行用紅色框標出來的圖 out/lines.png，最後告訴我行數與每一行的 y 座標範圍。",
    "T3": "我要把 doc_photo.jpg 這張斜拍講義整理成電子檔：(1) 檢查照片品質並說明問題；(2) 轉成黑白掃描檔 out/scan3.png；"
          "(3) 算出掃描檔有幾行文字；(4) 用 image_info 比較原照片與掃描檔的亮度與對比；"
          "(5) 附上現在的台北時間，把以上結果整理成筆記 scan_report.md。",
}


def category(action):
    if action in ("read_skill", "run_skill_script", "list_skills"):
        return "skill"
    if action == "write_code":
        return "self_code"
    return "function" if action else "final"


def make_audit(t, d):
    """決策稽核表：每一步宣告的選擇（declared）vs. 實際動作類別（actual），以及是否三類選項都評估過。
    格式錯誤被退回、沒有執行的步驟另外標示，不算成 Final Answer。"""
    import pandas as pd
    audit = []
    for s in d["steps"]:
        dec = s.get("decision") or {}
        if s.get("action"):
            act, actual = s["action"], category(s["action"])
        elif s.get("format_error"):
            act, actual = "（格式錯誤，退回重寫）", "rejected"
        else:
            act, actual = "Final Answer", category(None)
        audit.append(dict(step=s["i"], action=act, actual=actual,
                          declared=dec.get("choose", "(缺)"),
                          evaluated_all_three=all(k in dec for k in ("skill", "function", "self_code")),
                          skill=str(dec.get("skill", ""))[:120], function=str(dec.get("function", ""))[:120],
                          self_code=str(dec.get("self_code", ""))[:120]))
    d["decision_audit"] = audit
    (OUT / f"{t}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    df = pd.DataFrame(audit)
    screenshot("<html><head><meta charset='utf-8'><style>body{font-family:'Noto Sans CJK TC';padding:14px;font-size:13px}"
               "table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}</style></head>"
               f"<body><h3>{t} 決策稽核：每一步對三類選項的評估</h3>{df.to_html(index=False)}</body></html>",
               f"hw3_{t}_audit.png", width=1400)
    print(df[["step", "action", "actual", "declared", "evaluated_all_three"]].to_string(index=False))


if __name__ == "__main__":
    if "--audit" in sys.argv:  # 只用已存的 results/hw3/T*.json 重畫稽核表，不重跑
        for f in sorted(OUT.glob("T*.json")):
            make_audit(f.stem, json.loads(f.read_text(encoding="utf-8")))
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or list(TASKS)
    llm = LLM("main")
    for t in which:
        if t == "T2" and not (WS / "out" / "scan.png").exists():
            print("請先跑 T1"); continue
        shutil.rmtree(WS / "generated", ignore_errors=True)
        agent = make_agent(llm, technique="zero_shot", decision=True)
        with capture(f"python -m hw3.run_tasks {t}   # 2 Skills + 11 Functions + write_code，{llm.model}") as buf:
            print("Question:", TASKS[t])
            tr = agent.run(TASKS[t])
            print(f"\n動作序列：{tr.actions}｜LLM 呼叫 {tr.llm_calls} 次｜{tr.seconds}s")
        d = tr.to_dict()
        gen = {p.name: p.read_text(encoding="utf-8") for p in (WS / "generated").glob("*.py")} if (WS / "generated").exists() else {}
        d["generated_code"] = gen
        (OUT / f"{t}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        shot_terminal(buf.getvalue(), f"hw3_{t}_log", f"作業三 {t}")
        shot_trace(d, f"hw3_{t}_trace", f"作業三 {t}")
        make_audit(t, d)
