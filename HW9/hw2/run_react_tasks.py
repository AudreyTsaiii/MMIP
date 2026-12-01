"""作業二：
- 基礎(7)：ReAct + 8 個 Function，完成 Image Stitching。
- 基礎(10)：加入第 9 個 Function（取得照片），完成指定的影像處理任務。
"""
import json
import sys

from common.capture import capture
from common.llm import LLM, ROOT
from common.react import ReActAgent
from common.render import shot_terminal, shot_trace
from tools.registry import build

OUT = ROOT / "results" / "hw2"

PERSONA = "你是 EriXNet 多模態 AI Agent，擅長影像處理。所有影像路徑都是相對於 workspace/ 的路徑。"

TASKS = {
    "stitch": (8, "workspace 的 stitch 資料夾裡有 3 張由左到右拍攝的照片 stitch/view1.png、stitch/view2.png、stitch/view3.png。"
                  "請把它們拼接成一張全景圖存成 out/panorama.png，接著檢查全景圖的亮度、對比與清晰度，"
                  "如果有需要就做適當的增強，最後告訴我拼接是否成功、相鄰照片的特徵配對數量，以及增強前後的數值變化。"),
    "photo": (9, "幫我上網找一張「夜晚的台南神農街」的照片（從網路取得，搜尋關鍵字用英文 Shennong Street night），先分析它是不是偏暗、對比不足；"
                 "如果是，就做 CLAHE 增強，再對增強後的照片做 Canny 邊緣偵測。最後用數字告訴我增強前後亮度與對比的變化，"
                 "以及邊緣像素所佔的比例。"),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or list(TASKS)
    llm = LLM("main")
    for name in which:
        level, q = TASKS[name]
        reg = build(11)
        if level == 8:
            reg = build(8)
        elif level == 9:  # 8 個 + 第 9 個 get_photo
            reg = build(8)
            reg.tools["get_photo"] = build(11).tools["get_photo"]
        agent = ReActAgent(llm, reg, technique="plan", persona=PERSONA)
        with capture(f"python -m hw2.run_react_tasks {name}   # {len(reg.tools)} 個 Function，{llm.model}") as buf:
            print("Question:", q)
            tr = agent.run(q)
            print(f"\n使用的 Function：{tr.actions}｜LLM 呼叫 {tr.llm_calls} 次｜{tr.seconds}s")
        d = tr.to_dict() | {"n_functions": len(reg.tools), "tool_log": reg.log}
        (OUT / f"react_{name}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        shot_terminal(buf.getvalue(), f"hw2_react_{name}", f"作業二 ReAct：{name}（{len(reg.tools)} 個 Function）")
        shot_trace(d, f"hw2_trace_{name}", f"作業二 ReAct：{name}（{len(reg.tools)} 個 Function）")
