"""作業一 基礎(5)：直接呼叫 5 個 Function，並截圖回傳內容。"""
import json
from common.capture import capture
from common.render import shot_terminal
from tools.registry import build

CALLS = [
    ("get_datetime", {"timezone": "Asia/Taipei"}),
    ("calculator", {"expression": "1920*1080*3"}),
    ("calculator", {"expression": "days_between('2026-11-27','2027-01-01')"}),
    ("unit_convert", {"value": 6220800, "from_unit": "B", "to_unit": "MiB"}),
    ("search_notes", {"query": "Canny 雙門檻", "top_k": 1}),
    ("save_note", {"filename": "demo.md", "content": "# 測試筆記\nsave_note 可以把內容寫入 workspace/notes/"}),
]

if __name__ == "__main__":
    reg = build(5)
    with capture("python -m hw1.demo_functions") as buf:
        for name, args in CALLS:
            print(f">>> {name}({json.dumps(args, ensure_ascii=False)})")
            print(json.dumps(reg.call(name, args), ensure_ascii=False, indent=2))
            print()
    shot_terminal(buf.getvalue(), "hw1_functions", "作業一：直接呼叫 5 個 Function")
