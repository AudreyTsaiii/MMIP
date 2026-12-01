"""作業三 基礎(6)：用開源 AI Agent「Gemini CLI」（google-gemini/gemini-cli，Apache-2.0）測試兩個 Agent Skills。
1. 把 hw3/skills/ 的兩個 Skill 安裝到 Gemini CLI 的使用者層級 skills 目錄（~/.gemini/skills）
2. gemini skills list —— 確認 Gemini CLI 有發現兩個 Skill
3. 用 headless 模式（-p）各下一個自然語言指令，讓 Gemini CLI 自己判斷要啟用哪個 Skill（activate_skill），
   再依 SKILL.md 執行 Skill 附的腳本（run_shell_command）。stream-json 事件完整保存在 results/hw3/。
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

from common.llm import ROOT, resolve
from common.render import shot_terminal

OUT = ROOT / "results" / "hw3"
WD = ROOT / "hw3" / "gcli_workspace"
TESTS = {
    "skill1": "請檢查 doc_photo.jpg 這張照片的影像品質，告訴我有哪些問題（要有數據），並把修正後的版本存成 fixed.jpg。",
    "skill2": "doc_photo.jpg 是我用手機斜拍的講義，幫我把它轉成正面、平整的黑白掃描檔 scan_gcli.png，並告訴我偵測到的四個角點。",
}


def run(cmd, **kw):
    # 工作目錄 hw3/gcli_workspace 是專門隔離出來的資料夾（只放 doc_photo.jpg），
    # headless 模式下要明確信任它，否則 Gemini CLI 會拒絕執行（yolo 也會被降回 default）
    env = dict(os.environ, GEMINI_API_KEY=os.environ.get("GEMINI_API_KEY", ""), NO_COLOR="1",
               GEMINI_CLI_TRUST_WORKSPACE="true")
    return subprocess.run(cmd, cwd=WD, capture_output=True, text=True, env=env, timeout=600, **kw)


def pretty(events):
    lines = []
    for e in events:
        t = e.get("type")
        if t == "init":
            lines.append(f"[init] model={e.get('model')} session={e.get('session_id', '')[:8]}")
        elif t == "message" and e.get("role") == "user":
            lines.append(f"[user] {e.get('content')}")
        elif t == "message":
            lines.append(e.get("content", "")) if lines and lines[-1].startswith("  ") is False else lines.append(e.get("content", ""))
        elif t == "tool_use":
            lines.append(f"\n[tool_use] {e.get('tool_name')} {json.dumps(e.get('parameters'), ensure_ascii=False)[:400]}")
        elif t == "tool_result":
            o = e.get("output") or e.get("error") or ""
            o = o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)
            lines.append(f"[tool_result] status={e.get('status')} {o[:700]}")
        elif t == "result":
            lines.append(f"\n[result] status={e.get('status')} stats={json.dumps(e.get('stats'), ensure_ascii=False)[:300]}")
        else:
            lines.append(f"[{t}] {json.dumps(e, ensure_ascii=False)[:300]}")
    # 合併連續的 assistant 串流片段
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    WD.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "workspace" / "doc_photo.jpg", WD / "doc_photo.jpg")
    user_skills = Path.home() / ".gemini" / "skills"
    user_skills.mkdir(parents=True, exist_ok=True)
    for s in ("image-quality-inspector", "document-scanner"):
        shutil.rmtree(user_skills / s, ignore_errors=True)
        shutil.copytree(ROOT / "hw3" / "skills" / s, user_skills / s)
    model = os.environ.get("GCLI_MODEL") or resolve("main")
    v = run(["gemini", "--version"]).stdout.strip()
    r = run(["gemini", "skills", "list"])
    log = f"$ gemini --version\n{v}\n$ gemini skills list\n{r.stdout}{r.stderr}"
    print(log)
    shot_terminal(log, "hw3_gcli_skills_list", "Gemini CLI：發現兩個 Agent Skills")
    for name, prompt in TESTS.items():
        cmd = ["gemini", "-m", model, "--approval-mode", "yolo", "-o", "stream-json", "-p", prompt]
        r = run(cmd)
        events = []
        for line in r.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except Exception:
                pass
        (OUT / f"gcli_{name}.jsonl").write_text(r.stdout, encoding="utf-8")
        text = f"$ gemini -m {model} --approval-mode yolo -o stream-json -p \"{prompt}\"\n\n" + pretty(events)
        if r.returncode != 0:
            text += f"\n[stderr]\n{r.stderr[-1500:]}"
        print(text)
        shot_terminal(text, f"hw3_gcli_{name}", f"Gemini CLI 測試 {name}")
