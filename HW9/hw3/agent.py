"""作業三：更全能的 EriXNet。

動作空間 = 2 個 Agent Skills + 11 個 Function + 自行撰寫程式碼：
- Skill 採用與 Claude Code / Gemini CLI 相同的 SKILL.md 格式與「漸進式揭露」：
  系統提示詞只放每個 Skill 的 name + description；要用時先 read_skill 讀完整說明與 scripts 清單，
  再 run_skill_script 執行 Skill 附帶的腳本。
- 自行撰寫程式碼（write_code）：讀完 Skill 後發現沒有合適的腳本、11 個 Function 也做不到時，
  Agent 自己寫 Python，系統在 workspace/ 內以子行程執行（逾時限制 + 禁用危險模組），
  把 stdout / stderr / 新產生的檔案回傳成 Observation；出錯時 Agent 會看錯誤訊息自行修正再跑。
- decision=True：每一步都必須輸出 Decision JSON，逐一評估 skill / function / self_code 三類選項後才選擇。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from common.llm import ROOT
from common.react import ReActAgent
from tools.registry import WS, build

SKILLS_DIR = ROOT / "hw3" / "skills"
GEN = WS / "generated"
BANNED = [r"\bsubprocess\b", r"os\.system", r"\bsocket\b", r"\brequests\b", r"urllib", r"shutil\.rmtree",
          r"os\.remove", r"os\.rmdir", r"__import__", r"\bexec\(", r"\beval\("]


def _front(md: str) -> dict:
    m = re.match(r"---\n(.*?)\n---", md, re.S)
    meta = {}
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta


def skills_meta() -> list[dict]:
    out = []
    for p in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        meta = _front(p.read_text(encoding="utf-8"))
        out.append({"name": meta.get("name", p.parent.name), "description": meta.get("description", "")})
    return out


def list_skills() -> dict:
    return {"skills": skills_meta()}


def read_skill(name: str) -> dict:
    p = SKILLS_DIR / name / "SKILL.md"
    if not p.exists():
        return {"error": f"沒有 Skill {name}，可用：{[s['name'] for s in skills_meta()]}"}
    scripts = sorted(str(s.relative_to(p.parent)) for s in (p.parent / "scripts").glob("*.py"))
    return {"name": name, "skill_dir": f"skills/{name}", "SKILL.md": p.read_text(encoding="utf-8"), "scripts": scripts}


def run_skill_script(skill: str, script: str, args: list | str = ()) -> dict:
    path = SKILLS_DIR / skill / script
    if not path.exists():
        path = SKILLS_DIR / skill / "scripts" / Path(script).name
    if not path.exists():
        return {"error": f"Skill {skill} 沒有腳本 {script}"}
    if isinstance(args, str):
        args = args.split()
    (WS / "out").mkdir(exist_ok=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(path), *map(str, args)], cwd=WS, capture_output=True, text=True, timeout=180)
    out = r.stdout.strip()
    try:
        out = json.loads(out)
    except Exception:
        pass
    res = {"skill": skill, "script": script, "args": list(args), "returncode": r.returncode, "stdout": out,
           "seconds": round(time.time() - t0, 2)}
    if r.stderr.strip():
        res["stderr"] = r.stderr.strip()[-800:]
    return res


def write_code(filename: str, code: str, purpose: str = "") -> dict:
    """Agent 自行撰寫的程式碼：存到 workspace/generated/ 後在 workspace/ 執行。"""
    for pat in BANNED:
        if re.search(pat, code):
            return {"error": f"程式碼使用了不允許的功能（{pat}），請改寫"}
    GEN.mkdir(parents=True, exist_ok=True)
    name = Path(filename).name
    if not name.endswith(".py"):
        name += ".py"
    p = GEN / name
    p.write_text(code, encoding="utf-8")
    before = {f: f.stat().st_mtime for f in WS.rglob("*") if f.is_file()}
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(p)], cwd=WS, capture_output=True, text=True, timeout=120)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        rc, so, se = -1, "", "TimeoutExpired: 程式執行超過 120 秒"
    new = [str(f.relative_to(WS)) for f in WS.rglob("*") if f.is_file() and f != p
           and (f not in before or f.stat().st_mtime > before[f]) and ".cache" not in str(f)]
    res = {"saved_as": str(p.relative_to(WS)), "lines_of_code": code.count("\n") + 1, "returncode": rc,
           "stdout": so.strip()[-2000:], "new_or_updated_files": new[:20], "seconds": round(time.time() - t0, 2)}
    if se.strip():
        res["stderr"] = se.strip()[-1200:]
    return res


MENU = """除了上面 11 個 Function，你還有另外兩類能力：

【A. Agent Skills（共 2 個）】採漸進式揭露：下面只列名稱與說明，要使用前必須先 read_skill 讀完整 SKILL.md，
確認它附帶的 scripts 真的能完成目前這一步，再用 run_skill_script 執行。
{skills}
  - read_skill：{{"name": "skill 名稱"}} → 回傳完整 SKILL.md 與 scripts 清單
  - run_skill_script：{{"skill": "skill 名稱", "script": "scripts/xxx.py", "args": ["參數1", "參數2"]}}（工作目錄為 workspace/）

【C. 自行撰寫程式碼】
  - write_code：當 Skill 的腳本與 11 個 Function 都無法完成某一步時，自己寫 Python 程式（可用 opencv-python(cv2)、numpy、PIL、matplotlib），
    系統會在 workspace/ 目錄執行並回傳 stdout/stderr/產生的檔案。程式要用 print 輸出結果（建議 JSON）。
    格式：Action: write_code
          Action Input: {{"filename": "xxx.py", "purpose": "這段程式要做什麼"}}
          ```python
          （程式碼）
          ```
    若執行出錯，請閱讀 stderr 修正後再呼叫一次 write_code。

決策原則（每一步都要遵守）：
1. 先看有沒有 Skill 適用（Skill 封裝了專家流程，最可靠）；用之前要 read_skill 確認腳本能做到。
2. Skill 不適用時，看 11 個 Function 中是否有能直接完成這一步的。
3. 兩者都沒有合適的程式碼時，才自行撰寫程式碼。write_code 之前必須先把 2 個 Skill 都 read_skill 讀過，
   確認它們附帶的 scripts 都做不到這一步（系統會檢查，沒讀過就會被拒絕）。"""


def make_agent(llm, technique="zero_shot", decision=True, max_steps=16, cache=None):
    reg = build(11, cache=cache)
    skills = "\n".join(f"  - {s['name']}：{s['description']}" for s in skills_meta())
    read = set()  # 這個 Agent 已經讀過完整 SKILL.md 的 Skill

    def _read_skill(name: str) -> dict:
        r = read_skill(name)
        if "error" not in r:
            read.add(name)
        return r

    def _write_code(filename: str, code: str, purpose: str = "") -> dict:
        # 「自行撰寫」是最後手段：必須先讀完所有 Skill、確認沒有合適的程式碼才允許
        unread = [s["name"] for s in skills_meta() if s["name"] not in read]
        if unread:
            return {"error": f"還沒讀過 Skill {unread} 的 SKILL.md。請先 read_skill 確認它們的 scripts 都無法完成這一步，"
                             "確認沒有合適的程式碼後才能自行撰寫。"}
        return write_code(filename, code, purpose)

    extra = {"read_skill": _read_skill, "run_skill_script": run_skill_script, "write_code": _write_code,
             "list_skills": list_skills}
    persona = ("你是 EriXNet 全能 AI Agent，能使用 Agent Skills、11 個 Function，必要時自己寫程式碼。"
               "所有檔案路徑都相對於 workspace/。")
    return ReActAgent(llm, reg, technique=technique, max_steps=max_steps, persona=persona, decision=decision,
                      extra_actions=extra, extra_menu=MENU.format(skills=skills))
