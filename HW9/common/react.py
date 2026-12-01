"""ReAct（Reason + Act）引擎。

採用「文字格式」的 ReAct（Thought / Action / Action Input / Observation），
不依賴特定廠商的 function calling API，因此 Gemini 與開源的 Gemma 都能用同一套流程，
也方便把每一步的推理過程完整記錄下來。

三種 Prompting 技巧（作業一進階）：
- zero_shot：只給 Function 清單與輸出格式。
- few_shot ：另外附一段完整的 ReAct 範例軌跡（範例任務與測試任務不同）。
- plan     ：Plan-and-Solve（CoT 的一種）——第一個 Thought 必須先列出完整計畫，再逐步執行。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from common.llm import LOG

FORMAT = """請嚴格使用以下格式回答，一次只輸出一個步驟：
Thought: 你對目前狀況的推理（要寫出為什麼選這個 Function）
Action: Function 名稱（必須是上面清單中的其中一個）
Action Input: JSON 格式的參數
（輸出 Action Input 之後就停止，系統會執行 Function 並把結果以 Observation: 提供給你）

當你已經有足夠資訊時，輸出：
Thought: 我已經可以回答了（說明理由）
Final Answer: 給使用者的最終回答（繁體中文）

規則：不可以自己編造 Observation；需要計算、查時間、查筆記、處理影像時一定要呼叫 Function，不要心算或猜測。"""

FEW_SHOT = """以下是一個範例（範例任務與你要做的任務不同，只示範格式與思路）：
Question: 一部 4K（3840×2160）影片若每格 24-bit 不壓縮，1 格是多少 MiB？
Thought: 需要精確計算 3840×2160×3 bytes，應使用 calculator，不要心算。
Action: calculator
Action Input: {"expression": "3840*2160*3"}
Observation: {"expression": "3840*2160*3", "result": 24883200}
Thought: 得到 24883200 bytes，要換算成 MiB，使用 unit_convert。
Action: unit_convert
Action Input: {"value": 24883200, "from_unit": "B", "to_unit": "MiB"}
Observation: {"value": 24883200, "from": "B", "to": "MiB", "result": 23.7305}
Thought: 我已經可以回答了，兩個數字都由 Function 算出。
Final Answer: 一格 4K 24-bit 影像為 24,883,200 bytes，約 23.73 MiB。
（範例結束）"""

PLAN = """請使用 Plan-and-Solve 策略：
- 你的第一個 Thought 必須以「Plan:」開頭，先一步一步思考並列出完整計畫（1. 2. 3. …，每一步寫要用哪個 Function、為什麼）。
- 之後每個 Thought 都要先說明「目前執行到計畫第幾步」，若 Observation 與預期不同要修正計畫。
- 最後確認計畫每一步都完成才輸出 Final Answer。"""


@dataclass
class Step:
    i: int
    thought: str = ""
    action: str | None = None
    action_input: dict | None = None
    observation: object = None
    decision: dict | None = None
    raw: str = ""
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    format_error: bool = False
    dropped: str = ""  # 模型在同一次輸出中多寫、被丟棄的後續內容（捏造的步驟/答案）


@dataclass
class Trace:
    question: str
    model: str
    technique: str
    steps: list = field(default_factory=list)
    final_answer: str | None = None
    seconds: float = 0.0
    llm_calls: int = 0
    llm_cached: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    stopped_reason: str = ""

    def to_dict(self):
        d = asdict(self)
        return d

    @property
    def actions(self):
        return [s.action for s in self.steps if s.action]


def _parse_json(s: str):
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def parse(text: str) -> dict:
    """解析模型輸出的一個 ReAct 步驟。"""
    text = text.split("\nObservation:")[0]
    out = {}
    m = re.search(r"Thought:\s*(.*?)(?=\n\s*(?:Decision|Action|Final Answer)\s*:|$)", text, re.S)
    out["thought"] = (m.group(1) if m else text).strip()
    m = re.search(r"Decision:\s*(\{.*?\})\s*(?=\n\s*(?:Action|Final Answer)\s*:|$)", text, re.S)
    if m:
        out["decision"] = _parse_json(m.group(1)) or {"raw": m.group(1)}
    m = re.search(r"Final Answer:\s*(.*)", text, re.S)
    # Final Answer 前面只要出現任何 Action（不論有沒有換行），就以第一個 Action 為準，後面的答案視為捏造
    if m and not re.search(r"Action:", text[:m.start()]):
        out["final"] = m.group(1).strip()
        return out
    m = re.search(r"Action:\s*`?([\w\-.]+)`?", text)
    if m:
        out["action"] = m.group(1).strip()
        mi = re.search(r"Action Input:\s*(.*)", text, re.S)
        raw = mi.group(1).strip() if mi else ""
        start = mi.start(1) if mi else len(text)
        code = re.search(r"```(?:python|py)\s*\n(.*?)```", raw, re.S)
        if code and out["action"] in ("write_code", "run_python"):
            meta = _parse_json(raw[:code.start()]) or {}
            out["input"] = {**meta, "code": code.group(1)}
            end = start + code.end()
        else:
            # 只取「第一個」完整的 JSON 物件。模型有時不會停在 Observation 之前，而是一口氣寫出後續的
            # Thought / Action，甚至自己捏造 Final Answer；那些內容都不是真的，必須丟掉。
            end = None
            b = raw.find("{")
            if b >= 0:
                try:
                    out["input"], n = json.JSONDecoder().raw_decode(raw, b)
                    end = start + n
                except ValueError:
                    pass
            if end is None:
                out["input"] = _parse_json(raw) if raw else {}
                end = len(text)
            if out["input"] is None:
                out["input_error"] = raw[:200]
        out["body"] = text[:end].rstrip()  # 要放回對話歷史的部分（到這一步的 Action Input 為止）
        if text[end:].strip().strip("`").strip():
            out["dropped"] = text[end:].strip()[:300]
    return out


class ReActAgent:
    def __init__(self, llm, registry, technique: str = "zero_shot", max_steps: int = 12,
                 persona: str | None = None, extra_rules: str = "", decision: bool = False,
                 extra_actions: dict | None = None, extra_menu: str = "", verbose: bool = True):
        self.llm, self.reg, self.technique = llm, registry, technique
        self.max_steps, self.decision, self.verbose = max_steps, decision, verbose
        self.extra_actions = extra_actions or {}  # 作業三：skill / 自行撰寫程式碼 等非 Function 動作
        self.extra_menu = extra_menu
        self.persona = persona or "你是 EriXNet AI Agent，一個會使用工具（Function）解決問題的助理。"
        self.extra_rules = extra_rules

    def system_prompt(self) -> str:
        n = len(self.reg.tools)
        parts = [self.persona,
                 f"你可以呼叫以下 {n} 個 Function：\n{self.reg.describe()}"]
        if self.extra_menu:
            parts.append(self.extra_menu)
        fmt = FORMAT
        if self.decision:
            fmt = fmt.replace("Action: Function 名稱",
                              "Decision: JSON，三個選項都要評估 {\"skill\": \"…適不適用與理由\", \"function\": \"…\", \"self_code\": \"…\", \"choose\": \"skill/function/self_code/final\"}\nAction: 動作名稱")
        parts.append(fmt)
        if self.technique == "few_shot":
            parts.append(FEW_SHOT)
        elif self.technique == "plan":
            parts.append(PLAN)
        if self.extra_rules:
            parts.append(self.extra_rules)
        return "\n\n".join(parts)

    def run(self, question: str, history: str = "") -> Trace:
        tr = Trace(question=question, model=self.llm.model, technique=self.technique)
        snap0 = LOG.snapshot()
        t_start = time.time()
        system = self.system_prompt()
        scratch = ""
        for i in range(1, self.max_steps + 1):
            prompt = (f"{history}\nQuestion: {question}\n{scratch}").strip() + "\n"
            t0 = time.time()
            raw = self.llm.generate(prompt, system=system, stop=["\nObservation:", "Observation:"])
            st = Step(i=i, raw=raw, llm_seconds=round(time.time() - t0, 2))
            p = parse(raw)
            st.dropped = p.get("dropped", "")
            st.thought, st.decision = p.get("thought", ""), p.get("decision")
            if "final" in p:
                tr.final_answer = p["final"]
                tr.steps.append(st)
                self._echo(st, final=p["final"])
                tr.stopped_reason = "final_answer"
                break
            if "action" not in p or p.get("input") is None:
                st.format_error = True
                st.observation = {"error": "格式錯誤：請輸出 Action 與 JSON 格式的 Action Input，或輸出 Final Answer。"}
            elif self.decision and not p.get("decision"):
                # 作業三：每一步都必須先寫出 Decision（同時評估 skill / function / self_code），否則不執行、請它重寫
                st.format_error = True
                st.observation = {"error": "格式錯誤：Action 之前必須先輸出 Decision JSON（評估 skill、function、self_code 三個選項並 choose），這一步沒有執行，請重新輸出。"}
            else:
                st.action, st.action_input = p["action"], p["input"]
                t1 = time.time()
                if st.action in self.extra_actions:
                    try:
                        st.observation = self.extra_actions[st.action](**st.action_input)
                    except Exception as e:
                        st.observation = {"error": f"{type(e).__name__}: {e}"}
                else:
                    st.observation = self.reg.call(st.action, st.action_input)
                st.tool_seconds = round(time.time() - t1, 3)
            tr.steps.append(st)
            self._echo(st)
            obs = json.dumps(st.observation, ensure_ascii=False, default=str)
            if len(obs) > 3000:
                obs = obs[:3000] + "…(截斷)"
            body = p.get("body") or raw.split("Observation:")[0].rstrip()
            scratch += f"{body}\nObservation: {obs}\n"
        else:
            tr.stopped_reason = "max_steps"
        snap1 = LOG.snapshot()
        tr.seconds = round(time.time() - t_start, 2)
        tr.llm_calls = snap1["calls"] - snap0["calls"]
        tr.llm_cached = snap1["cached"] - snap0["cached"]
        tr.tokens_in = snap1["in_tokens"] - snap0["in_tokens"]
        tr.tokens_out = snap1["out_tokens"] - snap0["out_tokens"]
        return tr

    def _echo(self, st: Step, final=None):
        if not self.verbose:
            return
        print(f"\n── Step {st.i} ({st.llm_seconds}s) ──")
        print("Thought:", st.thought)
        if st.decision:
            print("Decision:", json.dumps(st.decision, ensure_ascii=False))
        if final is not None:
            print("Final Answer:", final)
            return
        if st.action:
            print("Action:", st.action)
            print("Action Input:", json.dumps(st.action_input, ensure_ascii=False)[:400])
        o = json.dumps(st.observation, ensure_ascii=False, default=str)
        print("Observation:", o[:600] + ("…" if len(o) > 600 else ""))
