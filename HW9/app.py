"""EriXNet Gradio 介面：文字或麥克風提問 → ReAct Agent（11 個 Function）→ 文字＋語音回答，並顯示 ReAct 軌跡與產生的圖片。
python app.py  後開 http://127.0.0.1:7860"""
import json
import re
import shutil
import time

import gradio as gr

from common.cache import Cache
from common.llm import LLM
from common.react import ReActAgent
from tools.registry import WS, build

PERSONA = ("你是 EriXNet 多模態 AI Agent。所有影像路徑都是相對於 workspace/ 的路徑。"
           "Final Answer 會被念出來，請口語、簡短（100 字以內），不要用 Markdown。")
CACHE = Cache(namespace="app")
REG = build(11, cache=CACHE)
LLM_ = LLM("main")
LLM_.cache = CACHE
AGENT = ReActAgent(LLM_, REG, technique="zero_shot", persona=PERSONA, verbose=False)


def trace_md(tr):
    out = []
    for s in tr.steps:
        out.append(f"**Step {s.i}** — Thought：{s.thought}")
        if s.action:
            out.append(f"- Action：`{s.action}` `{json.dumps(s.action_input, ensure_ascii=False)[:200]}`")
            out.append(f"- Observation：`{json.dumps(s.observation, ensure_ascii=False)[:300]}`")
    if tr.final_answer:
        out.append(f"**Final Answer**：{tr.final_answer}")
    out.append(f"\n_LLM 呼叫 {tr.llm_calls} 次（快取命中 {tr.llm_cached}），{tr.seconds} 秒_")
    return "\n\n".join(out)


def respond(text, audio, history):
    history = history or []
    heard = ""
    if audio:
        dst = WS / "audio" / f"ui_{int(time.time())}{audio[audio.rfind('.'):]}"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy(audio, dst)
        stt = REG.call("speech_to_text", {"audio": str(dst.relative_to(WS))})
        text = stt.get("text", "")
        heard = f"🎤（語音辨識）{text}"
    if not text:
        return history, None, [], "請輸入文字或錄音", ""
    hist = "\n".join(f"(先前對話) 使用者：{m['content']}" if m["role"] == "user" else f"(先前對話) EriXNet：{m['content']}"
                     for m in history[-6:])
    tr = AGENT.run(text, history=hist)
    ans = tr.final_answer or "抱歉，我沒有完成。"
    tts = REG.call("text_to_speech", {"text": re.sub(r"[*#`|]", "", ans)})
    imgs = []
    for s in tr.steps:
        for v in re.findall(r'"(?:output|path)": "([^"]+\.(?:png|jpg))"', json.dumps(s.observation or {}, ensure_ascii=False)):
            if (WS / v).exists() and str(WS / v) not in imgs:
                imgs.append(str(WS / v))
    history = history + [{"role": "user", "content": heard or text}, {"role": "assistant", "content": ans}]
    return history, str(WS / tts["audio"]) if "audio" in tts else None, imgs, trace_md(tr), ""


with gr.Blocks(title="EriXNet AI Agent") as demo:
    gr.Markdown("## 🤖 EriXNet 多模態 AI Agent（ReAct × 11 Functions × 語音對話 × 快取）")
    with gr.Row():
        with gr.Column(scale=5):
            chat = gr.Chatbot(height=380, label="對話")
            txt = gr.Textbox(label="文字提問", placeholder="例如：把 stitch 資料夾的三張照片拼成全景圖")
            mic = gr.Audio(sources=["microphone", "upload"], type="filepath", label="或用語音提問（Speech-to-Text）")
            btn = gr.Button("送出", variant="primary")
            voice = gr.Audio(label="EriXNet 語音回答（Text-to-Speech）", autoplay=True)
        with gr.Column(scale=5):
            gal = gr.Gallery(label="產生的影像", height=260, columns=3)
            tr_md = gr.Markdown(label="ReAct 軌跡")
    btn.click(respond, [txt, mic, chat], [chat, voice, gal, tr_md, txt])
    txt.submit(respond, [txt, mic, chat], [chat, voice, gal, tr_md, txt])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
