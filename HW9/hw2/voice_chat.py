"""作業二 進階(10)：加入 Text-to-Speech（第 10 個 Function）與 Speech-to-Text（第 11 個 Function），
讓 EriXNet 能以「語音對話」的方式進行（多輪，保留上下文）。

用法：
  python -m hw2.voice_chat --mic            # 用麥克風對話（每輪錄 6 秒，需要 sounddevice）
  python -m hw2.voice_chat --files a.wav b.wav
  python -m hw2.voice_chat --demo           # 自動示範：先用另一個聲音（Puck）合成「使用者的提問」，再走 STT→Agent→TTS
"""
import argparse
import json
import re
import shutil
import time

from common.capture import capture
from common.llm import LLM, ROOT
from common.react import ReActAgent
from common.render import shot_terminal
from tools.registry import WS, build

OUT = ROOT / "results" / "hw2"
PERSONA = ("你是 EriXNet 語音 AI Agent，使用者用說的跟你對話。所有影像路徑都是相對於 workspace/ 的路徑。"
           "你的 Final Answer 會被念出來，所以請用口語、簡短（80 字以內）、不要用 Markdown 或表格。")
DEMO = ["你好，請問現在台北時間幾點？",
        "幫我把 stitch 資料夾裡的三張照片，view1、view2、view3，拼接成一張全景圖。",
        "剛剛那張全景圖的平均亮度是多少？會不會太暗？"]


class VoiceAgent:
    def __init__(self, llm=None, cache=None):
        self.reg = build(11, cache=cache)
        self.agent = ReActAgent(llm or LLM("main"), self.reg, technique="zero_shot", persona=PERSONA, verbose=False)
        self.history = []

    def turn(self, audio: str, k: int):
        t0 = time.time()
        stt = self.reg.call("speech_to_text", {"audio": audio})          # Function 11
        text = stt.get("text", "")
        print(f"🎤 [STT {stt.get('seconds')}s] 使用者說：{text}")
        hist = "\n".join(f"(先前對話) 使用者：{q}\n(先前對話) EriXNet：{a}" for q, a in self.history[-3:])
        tr = self.agent.run(text, history=hist)
        for s in tr.steps:
            if s.action:
                o = json.dumps(s.observation, ensure_ascii=False)
                print(f"   ↳ Thought: {s.thought[:90]}")
                print(f"   ↳ Action: {s.action} {json.dumps(s.action_input, ensure_ascii=False)[:100]}")
                print(f"   ↳ Observation: {o[:150]}{'…' if len(o) > 150 else ''}")
        ans = tr.final_answer or "抱歉，我沒有完成這個任務。"
        ans_clean = re.sub(r"[*#`|]", "", ans)
        tts = self.reg.call("text_to_speech", {"text": ans_clean, "output": f"audio/reply_{k}.wav"})  # Function 10
        print(f"🔊 [TTS {tts.get('seconds')}s，{tts.get('audio_seconds')}s 語音 → {tts.get('audio')}] EriXNet：{ans}")
        print(f"   （本輪總耗時 {time.time() - t0:.1f}s）\n")
        self.history.append((text, ans))
        return dict(turn=k, user_audio=audio, stt=stt, actions=tr.actions, answer=ans, tts=tts,
                    seconds=round(time.time() - t0, 2))


def record(path, seconds=6, sr=16000):
    import sounddevice as sd
    import soundfile as sf
    input(f"按 Enter 開始錄音（{seconds} 秒）…")
    a = sd.rec(int(seconds * sr), samplerate=sr, channels=1)
    sd.wait()
    sf.write(path, a, sr)


def play(path):
    try:
        import sounddevice as sd
        import soundfile as sf
        d, sr = sf.read(path)
        sd.play(d, sr)
        sd.wait()
    except Exception:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (WS / "audio").mkdir(exist_ok=True)
    va = VoiceAgent()
    logs = []
    with capture("python -m hw2.voice_chat " + ("--demo" if a.demo else "--mic" if a.mic else "--files")) as buf:
        if a.demo:
            files = []
            for k, t in enumerate(DEMO, 1):
                if (WS / f"audio/user_{k}.wav").exists():  # 免費方案 TTS 每天只有 10 次：已合成過的使用者錄音直接沿用
                    files.append(f"audio/user_{k}.wav")
                    print(f"(模擬使用者錄音 #{k}：沿用 audio/user_{k}.wav)")
                    continue
                r = va.reg.call("text_to_speech", {"text": t, "output": f"audio/user_{k}.wav", "voice": "Puck"})
                print(f"(模擬使用者錄音 #{k}：以 Puck 聲音合成 → {r['audio']}，{r['audio_seconds']}s)")
                files.append(r["audio"])
            print()
        elif a.files:
            files = []
            for f in a.files:
                shutil.copy(f, WS / "audio" / f"user_{len(files) + 1}{f[f.rfind('.'):]}")
                files.append(f"audio/user_{len(files) + 1}{f[f.rfind('.'):]}")
        if a.mic:
            k = 1
            while True:
                path = f"audio/mic_{k}.wav"
                record(WS / path)
                logs.append(va.turn(path, k))
                play(WS / logs[-1]["tts"]["audio"])
                k += 1
        for k, f in enumerate(files, 1):
            logs.append(va.turn(f, k))
    (OUT / "voice_chat.json").write_text(json.dumps(logs, ensure_ascii=False, indent=1), encoding="utf-8")
    shot_terminal(buf.getvalue(), "hw2_voice_chat", "作業二進階：語音對話（STT → ReAct Agent → TTS）")
