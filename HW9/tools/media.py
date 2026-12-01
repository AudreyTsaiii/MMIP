"""作業二：第 9、10、11 個 Function —— 取得照片、Text-to-Speech、Speech-to-Text。"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.error
import urllib.request
import wave

import requests

from tools.registry import Tool, rel, ws_path

UA = {"User-Agent": "EriXNet-HW-Agent/1.0 (course homework)"}


def _slug(s: str) -> str:
    s = re.sub(r"[^\w一-鿿]+", "_", s).strip("_")
    return s[:40] or "photo"


# 9. 取得照片：上網搜尋 or AI 繪圖 ---------------------------------------------
def get_photo(query: str, source: str = "ai", output: str | None = None, aspect_ratio: str = "16:9") -> dict:
    """source='ai'：呼叫 Gemini 影像生成模型；source='web'：query 為網址則直接下載，否則到 Wikimedia Commons 搜尋。"""
    dst = ws_path(output or f"photos/{_slug(query)}.png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if source == "web":
        if query.startswith("http"):
            url, title = query, query
        else:
            api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6"
                   f"&gsrlimit=5&prop=imageinfo&iiprop=url|mime&iiurlwidth=1920&gsrsearch={urllib.parse.quote('filetype:bitmap ' + query)}")
            pages = requests.get(api, headers=UA, timeout=20).json().get("query", {}).get("pages", {})
            cands = [p for p in pages.values() if p.get("imageinfo", [{}])[0].get("mime", "").startswith("image/jp")]
            if not cands:
                return {"error": f"Wikimedia Commons 找不到「{query}」的照片"}
            p = sorted(cands, key=lambda p: p.get("index", 99))[0]
            url, title = p["imageinfo"][0].get("thumburl") or p["imageinfo"][0]["url"], p["title"]
        # upload.wikimedia.org 會對 requests 套件回 429，改用標準函式庫 urllib 下載；遇到限流（429）就退避重試
        content = None
        for wait in (0, 5, 15, 30):
            time.sleep(wait)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as resp:
                    content = resp.read()
                break
            except urllib.error.HTTPError as e:
                err = e
                if e.code != 429:
                    break
            except Exception as e:
                err = e
                break
        if content is None:
            return {"error": f"下載照片失敗：{err}", "url": url}
        dst = dst.with_suffix(".jpg")
        dst.write_bytes(content)
        return {"source": "web", "query": query, "title": title, "url": url, "path": rel(dst),
                "bytes": len(content), "seconds": round(time.time() - t0, 2)}

    from google.genai import types
    from common.llm import client, resolve, LOG
    model = resolve("image")
    data = None
    err = None
    try:
        if model.startswith("imagen"):
            r = client().models.generate_images(model=model, prompt=query,
                                                config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio=aspect_ratio))
            data = r.generated_images[0].image.image_bytes
        else:
            cfg = dict(response_modalities=["IMAGE", "TEXT"])
            try:
                cfg["image_config"] = types.ImageConfig(aspect_ratio=aspect_ratio)
            except Exception:
                pass
            r = client().models.generate_content(model=model, contents=query, config=types.GenerateContentConfig(**cfg))
            for part in r.candidates[0].content.parts:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    data = part.inline_data.data
                    break
        LOG.calls += 1
    except Exception as e:
        err = str(e)[:300]
    if data is None:
        return {"error": f"AI 繪圖失敗（{model}）：{err or '沒有回傳影像'}"}
    from PIL import Image
    Image.open(io.BytesIO(data)).convert("RGB").save(dst)
    w, h = Image.open(dst).size
    return {"source": "ai", "model": model, "prompt": query, "path": rel(dst), "size": [w, h],
            "seconds": round(time.time() - t0, 2)}


# 10. Text-to-Speech ---------------------------------------------------------
def _write_wav(path, pcm: bytes, rate=24000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)


def wav_seconds(path) -> float:
    with wave.open(str(path)) as w:
        return round(w.getnframes() / w.getframerate(), 2)


def text_to_speech(text: str, output: str | None = None, voice: str = "Kore", engine: str = "gemini") -> dict:
    dst = ws_path(output or f"audio/tts_{int(time.time() * 1000)}.wav")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    used, err = engine, None
    if engine == "gemini":
        try:
            from google.genai import types
            from common.llm import client, resolve, LOG
            model = resolve("tts")
            cfg = types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))))
            for attempt in range(6):
                try:
                    # 只送要念的文字：若加上「用…口音朗讀：」之類的指示，模型有時會把指示本身也念出來
                    r = client().models.generate_content(model=model, contents=text, config=cfg)
                    break
                except Exception as e:  # 免費方案 TTS 每分鐘次數很少：429 時依建議秒數等待重試（每日額度用完就放棄）
                    m = re.search(r"retry in ([\d.]+)s", str(e))
                    if "429" not in str(e) or attempt == 5 or (m and float(m.group(1)) > 120):
                        raise
                    time.sleep(max(20.0, float(m.group(1)) + 1 if m else 20.0))
            LOG.calls += 1
            pcm = r.candidates[0].content.parts[0].inline_data.data
            _write_wav(dst, pcm)
            used = model
        except Exception as e:
            err = str(e)[:200]
            engine = "gtts"
    if engine == "gtts":  # 備援 1：gTTS（Google 翻譯的語音，免金鑰；Gemini TTS 免費方案每天只有 10 次）
        try:
            import soundfile as sf
            from gtts import gTTS
            mp3 = dst.with_suffix(".mp3")
            gTTS(text, lang="zh-TW").save(str(mp3))
            data, sr = sf.read(str(mp3))
            sf.write(str(dst), data, sr, subtype="PCM_16")
            mp3.unlink(missing_ok=True)
            used = "gTTS (fallback)"
        except Exception as e:
            err = f"{err}｜gTTS 也失敗：{str(e)[:120]}"
            engine = "espeak"
    if engine == "espeak":  # 備援 2：離線 espeak-ng
        if not shutil.which("espeak-ng"):
            return {"error": f"Gemini TTS 與 gTTS 都失敗，且沒有 espeak-ng：{err}"}
        subprocess.run(["espeak-ng", "-v", "cmn", "-s", "165", "-w", str(dst), text], check=True)
        used = "espeak-ng (offline)"
    out = {"engine": used, "text": text, "audio": rel(dst), "audio_seconds": wav_seconds(dst),
           "seconds": round(time.time() - t0, 2)}
    if err:
        out["fallback_reason"] = err
    return out


# 11. Speech-to-Text ---------------------------------------------------------
def speech_to_text(audio: str, language: str = "zh-TW") -> dict:
    from google.genai import types
    from common.llm import client, resolve, LOG
    p = ws_path(audio)
    mime = {"wav": "audio/wav", "mp3": "audio/mp3", "m4a": "audio/mp4", "ogg": "audio/ogg", "webm": "audio/webm",
            "flac": "audio/flac"}.get(p.suffix.lower().lstrip("."), "audio/wav")
    t0 = time.time()
    model = resolve("main")
    r = client().models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=p.read_bytes(), mime_type=mime),
                  f"請把這段語音逐字轉寫成文字（語言：{language}，中文請用繁體字）。只輸出轉寫內容，不要加任何說明。"],
        config=types.GenerateContentConfig(temperature=0))
    LOG.calls += 1
    text = (r.text or "").strip()
    out = {"engine": model, "audio": audio, "text": text, "seconds": round(time.time() - t0, 2)}
    if p.suffix.lower() == ".wav":
        out["audio_seconds"] = wav_seconds(p)
    return out


TOOLS = [
    Tool(9, "get_photo", get_photo,
         "取得照片：source='ai' 用 AI 繪圖模型依描述生成照片；source='web' 從網路下載（query 是網址就直接下載，否則到 Wikimedia Commons 搜尋）",
         {"query": "照片描述（AI 繪圖提示詞，建議英文）或搜尋關鍵字/網址", "source": "ai 或 web", "output": "輸出路徑，可省略",
          "aspect_ratio": "長寬比，預設 16:9"},
         {"query": "Shennong Street night", "source": "web"}, expensive=True),
    Tool(10, "text_to_speech", text_to_speech, "文字轉語音（Text-to-Speech），輸出 wav 檔，讓 Agent 能「說話」",
         {"text": "要念出來的文字", "output": "輸出 wav 路徑，可省略", "voice": "聲音名稱，預設 Kore"},
         {"text": "拼接完成了！"}, expensive=True),
    Tool(11, "speech_to_text", speech_to_text, "語音轉文字（Speech-to-Text），把使用者的錄音檔轉成文字",
         {"audio": "workspace 內的音檔路徑（wav/mp3/m4a/webm）", "language": "語言，預設 zh-TW"},
         {"audio": "audio/question.wav"}, expensive=True),
]
