"""準備影像拼接用的測試照片。

優先使用 data/stitch_user/ 內你自己拍的照片（相鄰照片要有 30% 以上重疊，依左到右命名排序）。
沒有的話：用第 9 個 Function（get_photo，source="web"）從 Wikimedia Commons 下載一張寬幅全景照
（Gemini 繪圖模型在免費方案的配額為 0，所以改成上網取得；仍保留 AI 繪圖作為備案），
再模擬「拿相機由左向右轉動拍 3 張」：每張取 45% 重疊的區域，並加上不同的透視變形、旋轉、曝光差異，
讓拼接演算法必須真的靠特徵點配對 + 單應性估計才能拼回來（不是單純把切片接回去）。
"""
import shutil
import sys

import cv2
import numpy as np

from common.llm import ROOT
from tools.media import get_photo
from tools.registry import WS

# 2019 Huoshan Biyun Temple panorama（台南火山碧雲寺，CC BY-SA，Wikimedia Commons），原圖 9600x2160
# Wikimedia 只允許標準縮圖寬度（…960/1280/1920/3840，見 https://w.wiki/GHai），抓原圖會被限流（429）
WEB_URL = ("https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/2019_Huoshan_Biyun_Temple_panorama.jpg/"
           "1920px-2019_Huoshan_Biyun_Temple_panorama.jpg")
PROMPT = ("A wide panoramic photograph of a traditional Taiwanese old street in Tainan at dusk, red lanterns, "
          "shop signs, tiled roofs, many textured details, realistic DSLR photo")


def warp(view, k):
    h, w = view.shape[:2]
    rng = np.random.default_rng(k)
    d = 0.04 * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(view, H, (w, h), borderMode=cv2.BORDER_REFLECT)
    gain = [0.92, 1.0, 1.08][k % 3]
    return np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    dst = WS / "stitch"
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    user = sorted((ROOT / "data" / "stitch_user").glob("*.[jp][pn]g")) if (ROOT / "data" / "stitch_user").exists() else []
    if user:
        for i, p in enumerate(user, 1):
            shutil.copy(p, dst / f"view{i}{p.suffix}")
        print("使用自己拍的照片：", [p.name for p in user])
        sys.exit()
    try:
        r = get_photo(WEB_URL, source="web", output="stitch/source_wide.jpg")
    except Exception as e:
        r = {"error": f"上網取得失敗：{e}"}
    print(r)
    if "error" in r:
        r = get_photo(PROMPT, source="ai", output="stitch/source_wide.png", aspect_ratio="21:9")
        print(r)
    if "error" in r:
        sys.exit("取得照片失敗，請把自己拍的照片放到 data/stitch_user/ 再重跑")
    img = cv2.imread(str(WS / r["path"]))
    if img.shape[1] > 3200:
        img = cv2.resize(img, (3200, round(img.shape[0] * 3200 / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(WS / r["path"]), img)
    h, w = img.shape[:2]
    vw = int(w * 0.45)
    starts = [0, (w - vw) // 2, w - vw]
    for k, x in enumerate(starts, 1):
        v = warp(img[:, x:x + vw], k)
        cv2.imwrite(str(dst / f"view{k}.png"), v)
        print(f"view{k}.png  x={x}~{x + vw}  ({vw}x{h})")
    print("相鄰重疊比例約", round(1 - (starts[1] - starts[0]) / vw, 2))
