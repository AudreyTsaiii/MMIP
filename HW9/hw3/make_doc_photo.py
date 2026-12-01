"""產生作業三用的「手機斜拍文件照片」（若你有自己拍的講義照片，直接放到 workspace/doc_photo.jpg 即可取代）。

做法：用講義文字排版成一頁 A4（已知共有幾行文字 → 之後可驗證 Agent 自寫程式數行數是否正確），
貼到木紋桌面背景上，再加透視變形、陰影漸層、曝光不足、雜訊與些微模糊，模擬手機在室內斜拍。
"""
import json
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common.llm import ROOT
from tools.registry import WS

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
TEXT = (ROOT / "data" / "kb_image_processing.md").read_text(encoding="utf-8").split("## [D06] 邊緣偵測\n")[1].split("\n\n")[0]

if __name__ == "__main__":
    W, H = 1240, 1754
    page = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(page)
    title = ImageFont.truetype(FONT, 54)
    body = ImageFont.truetype(FONT, 34)
    d.text((100, 110), "數位影像處理｜邊緣偵測講義", font=title, fill="black")
    y, lines = 240, 1
    for para in TEXT.split("。"):
        if not para.strip():
            continue
        for ln in textwrap.wrap(para.strip() + "。", 30):
            d.text((100, y), ln, font=body, fill=(20, 20, 20))
            y += 58
            lines += 1
        y += 24
    page = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

    rng = np.random.default_rng(7)
    BW, BH = 1800, 2200
    xs = np.linspace(0, 30, BW)[None, :] + 4 * np.sin(np.linspace(0, 6, BH))[:, None]
    grain = (np.sin(xs) * 0.5 + 0.5) * 40 + rng.normal(0, 6, (BH, BW))
    bg = np.stack([60 + grain * 0.5, 100 + grain * 0.8, 150 + grain], -1).clip(0, 255).astype(np.uint8)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[330, 230], [1460, 330], [1560, 1960], [210, 1850]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (BW, BH))
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (BW, BH))
    photo = np.where(mask[..., None] > 0, warped, bg)
    gx = np.linspace(0.55, 1.0, BW)[None, :] * np.linspace(1.0, 0.7, BH)[:, None]  # 陰影漸層
    photo = (photo.astype(np.float32) * gx[..., None] * 0.62)  # 曝光不足
    photo[..., 0] *= 0.85  # 室內燈偏暖（藍色較弱）
    photo += rng.normal(0, 7, photo.shape)
    photo = cv2.GaussianBlur(photo.clip(0, 255).astype(np.uint8), (3, 3), 0)
    photo = cv2.resize(photo, (1200, 1467))
    cv2.imwrite(str(WS / "doc_photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    gt = {"text_lines": lines, "true_corners_in_1200px": (dst * 1200 / 1800).round(1).tolist()}
    (WS / "doc_photo_groundtruth.json").write_text(json.dumps(gt, ensure_ascii=False))
    print("workspace/doc_photo.jpg", gt)
