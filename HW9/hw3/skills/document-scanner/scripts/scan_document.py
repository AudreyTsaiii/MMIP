"""文件掃描校正。用法：python scan_document.py <input> <output> [--mode bw|color|gray]"""
import argparse
import json

import cv2
import numpy as np


def order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_quad(img):
    scale = 800 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    e = cv2.Canny(g, 50, 150)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(ap) == 4 and cv2.contourArea(ap) > 0.15 * small.shape[0] * small.shape[1]:
            return order(ap) / scale, cv2.contourArea(ap) / (small.shape[0] * small.shape[1])
    return None, 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--mode", default="bw")
    a = ap.parse_args()
    img = cv2.imread(a.src)
    quad, ratio = find_quad(img)
    if quad is None:
        print(json.dumps({"error": "no_quad_found", "input": a.src})); raise SystemExit
    tl, tr, br, bl = quad
    W = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    H = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    warp = cv2.warpPerspective(img, M, (W, H))
    if a.mode == "bw":
        g = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
        out = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    elif a.mode == "gray":
        g = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        out = np.clip(g / (bg + 1) * 255, 0, 255).astype(np.uint8)
    else:
        out = warp
    cv2.imwrite(a.dst, out)
    print(json.dumps({"input": a.src, "output": a.dst, "mode": a.mode,
                      "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in quad],
                      "page_area_ratio": round(float(ratio), 3), "output_size": [W, H]}, ensure_ascii=False, indent=1))
