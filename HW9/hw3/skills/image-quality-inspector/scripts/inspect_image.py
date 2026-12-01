"""影像品質檢測：輸出 JSON。用法：python inspect_image.py <image>"""
import json
import sys

import cv2
import numpy as np


def metrics(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 雜訊：對灰階做 Haar 小波的對角高頻係數，以 MAD/0.6745 估計 sigma
    f = g.astype(np.float32)
    h, w = f.shape[0] // 2 * 2, f.shape[1] // 2 * 2
    f = f[:h, :w]
    hh = (f[0::2, 0::2] - f[0::2, 1::2] - f[1::2, 0::2] + f[1::2, 1::2]) / 2
    noise = float(np.median(np.abs(hh)) / 0.6745)
    return {
        "width": int(img.shape[1]), "height": int(img.shape[0]),
        "brightness": round(float(g.mean()), 1),
        "contrast": round(float(g.std()), 1),
        "sharpness": round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),
        "noise_sigma": round(noise, 2),
        "color_cast": {"a": round(float(lab[..., 1].mean() - 128), 1), "b": round(float(lab[..., 2].mean() - 128), 1)},
    }


def diagnose(m):
    issues, plan = [], []
    cc = m["color_cast"]
    if max(abs(cc["a"]), abs(cc["b"])) > 6:
        issues.append(f"偏色（a*={cc['a']}, b*={cc['b']}）"); plan.append("white_balance")
    if m["noise_sigma"] > 6:
        issues.append(f"雜訊偏高（sigma={m['noise_sigma']}）"); plan.append("denoise")
    if m["brightness"] < 90:
        issues.append(f"曝光不足（brightness={m['brightness']}）"); plan.append("gamma")
    elif m["brightness"] > 170:
        issues.append(f"過曝（brightness={m['brightness']}）"); plan.append("gamma")
    if m["contrast"] < 45:
        issues.append(f"對比不足（contrast={m['contrast']}）"); plan.append("clahe")
    if m["sharpness"] < 120:
        issues.append(f"清晰度不足（sharpness={m['sharpness']}）"); plan.append("unsharp")
    return issues or ["未發現明顯問題"], plan


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(json.dumps({"error": f"cannot read {sys.argv[1]}"}))
    m = metrics(img)
    issues, plan = diagnose(m)
    print(json.dumps({"image": sys.argv[1], **m, "issues": issues, "fix_plan": plan}, ensure_ascii=False, indent=1))
