"""依檢測結果自動修正。用法：python auto_fix.py <input> <output>"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from inspect_image import diagnose, metrics  # noqa: E402


def white_balance(img):
    f = img.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    return np.clip(f * (m.mean() / m), 0, 255).astype(np.uint8)


def fix(img, plan, m):
    for step in plan:
        if step == "white_balance":
            img = white_balance(img)
        elif step == "denoise":
            img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
        elif step == "gamma":
            target = 128.0
            gm = np.log(target / 255) / np.log(max(m["brightness"], 1) / 255)
            lut = np.array([((i / 255) ** gm) * 255 for i in range(256)], np.uint8)
            img = cv2.LUT(img, lut)
        elif step == "clahe":
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[..., 0] = cv2.createCLAHE(2.5, (8, 8)).apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        elif step == "unsharp":
            img = cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 2), -0.8, 0)
    return img


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    img = cv2.imread(src)
    m0 = metrics(img)
    issues, plan = diagnose(m0)
    out = fix(img, plan, m0)
    cv2.imwrite(dst, out)
    m1 = metrics(out)
    print(json.dumps({"input": src, "output": dst, "applied": plan, "issues_before": issues,
                      "before": m0, "after": m1, "issues_after": diagnose(m1)[0]}, ensure_ascii=False, indent=1))
