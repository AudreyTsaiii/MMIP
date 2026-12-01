"""作業二 基礎(3)：直接呼叫 3 個影像處理 Function（6 image_info、7 image_filter、8 stitch_images）並截圖。
另外輸出一張前後對照圖（docs/hw2_functions_visual.png）。"""
import json
import cv2
import numpy as np

from common.capture import capture
from common.render import DOCS, shot_terminal
from tools.registry import WS, build

if __name__ == "__main__":
    reg = build(8)
    src = "stitch/view1.png"
    calls = [("image_info", {"path": src}),
             ("image_filter", {"path": src, "operation": "clahe", "params": {"clip_limit": 2.5}}),
             ("image_filter", {"path": src, "operation": "canny"}),
             ("image_filter", {"path": src, "operation": "gamma", "params": {"gamma": 0.7}}),
             ("stitch_images", {"paths": ["stitch/view1.png", "stitch/view2.png", "stitch/view3.png"],
                                "output": "out/demo_panorama.png"})]
    outs = []
    with capture("python -m hw2.demo_image_functions") as buf:
        for name, args in calls:
            print(f">>> {name}({json.dumps(args, ensure_ascii=False)})")
            r = reg.call(name, args)
            outs.append(r)
            print(json.dumps(r, ensure_ascii=False, indent=1))
            print()
    shot_terminal(buf.getvalue(), "hw2_functions", "作業二：直接呼叫 3 個影像處理 Function")

    def load(p, h=260):
        im = cv2.imread(str(WS / p))
        if im.ndim == 2 or im.shape[2] == 1:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))

    def label(im, t):
        im = im.copy()
        cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(im, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return im

    row1 = np.hstack([label(load(src), "original"), label(load(outs[1]["output"]), "CLAHE"),
                      label(load(outs[2]["output"]), "Canny"), label(load(outs[3]["output"]), "gamma 0.7")])
    views = np.hstack([label(load(f"stitch/view{i}.png", 200), f"view{i}") for i in (1, 2, 3)])
    pano = label(load(outs[4]["output"], 260), "stitch_images -> panorama")
    W = max(row1.shape[1], views.shape[1], pano.shape[1])
    pad = lambda im: cv2.copyMakeBorder(im, 4, 4, 0, W - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(DOCS / "hw2_functions_visual.png"), np.vstack([pad(row1), pad(views), pad(pano)]))
