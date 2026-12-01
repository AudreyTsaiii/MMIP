"""作業二：3 個影像處理 Function（Function 6–8），與作業一的 5 個都不同。"""
from __future__ import annotations

import cv2
import numpy as np

from tools.registry import Tool, rel, ws_path


def _read(path: str):
    img = cv2.imread(str(ws_path(path)), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"讀不到影像 {path}")
    return img


def _stats(img) -> dict:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel() / g.size
    b, gr, r = (cv2.mean(img)[:3] if img.ndim == 3 else (g.mean(),) * 3)
    return {
        "width": int(img.shape[1]), "height": int(img.shape[0]),
        "channels": 1 if img.ndim == 2 else int(img.shape[2]),
        "brightness_mean": round(float(g.mean()), 1),  # 0~255
        "contrast_std": round(float(g.std()), 1),
        "sharpness_laplacian_var": round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),
        "dark_pixel_ratio": round(float(hist[:50].sum()), 3),
        "bright_pixel_ratio": round(float(hist[206:].sum()), 3),
        "mean_bgr": [round(b, 1), round(gr, 1), round(r, 1)],
    }


# 6. 影像分析 -----------------------------------------------------------------
def image_info(path: str) -> dict:
    img = _read(path)
    s = _stats(img)
    hint = []
    if s["brightness_mean"] < 80:
        hint.append("偏暗，可考慮 clahe 或 gamma(<1)")
    if s["contrast_std"] < 40:
        hint.append("對比偏低，可考慮 clahe")
    if s["sharpness_laplacian_var"] < 100:
        hint.append("偏模糊，可考慮 sharpen")
    return {"path": path, **s, "hints": hint or ["品質正常"]}


# 7. 影像濾波／增強／幾何處理 ---------------------------------------------------
OPS = ["grayscale", "gaussian_blur", "median_blur", "canny", "clahe", "sharpen", "denoise", "gamma",
       "resize", "rotate", "crop", "flip", "sepia"]


def image_filter(path: str, operation: str, params: dict | None = None, output: str | None = None) -> dict:
    p = dict(params or {})
    img = _read(path)
    before = _stats(img)
    op = operation.lower()
    if op == "grayscale":
        out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif op == "gaussian_blur":
        k = int(p.get("ksize", 5)) | 1
        out = cv2.GaussianBlur(img, (k, k), float(p.get("sigma", 0)))
    elif op == "median_blur":
        out = cv2.medianBlur(img, int(p.get("ksize", 5)) | 1)
    elif op == "canny":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 1.4)
        lo, hi = p.get("low"), p.get("high")
        if lo is None or hi is None:  # 自動門檻：以中位數為基準
            m = float(np.median(g))
            lo, hi = int(max(0, 0.66 * m)), int(min(255, 1.33 * m))
        out = cv2.Canny(g, int(lo), int(hi))
        p.update(low=int(lo), high=int(hi))
    elif op == "clahe":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        cl = cv2.createCLAHE(clipLimit=float(p.get("clip_limit", 2.0)), tileGridSize=(int(p.get("tile", 8)),) * 2)
        lab[..., 0] = cl.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elif op == "sharpen":
        a = float(p.get("amount", 1.0))
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        out = cv2.addWeighted(img, 1 + a, blur, -a, 0)
    elif op == "denoise":
        out = cv2.fastNlMeansDenoisingColored(img, None, float(p.get("h", 7)), float(p.get("h", 7)), 7, 21)
    elif op == "gamma":
        gm = float(p.get("gamma", 0.6))
        lut = np.array([((i / 255.0) ** gm) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(img, lut)
    elif op == "resize":
        if "width" in p:
            w = int(p["width"]); h = int(p.get("height", round(img.shape[0] * w / img.shape[1])))
        else:
            sc = float(p.get("scale", 0.5)); w, h = int(img.shape[1] * sc), int(img.shape[0] * sc)
        out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    elif op == "rotate":
        ang = float(p.get("angle", 90))
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
        out = cv2.warpAffine(img, M, (nw, nh))
    elif op == "crop":
        h, w = img.shape[:2]
        # 支援像素或比例（0~1）
        def conv(v, full):
            v = float(v); return int(v * full) if v <= 1.0 else int(v)
        x0, x1 = conv(p.get("x0", 0), w), conv(p.get("x1", w), w)
        y0, y1 = conv(p.get("y0", 0), h), conv(p.get("y1", h), h)
        out = img[y0:y1, x0:x1]
    elif op == "flip":
        out = cv2.flip(img, {"horizontal": 1, "vertical": 0}.get(p.get("direction", "horizontal"), 1))
    elif op == "sepia":
        k = np.array([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]])
        out = np.clip(cv2.transform(img.astype(np.float32), k), 0, 255).astype(np.uint8)
    else:
        return {"error": f"不支援的 operation：{operation}，可用：{', '.join(OPS)}"}
    stem = ws_path(path).stem
    dst = ws_path(output or f"out/{stem}_{op}.png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out)
    res = {"input": path, "operation": op, "params": p, "output": rel(dst), "before": before, "after": _stats(out)}
    if op == "canny":
        res["edge_pixel_ratio"] = round(float((out > 0).mean()), 4)
    return res


# 8. 影像拼接（Image Stitching） ---------------------------------------------
def stitch_images(paths: list, output: str = "out/panorama.png", mode: str = "panorama") -> dict:
    if isinstance(paths, str):
        paths = [s.strip() for s in paths.split(",")]
    imgs = [_read(p) for p in paths]
    if len(imgs) < 2:
        return {"error": "至少需要 2 張影像"}
    # 先計算相鄰影像的 ORB 特徵配對數，讓 Agent 知道重疊程度
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = []
    for a, b, pa, pb in zip(imgs, imgs[1:], paths, paths[1:]):
        ka, da = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
        kb, db = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
        good = 0
        if da is not None and db is not None:
            for m in bf.knnMatch(da, db, k=2):
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                    good += 1
        pairs.append({"pair": f"{pa} ↔ {pb}", "keypoints": [len(ka), len(kb)], "good_matches(ratio<0.75)": good})
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA if mode == "panorama" else cv2.Stitcher_SCANS)
    status, pano = st.stitch(imgs)
    names = {0: "OK", 1: "ERR_NEED_MORE_IMGS（重疊或特徵點不足）", 2: "ERR_HOMOGRAPHY_EST_FAIL", 3: "ERR_CAMERA_PARAMS_ADJUST_FAIL"}
    if status != 0:
        return {"error": f"拼接失敗：{names.get(status, status)}", "pairs": pairs,
                "suggestion": "可改用 mode='scans'，或確認相鄰影像有 30% 以上重疊"}
    # 去掉拼接後的黑邊
    g = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 0)
    pano = pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    dst = ws_path(output)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), pano)
    return {"inputs": paths, "mode": mode, "status": "OK", "pairs": pairs, "output": rel(dst),
            "panorama_size": [int(pano.shape[1]), int(pano.shape[0])]}


TOOLS = [
    Tool(6, "image_info", image_info, "分析影像：尺寸、平均亮度、對比、清晰度(Laplacian 變異數)、暗部比例，並給出建議處理",
         {"path": "workspace 內的影像路徑"}, {"path": "photo.png"}),
    Tool(7, "image_filter", image_filter,
         "對影像做一種處理並存檔，operation 可為 " + "/".join(OPS) +
         "；params 例：clahe{clip_limit}, gamma{gamma}, canny{low,high}(省略則自動門檻), resize{scale 或 width}, rotate{angle}, crop{x0,y0,x1,y1}(像素或 0~1 比例)",
         {"path": "輸入影像", "operation": "處理名稱", "params": "參數 dict，可省略", "output": "輸出路徑，可省略"},
         {"path": "photo.png", "operation": "clahe", "params": {"clip_limit": 2.0}}, expensive=True),
    Tool(8, "stitch_images", stitch_images, "影像拼接：以特徵點配對 + 單應性估計，把多張有重疊的照片拼成全景圖，並回報每對影像的特徵配對數",
         {"paths": "依左到右順序的影像路徑 list", "output": "輸出路徑，可省略", "mode": "panorama 或 scans（平面/掃描）"},
         {"paths": ["a.png", "b.png", "c.png"], "output": "out/panorama.png"}, expensive=True),
]
