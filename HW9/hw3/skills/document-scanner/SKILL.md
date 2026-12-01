---
name: document-scanner
description: Turn a phone photo of a paper document (tilted, perspective-distorted, unevenly lit) into a flat, top-down "scanned" image. Use when the user wants to scan, flatten, deskew or rectify a photographed document, receipt, worksheet or whiteboard, e.g. "把這張拍歪的講義轉成掃描檔".
---

# Document Scanner（文件掃描校正）

把手機斜拍的文件照片變成正面、平整、背景乾淨的掃描檔。

## 步驟
1. 執行 `python <skill_dir>/scripts/scan_document.py <輸入影像> <輸出影像> [--mode bw|color|gray]`
   - 流程：縮圖 → 灰階 + 高斯模糊 → Canny 邊緣 → 形態學閉運算 → 找最大的四邊形輪廓（approxPolyDP）
     → 四個角點排序（左上、右上、右下、左下）→ 透視轉換（getPerspectiveTransform + warpPerspective）
     → 依 `--mode` 做背景校正：`bw` = 自適應門檻黑白掃描（預設），`gray` = 除以背景亮度的灰階，`color` = 保留彩色
   - 輸出 JSON：`corners`（原圖座標）、`output_size`、`page_area_ratio`、`mode`
2. 若 JSON 有 `error: "no_quad_found"`，代表找不到文件四邊形：請建議使用者重拍（文件四個角都要入鏡、背景與紙張要有對比），
   **不要**自行亂猜角點。
3. 回報輸出檔路徑、偵測到的四個角點與輸出尺寸。

## 注意
- 這個 Skill 只負責「幾何校正 + 掃描化」。不做 OCR、不數行數、不做版面分析；這些需求要另外處理。
- 腳本只依賴 `opencv-python` 與 `numpy`。
