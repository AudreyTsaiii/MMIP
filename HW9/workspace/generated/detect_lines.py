import cv2
import numpy as np
import json

def detect_lines(image_path, output_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 二值化
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 膨脹以合併文字行
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    
    # 找輪廓
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    lines = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h > 5:  # 過濾雜訊
            lines.append({'y_start': y, 'y_end': y + h})
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    # 依 y 座標排序
    lines.sort(key=lambda x: x['y_start'])
    
    cv2.imwrite(output_path, img)
    print(json.dumps({"count": len(lines), "lines": lines}))

detect_lines('out/scan.png', 'out/lines.png')
