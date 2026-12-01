"""作業一的任務與自動評分條件（標準答案由 Python 直接算，不靠 LLM）。"""
import re
from tools.registry import WS

GT_A_FRAME = 1920 * 1080 * 3                     # 6,220,800 bytes
GT_A_GIB = GT_A_FRAME * 30 * 600 / 1024 ** 3     # 104.28 GiB
GT_C_BYTES = 1920 * 1080                         # 2,073,600 bytes
GT_C_MIB = GT_C_BYTES / 1024 ** 2                # 1.98 MiB


def _num_in(text, value, tol=0.01):
    for s in re.findall(r"\d[\d,]*\.?\d*", text or ""):
        try:
            v = float(s.replace(",", ""))
        except ValueError:
            continue
        if abs(v - value) <= tol * max(1, abs(value)):
            return True
    return False


def check_A(tr):
    a = tr.final_answer or ""
    return _num_in(a, GT_A_FRAME) and _num_in(a, GT_A_GIB)


def check_B(tr, filename=None):
    files = sorted((WS / "notes").glob("*.md"), key=lambda p: p.stat().st_mtime) if (WS / "notes").exists() else []
    if not files:
        return False
    t = files[-1].read_text(encoding="utf-8")
    return ("非極大值" in t or "Non-Maximum" in t) and ("滯後" in t or "hysteresis" in t.lower()) and bool(re.search(r"20\d\d-\d\d-\d\d|20\d\d 年", t))


def check_C(tr):
    p = WS / "notes" / "storage.md"
    if not p.exists():
        return False
    t = p.read_text(encoding="utf-8") + (tr.final_answer or "")
    return _num_in(t, GT_C_BYTES) and _num_in(t, GT_C_MIB, tol=0.01) and bool(re.search(r"20\d\d-\d\d-\d\d", t))


TASKS = {
    "A": dict(name="任務 A：影片儲存空間估算（calculator + unit_convert）", check=check_A, asks=[
        "一張 1920×1080、每個像素 24-bit 的彩色影像，未壓縮是多少 bytes？如果以 30 fps 錄影 10 分鐘且完全不壓縮，總共是多少 GiB？",
        "我想用手機錄 1080p 的影片，假設每一格都是 24 位元 RGB 而且完全不壓縮，每秒 30 格、錄個十分鐘，大概會吃掉幾 GiB？順便跟我說單張畫面有多大。",
    ]),
    "B": dict(name="任務 B：Canny 複習筆記（search_notes + get_datetime + save_note）", check=check_B, asks=[
        "請查詢課堂筆記中 Canny 邊緣偵測的四個步驟，加上現在的台北日期時間，整理成一份筆記並存成 canny.md。",
        "明天要考 Canny 了，幫我從上課筆記把它的流程抓出來做成一張複習小抄存檔，記得標註是什麼時候整理的。",
    ]),
    "C": dict(name="任務 C：五個 Function 全用上（Prompting 比較用）", check=check_C, asks=[
        "請先查課堂筆記中「一張 1920×1080 的 8 位元灰階影像未壓縮大約需要多少儲存空間」，再用計算機精確算出 bytes，"
        "換算成 MiB，最後附上現在的台北日期時間，把結果存成筆記 storage.md。",
    ]),
}
