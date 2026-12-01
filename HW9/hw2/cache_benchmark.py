"""作業二 進階(10)：同樣的問題，比較「無快取」與「有快取」的速度與表現。

實驗設計：
- 問題 Q：作業二的「取得照片 → 分析 → CLAHE → Canny」任務（含上網取得照片，最慢的一步）。
  （Gemini 繪圖模型在免費方案的配額為 0，所以照片改從 Wikimedia Commons 取得）
- 無快取：連續問 3 次 Q，每次都重新呼叫 LLM 並重新下載照片。
- 有快取：清空快取後連續問 3 次 Q（第 1 次是冷啟動，第 2、3 次命中快取）。
- 語意快取：換句話問（paraphrase）以及一個不同的問題（對照組），檢查相似度門檻是否只讓同義問題命中。
記錄：總時間、實際 API 呼叫數（LLM + 影像生成）、tokens、每次產生的照片 hash、最終答案是否一致。
"""
import hashlib
import json
import os
import time

from common.cache import Cache, embed
from common.capture import capture
from common.llm import LLM, LOG, ROOT
from common.react import ReActAgent
from common.render import DOCS, screenshot, shot_terminal
from hw2.run_react_tasks import PERSONA, TASKS
from tools.registry import WS, build

OUT = ROOT / "results" / "hw2"
N = int(os.environ.get("N", "3"))
Q = TASKS["photo"][1]
PARA = "可以從網路抓一張台南神農街的夜景照嗎（英文關鍵字 Shennong Street night）？檢查看看會不會太暗、對比夠不夠，太暗的話用 CLAHE 拉亮，再拿拉亮後的圖跑 Canny 找邊緣，最後用數字告訴我前後亮度、對比差多少，還有邊緣像素比例。"
OTHER = "幫我上網找一張白天的台北 101 照片（關鍵字 Taipei 101 day），然後轉成灰階並做 Canny 邊緣偵測，告訴我邊緣像素比例。"


def make_agent(cache):
    reg = build(9)
    full = build(11)
    reg.tools = {k: v for k, v in full.tools.items() if k not in ("text_to_speech", "speech_to_text")}
    reg.cache = cache
    llm = LLM("main")
    llm.cache = cache
    return ReActAgent(llm, reg, technique="plan", persona=PERSONA, verbose=False), reg


def photo_hash(reg):
    """這一輪 get_photo 實際取得的照片的 md5（用來確認快取前後拿到的是同一張照片）。"""
    paths = [e["path"] for e in reg.log if e["tool"] == "get_photo" and e.get("path")]
    if not paths:
        return None
    p = WS / paths[-1]
    return hashlib.md5(p.read_bytes()).hexdigest()[:10] if p.exists() else None


def one_run(label, cache, q=Q):
    agent, reg = make_agent(cache)
    s0 = LOG.snapshot()
    t0 = time.time()
    tr = agent.run(q)
    dt = time.time() - t0
    s1 = LOG.snapshot()
    gp = [e for e in reg.log if e["tool"] == "get_photo"]
    row = dict(setting=label, seconds=round(dt, 2), api_calls=s1["calls"] - s0["calls"],
               llm_cache_hits=s1["cached"] - s0["cached"],
               tool_cache_hits=sum(e["cached"] for e in reg.log), image_gen_calls=sum(not e["cached"] for e in gp),
               tokens=(s1["in_tokens"] - s0["in_tokens"]) + (s1["out_tokens"] - s0["out_tokens"]),
               steps=len(tr.steps), photo_md5=photo_hash(reg), answer=tr.final_answer)
    print(json.dumps({k: v for k, v in row.items() if k != "answer"}, ensure_ascii=False))
    print("   Final Answer:", (tr.final_answer or "")[:160].replace("\n", " "), "…")
    return row


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with capture("python -m hw2.cache_benchmark") as buf:
        print(f"問題 Q：{Q}\n")
        print("==== 1) 無快取：同一個問題問", N, "次 ====")
        for i in range(1, N + 1):
            rows.append(one_run(f"無快取 #{i}", None))
        cache = Cache(namespace="bench")
        cache.clear()
        print("\n==== 2) 有快取（清空後）：同一個問題問", N, "次 ====")
        for i in range(1, N + 1):
            rows.append(one_run(f"有快取 #{i}" + ("（冷啟動）" if i == 1 else ""), cache))

        print("\n==== 3) 語意快取：換句話問 / 不同問題 ====")
        sem = Cache(namespace="bench-sem")
        sem.clear()
        sem.sem_put(Q, embed(Q), rows[N]["answer"])  # 存入有快取第 1 次的答案
        for label, q in [("同義改寫", PARA), ("不同問題（對照組）", OTHER)]:
            t0 = time.time()
            v = embed(q)
            # 門檻 0.95：實測同義改寫約 0.976、不同問題約 0.914（0.90 會把不同問題誤判為命中）
            hit = sem.sem_get(v, threshold=0.95)
            import numpy as np
            qv = embed(Q)
            sim = float(np.dot(v, qv) / np.linalg.norm(v) / np.linalg.norm(qv))
            print(f"[{label}] 與 Q 的 cosine 相似度 = {sim:.4f} → {'命中，直接回答' if hit else '未命中，交給 Agent 重新執行'}"
                  f"（判斷耗時 {time.time() - t0:.2f}s）")
            rows.append(dict(setting=f"語意快取：{label}", similarity=round(sim, 4), hit=bool(hit),
                             seconds=round(time.time() - t0, 2)))
    (OUT / "cache_benchmark.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    shot_terminal(buf.getvalue(), "hw2_cache_log", "作業二進階：快取前後比較（實際執行紀錄）")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
    runs = [r for r in rows if "photo_md5" in r]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab = [r["setting"].replace("（冷啟動）", "\n(冷啟動)") for r in runs]
    col = ["#c0504d"] * N + ["#4f81bd"] * N
    ax[0].bar(lab, [r["seconds"] for r in runs], color=col)
    ax[0].set_title("每次回答耗時（秒）")
    ax[1].bar(lab, [r["api_calls"] for r in runs], color=col)
    ax[1].set_title("實際 API 呼叫次數（LLM + 取得照片）")
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
        for c in a.containers:
            a.bar_label(c, fmt="%.1f")
    plt.tight_layout()
    plt.savefig(DOCS / "hw2_cache_chart.png", dpi=130)
    import pandas as pd
    df = pd.DataFrame(runs).drop(columns=["answer"])
    df.to_csv(OUT / "cache_benchmark.csv", index=False)
    print(df.to_string())
