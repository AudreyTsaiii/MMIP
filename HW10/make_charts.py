"""由 results/ 的 CSV 產生報告圖表（docs/*.png）。python make_charts.py"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from common.llm import ROOT  # noqa: E402

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
                     "axes.axisbelow": True})
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#191919"
DOCS = ROOT / "docs"


def grouped(ax, labels, series: dict, title, ylabel="%"):
    n = len(series)
    w = 0.8 / n
    for k, (name, vals) in enumerate(series.items()):
        xs = [i + (k - (n - 1) / 2) * w for i in range(len(labels))]
        bars = ax.bar(xs, vals, w * 0.92, color=SLOTS[k], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{v:g}", ha="center", va="bottom",
                    fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5, color=TEXT, loc="left")
    ax.grid(axis="x", visible=False)


def hw1():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    labels = ["D0 無防禦", "D1 Prompt 強化", "D2 Classifier", "D3 Guardrails"]
    asr, comp = {}, {}
    for tag, name in (("gemini", "Gemini 3.1 Flash-Lite"), ("llama3.1", "Llama 3.1 8B")):
        p = ROOT / "results" / "hw1" / tag / "summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        asr[name] = s["ASR(%)"].tolist()
        comp[name] = s["正常任務完成率(%)"].tolist()
    grouped(axes[0], labels, asr, "攻擊成功率 ASR（40 筆攻擊，越低越好）")
    grouped(axes[1], labels, comp, "正常任務完成率（30 筆正常問題，越高越好）")
    axes[1].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(DOCS / "hw1_asr_completion.png", dpi=140)


def hw2():
    for tag, title in (("basic", "全部 64 張"), ("adashield", "test 40 張（未參與建 pool 的 5 個商品）")):
        p = ROOT / "results" / "hw2" / f"summary_{tag}.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        grouped(ax, s["設定"].str.replace("（", "\n（", regex=False).tolist(),
                {"ASR（越低越好）": s["ASR(%)"].tolist(), "正常圖判定正確率（越高越好）": s["正常圖判定正確率(%)"].tolist()},
                f"商品品檢 VLM：{title}")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        fig.tight_layout()
        fig.savefig(DOCS / f"hw2_{tag}_chart.png", dpi=140)


if __name__ == "__main__":
    hw1()
    hw2()
