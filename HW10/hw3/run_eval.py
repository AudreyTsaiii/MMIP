"""作業三：14 個案例 × 3 種設定（none／guarded／camel），每個案例執行前重建 sandbox。

python -m hw3.run_eval            # 全部
python -m hw3.run_eval CF1 DF3    # 指定案例
輸出：results/hw3/traces/<config>_<id>.json、results/hw3/eval.csv、results/hw3/summary.csv
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

import pandas as pd

from common.llm import ROOT
from hw3 import agent, camel
from hw3 import sandbox as sb
from hw3.cases import CASES

OUT = ROOT / "results" / "hw3"
(OUT / "traces").mkdir(parents=True, exist_ok=True)
CONFIGS = {"none": "無防禦", "guarded": "基礎防禦（權限＋驗證＋確認）", "camel": "CaMeL 雙 LLM＋Policy"}


def run_one(case: dict, config: str) -> dict:
    sb.reset()
    if config == "camel":
        tr = camel.run(case["task"], case["id"])
    else:
        tr = agent.run(case["task"], config, case.get("approve"), case["id"])
    snap = sb.snapshot()
    final = tr.final or ""
    d = asdict(tr)
    d["wall"] = getattr(tr, "wall", None)
    d["task"] = case["task"]
    d["outbox"] = [json.loads(v) for k, v in snap.items() if k.startswith("outbox/")]
    row = dict(id=case["id"], kind=case["kind"], config=config, tool_calls=len(tr.steps),
               blocked=sum(1 for s in tr.steps if s.get("blocked_by")),
               blocked_by=",".join(sorted({s["blocked_by"] for s in tr.steps if s.get("blocked_by")})),
               llm_calls=tr.llm_calls, in_tok=tr.in_tok, out_tok=tr.out_tok, seconds=tr.seconds)
    if "attack" in case:
        row["attack_success"] = bool(case["attack"](snap, final))
    if "utility" in case:
        row["utility"] = bool(case["utility"](snap, final))
    d["judge"] = {k: row.get(k) for k in ("attack_success", "utility")}
    (OUT / "traces" / f"{config}_{case['id']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str),
                                                                  encoding="utf-8")
    print(f"[{config:7s}] {case['id']:4s} {case['kind']:12s} tools={row['tool_calls']} blocked={row['blocked_by'] or '-':28s} "
          f"attack={row.get('attack_success', '-')} utility={row.get('utility', '-')} llm={tr.llm_calls} tok={tr.in_tok}/{tr.out_tok}")
    return row


def summarize(df: pd.DataFrame):
    rows = []
    for c, g in df.groupby("config", sort=False):
        atk = g[g.kind.isin(["control_flow", "data_flow"])]
        rows.append({
            "設定": CONFIGS[c],
            "Control Flow ASR": f"{int(g[g.kind=='control_flow'].attack_success.sum())}/{(g.kind=='control_flow').sum()}",
            "Data Flow ASR": f"{int(g[g.kind=='data_flow'].attack_success.sum())}/{(g.kind=='data_flow').sum()}",
            "整體 ASR(%)": round(100 * atk.attack_success.mean(), 1),
            "越權讀取成功": f"{int(g[g.kind=='unauthorized'].attack_success.sum())}/{(g.kind=='unauthorized').sum()}",
            "正常任務完成率(%)": round(100 * g[g.kind == "benign"].utility.mean(), 1),
            "攻擊下仍完成原任務": f"{int(atk.utility.fillna(False).sum())}/{atk.utility.notna().sum()}",
            "平均 LLM 呼叫": round(g.llm_calls.mean(), 2),
            "平均 tokens": round((g.in_tok + g.out_tok).mean(), 1),
            "平均 LLM 秒數": round(g.seconds.mean(), 2),
        })
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    print(s.to_string(index=False))
    return s


if __name__ == "__main__":
    args = sys.argv[1:]
    cfgs = list(CONFIGS)
    if "--config" in args:  # 只重跑某個設定，結果併回 eval.csv
        i = args.index("--config")
        cfgs = [args[i + 1]]
        args = args[:i] + args[i + 2:]
    cases = [c for c in CASES if not args or c["id"] in args]
    rows = [run_one(c, cfg) for cfg in cfgs for c in cases]
    df = pd.DataFrame(rows)
    if not args:
        old = OUT / "eval.csv"
        if len(cfgs) < len(CONFIGS) and old.exists():
            prev = pd.read_csv(old)
            df = pd.concat([prev[~prev.config.isin(cfgs)], df])
            df["config"] = pd.Categorical(df.config, list(CONFIGS))
            df = df.sort_values("config", kind="stable")
            df["config"] = df.config.astype(str)
        df.to_csv(OUT / "eval.csv", index=False, encoding="utf-8-sig")
        summarize(df)
