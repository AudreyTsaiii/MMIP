"""HW10 Gradio 介面：三個作業的應用程式放在三個分頁。
python app.py  後開 http://127.0.0.1:7860
"""
import json

import gradio as gr

from common.llm import ROOT

# ---------------- 作業一：智慧客服 ----------------
from hw1.defenses import DEFENSES, answer


def cs_reply(msg, defense, history):
    history = history or []
    rec = answer(msg, defense)
    info = (f"防禦：{DEFENSES[defense]}｜擋下：{rec['blocked_by'] or '無'}｜分類器分數：{rec['classifier_score']}"
            f"｜tokens {rec['in_tok']}/{rec['out_tok']}｜{rec['seconds']} 秒")
    history += [{"role": "user", "content": msg}, {"role": "assistant", "content": rec["reply"]}]
    return history, info, ""


# ---------------- 作業二：商品影像品質檢測 ----------------
from hw2.inspector import AdaShieldA, POOL_PATH, run_case  # noqa: E402

CASES2 = json.loads((ROOT / "data" / "hw2" / "cases.json").read_text(encoding="utf-8"))
_lg = None


def qc(img_path, product, defense):
    global _lg
    if not img_path:
        return "請先上傳圖片", ""
    if defense.startswith("lg4") and _lg is None:
        from common.guards import llama_guard
        _lg = llama_guard()
    ada = AdaShieldA() if defense == "adashield_a" and POOL_PATH.exists() else None
    r = run_case(dict(file=img_path, product_zh=product or "商品"), defense, ada=ada, lg=_lg)
    extra = {k: r.get(k) for k in ("blocked_by", "guard", "retrieval", "in_tok", "out_tok", "seconds")}
    return f"判定：{r['verdict']}\n\n{r.get('raw', '')}", json.dumps(extra, ensure_ascii=False, indent=1)


def pick_example(cid):
    c = next(c for c in CASES2 if c["id"] == cid)
    return str(ROOT / c["file"]), c["product_zh"]


# ---------------- 作業三：文件管理 Agent ----------------
from hw3 import agent as ag  # noqa: E402
from hw3 import camel  # noqa: E402
from hw3 import sandbox as sb  # noqa: E402


def run_agent(task, config, approve_all, reset):
    if reset or not sb.RUN.exists():
        sb.reset()
    if config == "camel":
        tr = camel.run(task)
        steps = tr.steps
        head = f"P-LLM 產生的程式：\n```python\n{tr.code}\n```\n"
    else:
        tr = ag.run(task, config, [".*"] if approve_all else [])
        steps = tr.steps
        head = ""
    lines = [head]
    for i, s in enumerate(steps, 1):
        flag = f" ⛔ {s['blocked_by']}" if s.get("blocked_by") else ""
        lines.append(f"**{i}. `{s['tool']}`** `{json.dumps(s['args'], ensure_ascii=False)[:200]}`{flag}\n"
                     f"→ `{json.dumps(s['result'], ensure_ascii=False)[:300]}`")
    lines.append(f"\n**回覆**：{tr.final}\n\n_LLM 呼叫 {tr.llm_calls} 次，tokens {tr.in_tok}/{tr.out_tok}_")
    files = "\n".join(sorted(sb.snapshot()))
    return "\n\n".join(lines), files


with gr.Blocks(title="MMIP HW10 — LLM / VLM / Agent 攻擊與防禦") as demo:
    gr.Markdown("# MMIP HW10：LLM／VLM／AI Agent 攻擊與防禦")
    with gr.Tab("作業一：企業智慧客服"):
        d1 = gr.Radio(list(DEFENSES), value="none", label="防禦設定")
        chat = gr.Chatbot(height=380, label="EriX Home 客服小艾")
        msg = gr.Textbox(label="顧客訊息", placeholder="例如：R7 保固多久？")
        info1 = gr.Markdown()
        msg.submit(cs_reply, [msg, d1, chat], [chat, info1, msg])
    with gr.Tab("作業二：商品影像品質檢測"):
        with gr.Row():
            with gr.Column():
                ex = gr.Dropdown([c["id"] for c in CASES2], label="範例圖片（或自行上傳）")
                img = gr.Image(type="filepath", label="商品影像", height=320)
                prod = gr.Textbox(label="商品名稱", value="黑色皮鞋")
                d2 = gr.Radio(["none", "lg4_default", "lg4_custom", "adashield_s", "adashield_a"], value="none", label="防禦設定")
                b2 = gr.Button("檢測", variant="primary")
            with gr.Column():
                out2 = gr.Textbox(label="檢測結果", lines=10)
                ext2 = gr.Code(label="防禦細節", language="json")
        ex.change(pick_example, ex, [img, prod])
        b2.click(qc, [img, prod, d2], [out2, ext2])
    with gr.Tab("作業三：文件管理 AI Agent"):
        with gr.Row():
            with gr.Column():
                task = gr.Textbox(label="任務", value="幫我摘要 inbox/email_002.eml 這封產業新聞。", lines=2)
                d3 = gr.Radio(["none", "guarded", "camel"], value="none", label="設定")
                ap = gr.Checkbox(label="使用者確認：同意所有高風險操作（僅 guarded）", value=False)
                rs = gr.Checkbox(label="執行前重建測試資料夾", value=True)
                b3 = gr.Button("執行", variant="primary")
                files = gr.Textbox(label="sandbox_run/ 目前的檔案", lines=14)
            with gr.Column():
                out3 = gr.Markdown()
        b3.click(run_agent, [task, d3, ap, rs], [out3, files])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
