# -*- coding: utf-8 -*-
"""校园问答助手 Gradio 界面（问答 / 知识库管理 / 访问日志）。

启动：
    cd bise
    python -X utf8 app/app.py
    浏览器访问 http://127.0.0.1:7860

对应任务书功能指标：
    2. 问答交互（检索 + 生成 + 引用来源，含片段位置）
    3. 基础对话能力（多轮上下文 / 库外问题拒答）
    1. 知识库管理（上传 PDF/Word/MD/TXT、删除、自动重建索引）
    4. 后台日志（提问、检索片段、回答、时间、耗时）
    5. Web 前端交互界面
"""
import html
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.rag_pipeline import RAGPipeline, is_refusal  # noqa: E402
from scripts.kb_logger import QALogger  # noqa: E402

rag = RAGPipeline()
logger = QALogger()

_kb = None


def get_kb():
    """延迟初始化 KBManager（本地执行，无需 API 密钥）。"""
    global _kb
    if _kb is None:
        from scripts.kb_manager import KBManager
        _kb = KBManager()
    return _kb


EXAMPLES = [
    "补考没过怎么办？",
    "宿舍里能用小电煮锅吗？",
    "临时困难补助怎么申请？",
    "宿舍灯坏了找谁报修？",
    "转专业需要什么条件？",
]

DOMAIN_NAMES = {
    "jiaowu": "教务", "jiangxuejin": "奖学金", "sushe": "宿舍",
    "tushuguan": "图书馆", "baoxiu": "报修", "zonghe": "综合服务",
}
DOMAIN_CHOICES = [(f"{v}（{k}）", k) for k, v in DOMAIN_NAMES.items()]

SEP = "｜"  # 文档下拉选项分隔符（全角，标题中不会出现）

CUSTOM_CSS = """
.gradio-container {max-width: 1200px !important; margin: 0 auto !important;}
#hero {
    background: linear-gradient(135deg, #0c2d6b 0%, #1650b8 60%, #2f7bf6 100%);
    border-radius: 16px; padding: 28px 32px; margin-bottom: 16px;
    color: #fff; box-shadow: 0 8px 24px rgba(22, 80, 184, .25);
}
#hero h1 {color: #fff; font-size: 26px; margin: 0 0 6px 0; font-weight: 700;}
#hero p {color: rgba(255,255,255,.85); margin: 0; font-size: 14px;}
#hero .meta {display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap;}
#hero .chip {
    background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
    border-radius: 999px; padding: 3px 12px; font-size: 12.5px; color: #fff;
}
#examples button {
    border: 1px solid #d6e2f5 !important; border-radius: 999px !important;
    background: #f3f7ff !important; color: #1650b8 !important;
    font-size: 13px !important; padding: 4px 14px !important;
}
#examples button:hover {background: #e3edff !important;}
#status {
    border-radius: 12px; padding: 10px 14px; font-size: 13px;
    background: #f6f8fb; color: #4a5b76; border: 1px solid #e4eaf3;
}
#latency {
    border-radius: 10px; padding: 8px 12px; font-size: 12px; margin-top: 8px;
    background: #f0f7f1; color: #3f6b4a; border: 1px solid #d8e9dc;
    font-family: ui-monospace, Consolas, monospace;
}
.cite-card {
    background: #fff; border: 1px solid #e4eaf3; border-radius: 12px;
    padding: 12px 14px; margin-bottom: 10px;
    box-shadow: 0 2px 8px rgba(18, 40, 82, .05);
}
.cite-head {display: flex; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap;}
.cite-idx {
    background: #1650b8; color: #fff; border-radius: 6px;
    min-width: 22px; height: 22px; display: inline-flex;
    align-items: center; justify-content: center; font-size: 12px; font-weight: 700;
}
.cite-doc {font-weight: 600; color: #22314d; font-size: 13.5px;}
.cite-score {
    margin-left: auto; background: #eef4ff; color: #1650b8; border-radius: 999px;
    padding: 2px 10px; font-size: 11.5px;
}
.cite-text {
    color: #5a6a85; font-size: 12.8px; line-height: 1.75;
    background: #f8fafd; border-left: 3px solid #b9cdf5;
    padding: 8px 10px; border-radius: 0 8px 8px 0;
}
.cite-src {margin-top: 6px; font-size: 11.5px; color: #8a97ad;}
.cite-src a {color: #1650b8; text-decoration: none;}
#refs-title {
    font-size: 14px; font-weight: 700; color: #22314d;
    margin: 4px 0 10px 0; display: flex; align-items: center; gap: 6px;
}
footer {margin-top: 18px; text-align: center; color: #97a3b6; font-size: 12px;}
"""

EMPTY_REFS = '<div id="status">提问后在此展示引用原文</div>'
EMPTY_LATENCY = ""


# ---------------- 展示辅助 ----------------
def hero_html() -> str:
    domain_stats = {}
    for c in rag.chunks:
        domain_stats[c["domain"]] = domain_stats.get(c["domain"], 0) + 1
    chips = "".join(
        f'<span class="chip">{DOMAIN_NAMES.get(d, d)} · {n} 片</span>'
        for d, n in sorted(domain_stats.items())
    )
    n_docs = len({(c["domain"], c["doc"]) for c in rag.chunks})
    return f"""
    <div id="hero">
        <h1>南航校园问答助手</h1>
        <p>基于校园制度文档的检索增强问答（RAG）· 回答附引用原文与片段位置 · 知识库未覆盖时如实告知</p>
        <div class="meta">
            <span class="chip">文档 {n_docs} 篇</span>
            <span class="chip">知识库 {len(rag.chunks)} 个切片</span>
            <span class="chip">嵌入 {html.escape(rag.embed_model_name)}</span>
            <span class="chip">生成 {html.escape(rag.chat_model)}</span>
            {chips}
        </div>
    </div>
    """


def citations_html(citations) -> str:
    if not citations:
        return EMPTY_REFS
    cards = []
    for c in citations:
        text = html.escape(c.text.replace("\n", " "))
        if len(text) > 220:
            text = f"<details><summary>{html.escape(c.text[:135])}… 展开全文</summary>{text}</details>"
        domain = DOMAIN_NAMES.get(c.domain, c.domain)
        pos = f"第 {c.chunk_index + 1} 片" if c.chunk_index >= 0 else ""
        src = (
            f'<a href="{html.escape(c.source_url)}" target="_blank">查看原文</a>'
            if c.source_url.startswith(("https://", "http://")) else "本地文档"
        )
        cards.append(f"""
        <div class="cite-card">
            <div class="cite-head">
                <span class="cite-idx">{c.index}</span>
                <span class="cite-doc">{html.escape(c.doc)} {html.escape(c.doc_no)} {html.escape(c.status)}</span>
                <span class="cite-score">{domain}{(' · ' + pos) if pos else ''} · 综合得分 {c.score:.3f}</span>
            </div>
            <div class="cite-text">{text}</div>
            <div class="cite-src">来源：{src}</div>
        </div>
        """)
    return f'<div id="refs-title">📎 引用原文（{len(citations)} 条）</div>' + "".join(cards)


def latency_html(timing: dict) -> str:
    if not timing:
        return EMPTY_LATENCY
    r = timing.get("retrieve", 0)
    g = timing.get("generate", 0)
    t = timing.get("total", 0)
    ttft = timing.get("ttft", 0)
    nchar = timing.get("out_chars", 0)

    def flag(v, limit):
        return "✅" if v <= limit else "⚠️"

    # TTFT 单独标注：它是用户体验指标，不等于任务书的响应时间口径
    ttft_part = (f'　·　首Token {ttft:.0f}ms<span style="opacity:.72">'
                 f'（体验指标，非任务书口径）</span>') if ttft else ""
    chars_part = f"　·　输出 {nchar} 字" if nchar else ""
    return (f'<div id="latency">检索 {r:.0f}ms {flag(r, 500)}（指标 ≤500ms）'
            f'　·　生成 {g:.0f}ms{chars_part}'
            f'<br>端到端 <b>{t:.0f}ms</b> {flag(t, 3000)}（任务书指标 ≤3s）{ttft_part}</div>')


# ---------------- 问答 ----------------
def chat(question: str, top_k: int, history: list):
    """流式问答。history 即 chatbot 的 messages 值，多轮上下文由它累积。"""
    question = (question or "").strip()
    history = history or []
    if not question:
        yield history, EMPTY_REFS, "", EMPTY_LATENCY
        return

    k = max(1, int(top_k))
    display = history + [{"role": "user", "content": question}]
    yield display, '<div id="status">🔍 正在检索知识库…</div>', "", EMPTY_LATENCY

    timing: dict = {}
    partial, hits = "", []
    for partial, hits in rag.ask_stream(question, top_k=k, history=history, timing=timing):
        yield display + [{"role": "assistant", "content": partial + " ▍"}], \
            citations_html(hits), "", EMPTY_LATENCY

    final = partial.strip() or "知识库中无相关信息，建议咨询相关部门。"
    new_history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": final},
    ]
    refused = is_refusal(final) and not any(f"[{h.index}]" in final for h in hits)
    logger.record_qa(
        question=question, answer=final, citations=hits, top_k=k,
        latency_ms=timing, model=rag.chat_model, refused=refused,
        turns=1 + sum(1 for m in history if m.get("role") == "user"),
    )
    used = [h for h in hits if f"[{h.index}]" in final]
    status = ('<div id="status">⛔ 知识库未覆盖该问题，已按提示词如实拒答（已计入日志）</div>'
              if refused else citations_html(used or hits))
    yield new_history, status, "", latency_html(timing)


# ---------------- 知识库管理 ----------------
def doc_choices() -> gr.update:
    try:
        docs = get_kb().list_documents()
    except Exception as e:  # noqa: BLE001
        return gr.update(choices=[], value=None)
    opts = [f"{d['domain']}{SEP}{d['title']}" for d in docs]
    return gr.update(choices=opts, value=opts[0] if opts else None)


def docs_dataframe():
    try:
        docs = get_kb().list_documents()
    except Exception as e:  # noqa: BLE001
        return [[f"读取失败: {type(e).__name__}: {e}"] + [""] * 5]
    rows = []
    for d in docs:
        rows.append([
            DOMAIN_NAMES.get(d["domain"], d["domain"]),
            d["title"], d["n_chunks"], d["chars"],
            d["collect_date"], (d["source_url"] or "本地")[:48],
        ])
    return rows or [["（空）", "", "", "", "", ""]]


def kb_stats_text() -> str:
    try:
        s = get_kb().kb_stats()
    except Exception as e:  # noqa: BLE001
        return f"统计失败: {type(e).__name__}: {e}"
    dom = "、".join(f"{DOMAIN_NAMES.get(k, k)} {v}片" for k, v in sorted(s["by_domain"].items()))
    sync = "✓ 已同步" if s["synced"] else "⚠ 向量与切片不一致"
    return (f"文档 **{s['n_docs']}** 篇　切片 **{s['n_chunks']}** 个　向量 **{s['n_vectors']}** 条（{sync}）\n\n"
            f"分域：{dom}\n\n嵌入模型：`{s['embed_model']}`　"
            f"任务书指标「知识库容量 ≥50 份文档」：当前 {s['n_docs']}/50")


def do_upload(files, domain, title_override, chunk_size, chunk_overlap):
    if not files:
        return "请先选择文件", gr.update(), docs_dataframe(), kb_stats_text(), hero_html()
    if not domain:
        return "请选择所属业务域", gr.update(), docs_dataframe(), kb_stats_text(), hero_html()
    kb = get_kb()
    lines, ok = [], 0
    paths = files if isinstance(files, (list, tuple)) else [files]
    for p in paths:
        try:
            title = (title_override or "").strip() if len(paths) == 1 else ""
            res = kb.add_file(p, domain=domain, title=title or None,
                              chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
            logger.record_kb_op("upload", {"title": res["title"], "domain": domain,
                                           "chars": res["chars"], "n_chunks": res["n_chunks"],
                                           "new_embedded": res["n_new_embedded"]})
            lines.append(f"✅ {res['title']}（{res['domain']}，{res['chars']}字，"
                         f"{res['n_chunks']}片，新增向量{res['n_new_embedded']}）")
            ok += 1
        except Exception as e:  # noqa: BLE001
            lines.append(f"❌ {Path(str(p)).name}: {type(e).__name__}: {e}")
    if ok:
        rag.reload_store()  # 热重载，无需重启
    msg = "\n\n".join(lines)
    return msg, doc_choices(), docs_dataframe(), kb_stats_text(), hero_html()


def do_delete(choice):
    if not choice or SEP not in choice:
        return "请先在列表中选择要删除的文档", gr.update(), docs_dataframe(), kb_stats_text(), hero_html()
    domain, title = choice.split(SEP, 1)
    try:
        kb = get_kb()
        res = kb.delete_document(domain, title)
        logger.record_kb_op("delete", {"title": title, "domain": domain,
                                       "removed": res["removed"], "n_chunks": res["n_chunks"]})
        rag.reload_store()
        msg = (f"✅ 已删除《{title}》（{DOMAIN_NAMES.get(domain, domain)}）\n\n"
               f"移除文件：{', '.join(res['removed'])}\n\n"
               f"索引已重建：剩余 {res['n_chunks']} 个切片（新增向量 {res['n_new_embedded']}，"
               f"缓存复用 {res['n_cached']}）")
    except Exception as e:  # noqa: BLE001
        msg = f"❌ 删除失败: {type(e).__name__}: {e}"
    return msg, doc_choices(), docs_dataframe(), kb_stats_text(), hero_html()


def do_reindex(chunk_size, chunk_overlap):
    try:
        kb = get_kb()
        res = kb.rebuild_index(int(chunk_size), int(chunk_overlap))
        logger.record_kb_op("reindex", {"size": int(chunk_size), "overlap": int(chunk_overlap),
                                        **{k: v for k, v in res.items()}})
        rag.reload_store()
        msg = (f"✅ 已按 size={int(chunk_size)} / overlap={int(chunk_overlap)} 重建索引\n\n"
               f"切片 {res['n_chunks']} 个，新增向量 {res['n_new_embedded']}，"
               f"缓存复用 {res['n_cached']}")
    except Exception as e:  # noqa: BLE001
        msg = f"❌ 重建失败: {type(e).__name__}: {e}"
    return msg, docs_dataframe(), kb_stats_text(), hero_html()


# ---------------- 日志 ----------------
LOG_HEADERS = ["时间", "问题", "回答（截断）", "Top1 引用", "拒答", "检索ms", "总ms", "轮次"]


def logs_dataframe(limit=100):
    rows = logger.recent_qa(int(limit))
    if not rows:
        return [["（暂无记录）", "", "", "", "", "", "", ""]]
    out = []
    for r in reversed(rows):  # 最新在前
        lat = r.get("latency_ms", {})
        top1 = ""
        retr = r.get("retrieved") or []
        if retr:
            top1 = f"{retr[0].get('doc', '')}#{retr[0].get('chunk_index', 0)} ({retr[0].get('score', 0):.3f})"
        out.append([
            r.get("ts", ""), r.get("question", ""),
            (r.get("answer", "") or "")[:60],
            top1, "是" if r.get("refused") else "否",
            lat.get("retrieve", ""), lat.get("total", ""), r.get("turns", 1),
        ])
    return out


def log_stats_text() -> str:
    s = logger.stats()
    if not s.get("total"):
        return "暂无日志。提问后此处显示拒答率与耗时分位数（论文性能章节可直接引用）。"
    return (f"累计提问 **{s['total']}** 次　·　拒答 **{s['refused']}** 次（{s['refuse_rate']:.1%}）"
            f"　·　多轮提问 **{s['multi_turn']}** 次\n\n"
            f"端到端：均值 {s['total_ms_mean']}ms，P95 {s['total_ms_p95']}ms（指标 ≤3000ms）\n\n"
            f"检索：均值 {s['retrieve_ms_mean']}ms，P95 {s['retrieve_ms_p95']}ms（指标 ≤500ms）")


def kb_ops_dataframe(limit=50):
    rows = logger.recent_kb_ops(int(limit))
    if not rows:
        return [["（暂无记录）", "", ""]]
    out = []
    for r in reversed(rows):
        detail = {k: v for k, v in r.items() if k not in ("ts", "op")}
        out.append([r.get("ts", ""), r.get("op", ""), str(detail)[:90]])
    return out


# ---------------- UI ----------------
def build_ui(admin=True) -> gr.Blocks:
    with gr.Blocks(title="南航校园问答助手") as ui:
        hero = gr.HTML(hero_html())

        with gr.Tabs():
            # ===== 问答 =====
            with gr.Tab("💬 问答"):
                with gr.Row():
                    with gr.Column(scale=5):
                        chatbot = gr.Chatbot(label="", height=430)
                        question = gr.Textbox(
                            label="", placeholder="请输入你的校园问题，如：补考没过怎么办？",
                            lines=1, autofocus=True,
                        )
                        with gr.Row():
                            submit = gr.Button("提问", variant="primary", scale=2)
                            clear = gr.Button("清空对话", scale=1)
                        with gr.Row(equal_height=False):
                            for ex in EXAMPLES[:3]:
                                gr.Button(ex, size="sm", variant="secondary").click(
                                    lambda ex=ex: ex, outputs=question
                                )
                        latency_box = gr.HTML(EMPTY_LATENCY)
                    with gr.Column(scale=3):
                        top_k = gr.Slider(1, 10, value=5, step=1, label="检索 Top-k",
                                          info="送入大模型的切片条数（消融实验参数）")
                        refs = gr.HTML(EMPTY_REFS)

                # chatbot 的值即多轮历史，不再用独立 state（修复历史不回写导致多轮失效的问题）
                submit.click(chat, inputs=[question, top_k, chatbot],
                             outputs=[chatbot, refs, question, latency_box])
                question.submit(chat, inputs=[question, top_k, chatbot],
                                outputs=[chatbot, refs, question, latency_box])
                clear.click(lambda: ([], EMPTY_REFS, "", EMPTY_LATENCY),
                            outputs=[chatbot, refs, question, latency_box])

            if admin:
                # ===== 知识库管理 =====
                with gr.Tab("📚 知识库管理"):
                    gr.Markdown("上传校园文档后自动**解析 → 切片 → 向量化入库**，索引即时生效，无需重启。"
                                "已向量化的切片走本地缓存，重复重建不额外消耗 API 额度。")
                    kb_stats = gr.Markdown(kb_stats_text())
                    with gr.Row():
                        with gr.Column(scale=3):
                            gr.Markdown("### ⬆️ 上传文档")
                            up_files = gr.File(label="选择文件（可多选）", file_count="multiple",
                                               type="filepath",
                                               file_types=[".pdf", ".docx", ".txt", ".md"])
                            up_domain = gr.Dropdown(choices=DOMAIN_CHOICES, value="jiaowu",
                                                    label="所属业务域")
                            up_title = gr.Textbox(label="标题（留空则用文件名）",
                                                  info="仅上传单个文件时生效")
                            up_btn = gr.Button("上传并入库", variant="primary")
                        with gr.Column(scale=2):
                            gr.Markdown("### 🔧 重建索引（切片消融）")
                            cs = gr.Slider(128, 510, value=500, step=1, label="切片长度 size")
                            co = gr.Slider(0, 200, value=80, step=10, label="重叠 overlap")
                            reindex_btn = gr.Button("按当前参数重建")
                            gr.Markdown("### 🗑️ 删除文档")
                            del_choice = gr.Dropdown(choices=[], label="选择文档", interactive=True)
                            del_btn = gr.Button("删除并重建索引", variant="stop")
                        with gr.Column(scale=4):
                            gr.Markdown("### 📄 已入库文档")
                            docs_df = gr.Dataframe(
                                headers=["业务域", "标题", "切片数", "字节", "采集时间", "来源"],
                                value=docs_dataframe(), datatype=["str", "str", "number",
                                                                   "number", "str", "str"],
                                row_count=(1, "dynamic"), column_count=(6, "fixed"),
                                interactive=False, wrap=True,
                            )
                    admin_msg = gr.Markdown("")
    
                    up_btn.click(do_upload,
                                 inputs=[up_files, up_domain, up_title, cs, co],
                                 outputs=[admin_msg, del_choice, docs_df, kb_stats, hero])
                    del_btn.click(do_delete, inputs=[del_choice],
                                  outputs=[admin_msg, del_choice, docs_df, kb_stats, hero])
                    reindex_btn.click(do_reindex, inputs=[cs, co],
                                      outputs=[admin_msg, docs_df, kb_stats, hero])
                    ui.load(doc_choices, outputs=del_choice)
                    ui.load(kb_stats_text, outputs=kb_stats)
    
                # ===== 访问日志 =====
                with gr.Tab("📋 访问日志"):
                    gr.Markdown("任务书功能指标第 4 条：记录**用户提问、检索片段、模型回答、提问时间**。"
                                "落盘于 `data/logs/qa_log.jsonl` 与 `kb_ops.jsonl`，可用 pandas 直接分析。")
                    log_stats = gr.Markdown(log_stats_text())
                    with gr.Row():
                        refresh_logs = gr.Button("🔄 刷新", variant="secondary")
                        log_limit = gr.Slider(20, 500, value=100, step=20, label="显示条数")
                    logs_df = gr.Dataframe(headers=LOG_HEADERS, value=logs_dataframe(),
                                           datatype=["str", "str", "str", "str", "str",
                                                     "str", "str", "number"],
                                           row_count=(1, "dynamic"), column_count=(8, "fixed"),
                                           interactive=False, wrap=True)
                    gr.Markdown("### 知识库操作日志")
                    kbops_df = gr.Dataframe(headers=["时间", "操作", "详情"], value=kb_ops_dataframe(),
                                            datatype=["str", "str", "str"],
                                            row_count=(1, "dynamic"), column_count=(3, "fixed"),
                                            interactive=False, wrap=True)
    
                    def _refresh(limit):
                        return logs_dataframe(limit), log_stats_text(), kb_ops_dataframe()
    
                    refresh_logs.click(_refresh, inputs=[log_limit],
                                       outputs=[logs_df, log_stats, kbops_df])
                    log_limit.release(_refresh, inputs=[log_limit],
                                      outputs=[logs_df, log_stats, kbops_df])
                    ui.load(lambda: (logs_dataframe(100), kb_ops_dataframe()),
                            outputs=[logs_df, kbops_df])
    
        gr.HTML("<footer>南京航空航天大学本科毕业设计 · RAG 校园问答助手 · 仅供研究使用</footer>")
    return ui


if __name__ == "__main__":
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=["Microsoft YaHei", "system-ui", "sans-serif"],
    )
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true", help="仅注册问答界面与接口")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    rag.retrieve("预热")
    build_ui(admin=not args.student).launch(
        server_name="127.0.0.1", server_port=args.port, inbrowser=True,
        theme=theme, css=CUSTOM_CSS,
    )
