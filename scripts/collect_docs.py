# -*- coding: utf-8 -*-
"""校园文档采集脚本：按 docs_manifest.json 下载网页或附件(doc/docx/pdf)，抽取正文存入 data/raw_documents/<domain>/。

用法：
    python -X utf8 scripts/collect_docs.py            # 抓取 status=pending 的文档
    python -X utf8 scripts/collect_docs.py --all      # 包括 campus 状态（需校园网/VPN）

输出：
    网页  -> data/raw_documents/<domain>/<标题>.txt
    附件  -> data/raw_documents/<domain>/<标题>.docx/.pdf + 同名 .txt（解析后的正文）
    .doc  -> 仅保存原文件，需用 Word 另存为 .docx 后重跑（脚本会提示）

每份输出文件头部带元数据块（标题/来源URL/采集时间/域）。
"""
import json
import re
import sys
import datetime
from pathlib import Path
from urllib.request import Request, urlopen

try:
    from bs4 import BeautifulSoup
except ImportError:
    print("需要 beautifulsoup4: pip install beautifulsoup4")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "scripts" / "docs_manifest.json"
OUT_DIR = ROOT / "data" / "raw_documents"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
CONTENT_SELECTORS = [
    {"class": re.compile(r"wp_articlecontent")},
    {"class": re.compile(r"v_news_content")},
    {"id": "vsb_content"},
    {"class": re.compile(r"article")},
    {"class": re.compile(r"content")},
]
FILE_EXTS = (".doc", ".docx", ".pdf")

# 任务书研究难点1「页眉页脚噪声」过滤：CMS 信息栏、分页器、版权行等。
# 这些行会混进正文切片，污染向量检索与 QA 的 evidence 原文。
NOISE_LINE = re.compile(
    r"^\s*(?:"
    r"发布时间\s*[:：]"          # 发布时间:2025-09-26
    r"|浏览次数\s*[:：]"
    r"|第\s*\d+\s*[/页]"          # 分页器
    r"|(?:上一页|下一页|首\s*页|末\s*页|返回列表|关闭窗口)"
    r"|【?字体\s*[:：]"
    r"|版权所有"
    r"|(?:All\s*Rights?\s*Reserved|Copyright)"
    r")\s*$"
)
# CMS 信息栏：整行由 >=2 个「字段:值」构成，值短且不含句末标点。
# 例：发布时间:2025-09-26浏览次数:1337作者:刘梦嘉来源:机电学院供图:审核:赵铮
INFO_BAR = re.compile(
    r"^(?:(?:发布时间|发布日期|浏览次数|点击次数|作者|来源|供图|摄影|审核|编辑|"
    r"发布者|责任编辑|字体)\s*[:：][^。；！？\n]{0,30}\s*){2,}$"
)
# 行内截断触发词：这些字段一出现，其后全是信息栏，整段截掉。
# 只取最无歧义的 CMS 字段，避免误伤正文里的「来源：」等表述。
BAR_TRIGGER = re.compile(r"\s*(?:发布时间|发布日期|浏览次数|点击次数|供图|摄影|责任编辑|发布者)\s*[:：].*$")


def strip_noise(text: str) -> str:
    """逐行剔除 CMS 页眉页脚噪声；保留表格与正文。"""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            out.append(line)
            continue
        if NOISE_LINE.match(s) or INFO_BAR.match(s):
            continue
        cleaned = BAR_TRIGGER.sub("", s).strip()
        if cleaned != s:
            if len(cleaned) < 8:
                continue          # 整行基本都是信息栏
            out.append(cleaned)   # 保留了前面的真实标题
        else:
            out.append(line)
    # 折叠因删行产生的多余空行
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = Request(url, headers={"User-Agent": UA})
    return urlopen(req, timeout=timeout).read()


def extract_html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    node = None
    # 优先用CMS正文容器（即使较短也优先，防止回退到导航壳）
    for sel in CONTENT_SELECTORS[:3]:
        found = soup.find("div", attrs=sel)
        if found and len(found.get_text(strip=True)) > 20:
            node = found
            break
    if node is None:
        for sel in CONTENT_SELECTORS[3:]:
            found = soup.find("div", attrs=sel)
            if found and len(found.get_text(strip=True)) > 200:
                node = found
                break
    if node is None:
        node = soup.body or soup
    for p in node.find_all(["p", "br", "li", "tr", "h1", "h2", "h3", "h4"]):
        p.append("\n")
    for cell in node.find_all(["td", "th"]):
        cell.append(" | ")
    text = node.get_text()
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"(\n \| )+", " | ", text)
    return strip_noise(text)


def find_attachment_urls(html: str, page_url: str) -> list[str]:
    """找正文区域内的文档附件链接(pdf/doc/docx)，含 wp_pdf_player 的 pdfsrc。"""
    from urllib.parse import urljoin
    soup = BeautifulSoup(html, "html.parser")
    urls = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if Path(href.split("?")[0]).suffix.lower() in FILE_EXTS:
            urls.append(urljoin(page_url, href))
    # 有些 CMS 把 pdf 嵌在 <div class="wp_pdf_player" pdfsrc="...">（无 <a> 链接），
    # 正文容器里只有播放器、无文本。例：aao.nuaa.edu.cn 的 2017 制度文件。
    for d in soup.find_all(attrs={"pdfsrc": True}):
        src = d.get("pdfsrc", "")
        if Path(src.split("?")[0]).suffix.lower() in FILE_EXTS:
            urls.append(urljoin(page_url, src))
    return list(dict.fromkeys(urls))


def text_quality(text: str) -> bool:
    """导航壳检测：长行(>30字)占比过低说明是菜单/链接堆砌。"""
    lines = [l.strip() for l in text.split("\n") if l.strip() and l.strip() != "|"]
    if not lines:
        return False
    long_ratio = sum(1 for l in lines if len(l) > 30) / len(lines)
    return long_ratio >= 0.3 or len(lines) <= 5


def extract_docx(data: bytes) -> str:
    import io
    from docx import Document
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_pdf(data: bytes) -> str:
    import io
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:60]


def save_with_header(out: Path, header: str, text: str) -> None:
    out.write_text(header + text, encoding="utf-8")


def process_entry(doc: dict) -> tuple[str, str]:
    title, domain, url = doc["title"], doc["domain"], doc["url"]
    out_dir = OUT_DIR / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"【标题】{title}\n【来源】{url}\n"
        f"【采集时间】{datetime.date.today().isoformat()}\n"
        f"【域】{domain}\n\n"
    )
    ext = Path(url.split("?")[0]).suffix.lower()

    if ext in FILE_EXTS:
        data = fetch_bytes(url)
        raw_file = out_dir / f"{safe_name(title)}{ext}"
        raw_file.write_bytes(data)
        txt_file = out_dir / f"{safe_name(title)}.txt"
        if ext == ".docx":
            text = extract_docx(data)
        elif ext == ".pdf":
            text = extract_pdf(data)
        else:  # .doc 旧格式，暂不解析
            return (title, f"已存原文件(.doc旧格式需Word另存为.docx后重跑): {raw_file.name}")
        if len(text.strip()) < 100:
            return (title, f"附件已存但解析文本过短({len(text)}字): {raw_file.name}")
        save_with_header(txt_file, header, text)
        return (title, f"成功(附件): {domain}/{txt_file.name} ({len(text)}字)")

    # 普通网页
    raw = fetch_bytes(url)
    for enc in ("utf-8", "gbk"):
        try:
            html = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        html = raw.decode("utf-8", errors="ignore")
    if "并非校内地址" in html:
        return (title, "失败(被校内IP限制拦截)")
    text = extract_html_text(html)
    # 正文疑似导航壳时，优先尝试页面内嵌附件(pdf/doc/docx)
    attachments = find_attachment_urls(html, url)
    if (not text_quality(text) or len(text) < 200) and attachments:
        for att in attachments:
            try:
                data = fetch_bytes(att)
                ext = Path(att.split("?")[0]).suffix.lower()
                att_file = out_dir / f"{safe_name(title)}{ext}"
                att_file.write_bytes(data)
                if ext == ".docx":
                    att_text = extract_docx(data)
                elif ext == ".pdf":
                    att_text = extract_pdf(data)
                else:
                    continue
                if len(att_text.strip()) > 100:
                    save_with_header(out_dir / f"{safe_name(title)}.txt", header, att_text)
                    return (title, f"成功(附件解析): data/raw_documents/{domain}/{safe_name(title)}.txt ({len(att_text)}字, 原文件{att_file.name})")
            except Exception:  # noqa: BLE001
                continue
    if len(text) < 150:
        return (title, f"失败(正文过短, 提取{len(text)}字)")
    if not text_quality(text):
        return (title, f"可疑(疑似导航壳, {len(text)}字, 待人工检查)")
    out = out_dir / f"{safe_name(title)}.txt"
    save_with_header(out, header, text)
    return (title, f"成功: data/raw_documents/{domain}/{out.name} ({len(text)}字)")


def main() -> None:
    include_all = "--all" in sys.argv
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    results = []
    for doc in manifest["documents"]:
        status, url = doc.get("status"), doc.get("url", "")
        title = doc["title"]
        if status in ("done", "manual", "dead") or not url:
            results.append((title, f"跳过({status or 'manual'})"))
            continue
        if status == "campus" and not include_all:
            results.append((title, "跳过(需校内网, 用 --all 在校园网下运行)"))
            continue
        try:
            results.append(process_entry(doc))
        except Exception as e:  # noqa: BLE001
            results.append((title, f"失败({type(e).__name__}: {e})"))

    print("=" * 60)
    for title, msg in results:
        print(f"- {title}: {msg}")
    print("=" * 60)


if __name__ == "__main__":
    main()
