"""Local-only spreadsheet and PDF extraction."""
import re
from scripts.structure import mask

PRIVATE = re.compile(r"姓名|学号|身份证|手机|个人电话|联系方式|证件号码|邮箱")
def clean(v):
    if isinstance(v,float) and v.is_integer():
        v = int(v)
    return "" if v is None else " ".join(str(v).split())

def table_lines(rows, label, previous=None, depth=1):
    rows = [[clean(x) for x in row] for row in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return [], None
    if previous and len(previous)==len(rows[0]) and sum(a==b and bool(a) for a,b in zip(previous,rows[0]))==0 and any(re.search(r"\d",x) for x in rows[0]):
        headers = previous
    else:
        headers = ["/".join(dict.fromkeys(x for x in col if x)) or f"列{i}"
                   for i,col in enumerate(zip(*rows[:depth]),1)]
        rows = rows[depth:]
    lines = []
    for row in rows:
        fields = [f"{k}={'[已脱敏]' if PRIVATE.search(k) else v}" for k,v in zip(headers,row) if v]
        if fields:
            lines.append(mask(f"【{label}】"+" | ".join(fields)))
    return lines,headers

def sheet_lines(name,rows,merges):
    if not rows:
        return []
    for a,b,c,d in merges:
        for i in range(a,b):
            for j in range(c,d):
                rows[i][j] = rows[a][c]
    label = name
    start = 0
    while start<len(rows) and len(set(clean(x) for x in rows[start] if clean(x)))<=1 and len(rows[start])>1:
        label += " "+next((clean(x) for x in rows[start] if clean(x)),"")
        start += 1
    depth = max([1]+[b-start for a,b,c,d in merges if a==start and b-start<=3])
    if any(a==start and d-c>1 for a,b,c,d in merges):
        depth = max(depth,2)
    return table_lines(rows[start:],label.strip(),depth=depth)[0]

def spreadsheet(path):
    parts = []
    if path.suffix.lower()==".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path,data_only=True)
        for s in book:
            if s.sheet_state!="visible":
                continue
            if s.max_row*s.max_column>500000:
                raise ValueError("工作表过大，请拆分后上传")
            merges = [(m.min_row-1,m.max_row,m.min_col-1,m.max_col) for m in s.merged_cells.ranges]
            parts.extend(sheet_lines(s.title,[list(r) for r in s.values],merges))
        book.close()
    else:
        import xlrd
        for s in xlrd.open_workbook(str(path),formatting_info=True).sheets():
            if not s.visibility:
                parts.extend(sheet_lines(s.name,[s.row_values(i) for i in range(s.nrows)],s.merged_cells))
    return "\n".join(parts)

def pdf(path):
    import pdfplumber
    parts,prev,ocr = [],None,None
    with pdfplumber.open(path) as book:
        for n,page in enumerate(book.pages,1):
            if not page.chars and page.images:
                if ocr is None:
                    from rapidocr_onnxruntime import RapidOCR
                    ocr = RapidOCR()
                import numpy as np
                result,_ = ocr(np.array(page.to_image(resolution=160).original.convert("RGB"))[:,:,::-1].copy())
                if not result:
                    raise ValueError(f"第{n}页未识别到文字，请人工检查扫描件")
                parts.append(f"【第{n}页 OCR】\n"+"\n".join(r[1] for r in result))
                prev = None
                continue
            boxes,lines = [],[]
            for t in page.find_tables():
                raw = t.extract()
                if len(raw)<2 or len(raw[0])<2:
                    continue
                content,headers = table_lines(raw,f"第{n}页 表{len(boxes)+1}",prev if not boxes and t.bbox[1]<page.height*.3 else None)
                if content:
                    lines.extend(content)
                    boxes.append(t.bbox)
                    prev = headers if t.bbox[3]>page.height*.7 else None
            if not boxes:
                prev = None
            prose = page.filter(lambda o: not any(l<=o["x0"]<=r and top<=o["top"]<=bottom for l,top,r,bottom in boxes)).extract_text()
            parts.extend([f"【第{n}页】",prose or "",*lines])
    return mask("\n".join(parts))
