"""Offline extraction regression tests, separate from the test split."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from scripts.structured_input import pdf,spreadsheet
from scripts.structure import mask,views
from scripts.build_vector_db import ROOT

def run():
    from reportlab.pdfgen import canvas
    from openpyxl import Workbook
    with TemporaryDirectory() as td:
        f = Path(td)/"demo.xlsx"
        w = Workbook()
        sheet = w.active
        sheet.title = "资助"
        sheet.append(["资助登记测试",None,None,None])
        sheet.merge_cells("A1:D1")
        sheet.append(["类别","金额",None,"姓名"])
        sheet.merge_cells("B2:C2")
        sheet.merge_cells("A2:A3")
        sheet.merge_cells("D2:D3")
        sheet.append([None,"春季","秋季",None])
        sheet.append(["一等",500,800,"测试甲"])
        w.save(f)
        excel = spreadsheet(f)
        assert "金额/秋季=800" in excel and "测试甲" not in excel,excel
        assert "13800000000" not in mask("手机13800000000")
        p = Path(td)/"pages.pdf"
        c = canvas.Canvas(str(p),pagesize=(400,400))
        for y,rows in [(85,[("Course","Credits"),("Physics","3")]),(385,[("Math","4"),("Art","2")])]:
            for i in range(3):
                c.line(20,y-i*30,380,y-i*30)
            for x in (20,200,380):
                c.line(x,y,x,y-60)
            for j,row in enumerate(rows):
                for i,v in enumerate(row):
                    c.drawString(25+i*180,y-20-j*30,v)
            c.showPage()
        c.save()
        continued = pdf(p)
        assert "Course=Math | Credits=4" in continued,continued
        # Exercise the image-only fallback with a rasterized test page.
        import pdfplumber
        from reportlab.lib.utils import ImageReader
        with pdfplumber.open(p) as source:
            image = source.pages[0].to_image(resolution=160).original
        scan = Path(td)/"scan.pdf"
        c = canvas.Canvas(str(scan),pagesize=(400,400))
        c.drawImage(ImageReader(image),0,0,width=400,height=400)
        c.save()
        ocr = pdf(scan)
        assert "physics" in ocr.lower(),ocr
        real = pdf(next((ROOT/"data/raw_documents").rglob("机械工程专业培养方案.pdf")))
        lines = [l for l in real.splitlines() if " 表" in l and "=" in l]
        assert lines and "机械" in real
        result = dict(scan_ocr=ocr,synthetic_xlsx=excel,synthetic_pdf=continued,real_pdf="机械工程专业培养方案.pdf",
                      real_chars=len(real),real_table_rows=len(lines),examples=lines[:2])
        out = ROOT/"eval/results/campus"
        out.mkdir(exist_ok=True,parents=True)
        (out/"extraction.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8")
        print(result)
if __name__=="__main__":
    run()
