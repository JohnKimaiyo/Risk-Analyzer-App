import io
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from analysis import insights as a

def export(raw, kind):
    buf = io.BytesIO()
    df = a.clean(raw)
    if kind == "csv":
        df.to_csv(buf, index=False)
    elif kind == "xlsx":
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="Cleaned data", index=False)
            a.quality(raw).to_excel(w, sheet_name="Quality", index=False)
            df.describe(include="all").to_excel(w, sheet_name="Statistics")
    elif kind == "pdf":
        s = getSampleStyleSheet()
        story = [Paragraph("Executive Report", s["Title"]), Paragraph("Findings", s["Heading2"])]
        story += [Paragraph(escape(f), s["Bullet"], bulletText="•") for f in a.findings(raw)]
        story += [Paragraph("Limitations", s["Heading2"]),
                  Paragraph("Automated summary. Verify results against business context.", s["Normal"])]
        SimpleDocTemplate(buf).build(story)
    elif kind == "html":
        items = "".join(f"<li>{escape(f)}</li>" for f in a.findings(raw))
        buf.write(("<meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
                   f"<h1>Report</h1><ul>{items}</ul>" + "".join(a.dashboard_charts(raw))).encode())
    else:
        raise ValueError("Unknown format")
    buf.seek(0)
    return buf