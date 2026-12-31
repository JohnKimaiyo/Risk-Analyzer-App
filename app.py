import io, os, secrets
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
import pandas as pd
import plotly.express as px
from analysis import insights as a
from analysis.risk import score
from machine_learning.models import train
from services import file_handler as fh
from services.query_engine import ask
from services.report_generator import export

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex()
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

def data():
    return fh.load(session["key"])

def table(df, rows=100):
    return df.head(rows).to_html(classes="table table-sm table-striped", border=0)

@app.before_request
def need_data():
    if request.endpoint not in ("upload", "static") and "key" not in session:
        return redirect(url_for("upload"))

@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        try:
            files = [f for f in request.files.getlist("files") if f.filename]
            session["key"] = fh.save_upload(files, request.form.get("sheet", "").strip())
            return redirect(url_for("risk"))
        except Exception as e:
            flash(str(e))
    return render_template("upload.html")

@app.route("/risk")
def risk():
    out, counts = score(data())
    level = request.args.get("level", "All")
    n = out.risk_level.value_counts()
    kpis = {"Records": len(out), "High risk": int(n.get("High", 0)),
            "Medium risk": int(n.get("Medium", 0)), "Low risk": int(n.get("Low", 0))}
    charts = [a.html(px.bar(x=n.index, y=n.values, title="Records by risk level",
                            labels={"x": "Level", "y": "Records"}))]
    if counts:
        s = pd.Series(counts).sort_values()
        charts.append(a.html(px.bar(x=s.values, y=s.index, orientation="h", title="Risk drivers",
                                    labels={"x": "Records", "y": ""})))
    shown = out if level == "All" else out[out.risk_level == level]
    return render_template("risk.html", kpis=kpis, charts=charts, level=level, table=table(shown))

@app.route("/risk/export")
def risk_export():
    out, _ = score(data())
    buf = io.BytesIO(out.to_csv(index=False).encode())
    return send_file(buf, as_attachment=True, download_name="risk_register.csv")

@app.route("/dashboard")
def dashboard():
    d = data()
    return render_template("page.html", title="Executive Dashboard", kpis=a.kpis(d),
        findings=a.findings(d), charts=a.dashboard_charts(d), table=table(a.clean(d), 10))

@app.route("/eda")
def eda():
    d = data()
    return render_template("page.html", title="Exploratory Analysis", charts=a.eda_charts(d),
        table=table(a.clean(d).describe(include="all").T))

@app.route("/quality")
def data_quality():
    d = data()
    return render_template("page.html", title="Data Quality", kpis=a.kpis(d), table=table(a.quality(d), 500))

@app.route("/ml", methods=["GET", "POST"])
def ml():
    d, notes, result = data(), None, None
    if request.method == "POST":
        try:
            notes, out = train(d, request.form["task"], request.form.get("target"))
            out.to_csv(fh.ROOT / f"{session['key']}_predictions.csv", index=False)
            result = table(out, 25)
        except Exception as e:
            flash(str(e))
    return render_template("ml.html", cols=a.clean(d).columns, notes=notes, table=result)

@app.route("/predictions")
def predictions():
    path = fh.ROOT / f"{session['key']}_predictions.csv"
    if not path.exists():
        return redirect(url_for("ml"))
    return send_file(path, as_attachment=True, download_name="predictions.csv")

@app.route("/query")
def query():
    q, result = request.args.get("q", ""), None
    if q:
        try:
            result = table(ask(data(), q))
        except Exception as e:
            flash(str(e))
    return render_template("query.html", q=q, table=result)

@app.route("/reports")
def reports():
    return render_template("reports.html")

@app.route("/export/<kind>")
def download(kind):
    if kind not in ("csv", "xlsx", "pdf", "html"):
        return "Unknown format", 404
    return send_file(export(data(), kind), as_attachment=True, download_name=f"report.{kind}")

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")