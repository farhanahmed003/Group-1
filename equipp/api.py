"""Minimal navigator-facing HTTP interface (Flask): /health, /score, /dashboard."""
import html
import pandas as pd
from flask import Flask,jsonify,request

def create_app(service):
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=service.active.version if service.active else "rules_only_fallback")

    @app.post("/score")
    def score():
        recs = request.get_json(force=True)
        res, q, stats = service.run_batch(pd.DataFrame(recs))
        out = [dict(patient_id=r.patient_id, score=None if pd.isna(r.score) else round(float(r.score), 4),
                    interval=[None if pd.isna(r.lo) else round(float(r.lo), 4), None if pd.isna(r.hi) else round(float(r.hi), 4)],
                    flag=bool(r.flag), reason=r.reason, drivers=r.drivers) for r in res.itertuples()]
        return jsonify(results=out, quarantined=[dict(patient_id=str(a), reason=b) for a, b in zip(q.get("patient_id", []), q.get("reason", []))], stats=stats)

    @app.get("/dashboard")
    def dashboard():
        res = service.last
        if res is None:
            return "<p>No batch scored yet.</p>"
        f = res[res.flag].sort_values("rank").head(50)
        rows = "".join(f"<tr><td>{html.escape(str(r.patient_id))}</td><td>{r.score:.3f}</td><td>{html.escape(r.reason)}</td>"
                       f"<td>{html.escape(', '.join(r.drivers))}</td></tr>" for r in f.itertuples())
        return ("<h1>EquiPP navigator worklist (decision support only)</h1><table border=1>"
                "<tr><th>Patient</th><th>Risk</th><th>Reason</th><th>Top drivers</th></tr>" + rows + "</table>")
    return app
