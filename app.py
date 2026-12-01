"""Web interface for the PTB-XL model: upload an ECG, see what the model finds.

Run it:
    cd E:\\cardio\\CVDLLM
    venv\\Scripts\\activate
    $env:TASK="multilabel"; $env:GRAPH_MODE="prior"; python app.py

then open http://127.0.0.1:5000 in a browser.

Accepts either:
  - a WFDB recording: select BOTH the .hea and the .dat file together
  - a CSV: 12 columns (leads) x N rows (samples), no header

Lead order must be PTB-XL's: I, II, III, aVR, aVL, aVF, V1..V6.

The prediction path is the same code predict.py uses, so the interface and the
terminal always agree.

NOT A MEDICAL DEVICE. Research output on a model trained only on PTB-XL.
"""
import os, io, json, glob, base64, tempfile, shutil

os.environ.setdefault("TASK", "multilabel")
os.environ.setdefault("GRAPH_MODE", "prior")
os.environ["QUICK"] = "0"

import numpy as np
from flask import Flask, request, render_template_string

import ptbxl_train as P
from tune_thresholds import load_models, ensemble_proba
from predict import to_model_shape, FULL_NAME, TARGET_FS

CLASSES = P.CLASSES
TASK, MODE = P.TASK, P.GRAPH_MODE

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024        # 32 MB upload cap

print("Loading models, this happens once...")
MODELS, MU, SD = load_models(TASK, MODE)

_tf = f"thresholds_{TASK}_{MODE}.json"
if os.path.exists(_tf):
    THR = json.load(open(_tf))["thresholds"]
    THR_NOTE = "class thresholds tuned on the validation fold"
else:
    THR = {c: 0.5 for c in CLASSES}
    THR_NOTE = "default 0.5 threshold - run tune_thresholds.py to improve HYP recall"
print(f"Ready: {len(MODELS)} seeds, {THR_NOTE}")


def ecg_png(x):
    """12-lead preview as a base64 PNG. Returns None if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, axes = plt.subplots(6, 2, figsize=(11, 7), sharex=True)
    t = np.arange(x.shape[1]) / TARGET_FS
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    for i, ax in enumerate(axes.T.flatten()):
        ax.plot(t, x[i], linewidth=0.7, color="#c0392b")
        ax.set_ylabel(names[i], rotation=0, labelpad=16, fontsize=9, va="center")
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.tick_params(labelsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1, 0].set_xlabel("seconds", fontsize=8)
    axes[-1, 1].set_xlabel("seconds", fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def load_upload(files, fs_override):
    """Uploaded files -> (12, 1000) at 100 Hz. Raises ValueError with a readable message."""
    names = [f.filename for f in files if f and f.filename]
    if not names:
        raise ValueError("No file selected.")

    tmp = tempfile.mkdtemp()
    try:
        saved = []
        for f in files:
            if f and f.filename:
                p = os.path.join(tmp, os.path.basename(f.filename))
                f.save(p)
                saved.append(p)

        csvs = [p for p in saved if p.lower().endswith((".csv", ".txt"))]
        heas = [p for p in saved if p.lower().endswith(".hea")]

        if csvs:
            arr = np.loadtxt(csvs[0], delimiter=",")
            return to_model_shape(arr, fs_override or TARGET_FS), os.path.basename(csvs[0])

        if heas:
            base = heas[0][:-4]
            if not os.path.exists(base + ".dat"):
                raise ValueError("Found a .hea file but no matching .dat. "
                                 "Select both files together before uploading.")
            import wfdb
            sig, fields = wfdb.rdsamp(base)
            return (to_model_shape(sig, fs_override or fields["fs"]),
                    os.path.basename(base))

        raise ValueError("Upload either a CSV, or a .hea and .dat pair selected together.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ECG Findings</title>
<style>
  :root{--bg:#f6f7f9;--card:#fff;--ink:#16181d;--muted:#6b7280;--line:#e4e7eb;--accent:#b03a2e;}
  @media (prefers-color-scheme:dark){:root:not([data-theme=light]){
    --bg:#15171c;--card:#1c1f26;--ink:#e8eaed;--muted:#9aa1ab;--line:#2b2f38;--accent:#e06c5b;}}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,
       "Segoe UI",Roboto,sans-serif;padding:32px 16px;}
  .wrap{max-width:860px;margin:0 auto}
  h1{font-size:23px;margin:0 0 4px}
  .sub{color:var(--muted);font-size:13px;margin-bottom:24px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px;margin-bottom:18px}
  input[type=file]{width:100%;padding:11px;border:1px dashed var(--line);border-radius:8px;
       background:transparent;color:var(--ink);margin-bottom:12px}
  label{font-size:13px;color:var(--muted);display:block;margin-bottom:6px}
  input[type=number]{padding:8px;border:1px solid var(--line);border-radius:7px;width:130px;
       background:transparent;color:var(--ink)}
  button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:11px 22px;
       font-size:15px;font-weight:600;cursor:pointer;margin-top:14px}
  button:hover{opacity:.9}
  .row{display:flex;align-items:center;gap:12px;padding:11px 0;border-bottom:1px solid var(--line)}
  .row:last-child{border-bottom:0}
  .nm{flex:0 0 210px;font-size:14px}
  .bar{flex:1;height:9px;background:var(--line);border-radius:5px;overflow:hidden}
  .fill{height:100%;background:var(--muted);border-radius:5px}
  .hit .fill{background:var(--accent)}
  .hit .nm{font-weight:650}
  .pct{flex:0 0 108px;text-align:right;font-variant-numeric:tabular-nums;font-size:13px;color:var(--muted)}
  .flag{flex:0 0 42px;text-align:right;font-size:12px;font-weight:700;color:var(--accent)}
  .summary{font-size:16px;margin:16px 0 0;padding-top:14px;border-top:1px solid var(--line)}
  .err{color:var(--accent);font-weight:600}
  .note{font-size:12px;color:var(--muted);margin-top:22px;line-height:1.6}
  img{width:100%;border-radius:8px;margin-top:6px}
  code{background:var(--line);padding:1px 5px;border-radius:4px;font-size:12px}
</style></head><body><div class="wrap">

<h1>ECG Findings</h1>
<div class="sub">12-lead diagnostic superclass model &middot; {{ mode }} &middot;
  {{ n_models }} seeds averaged &middot; {{ thr_note }}</div>

{% if error %}<div class="card"><span class="err">Could not read that: {{ error }}</span></div>{% endif %}

{% if results %}
<div class="card">
  <div class="sub" style="margin:0 0 14px">Result for {{ src_name }}</div>
  {% for r in results %}
  <div class="row {{ 'hit' if r.hit }}">
    <div class="nm">{{ r.full }} <span style="color:var(--muted)">({{ r.name }})</span></div>
    <div class="bar"><div class="fill" style="width:{{ (r.p*100)|round(1) }}%"></div></div>
    <div class="pct">{{ '%.3f'|format(r.p) }} / {{ '%.2f'|format(r.t) }}</div>
    <div class="flag">{{ 'YES' if r.hit else '' }}</div>
  </div>
  {% endfor %}
  <p class="summary"><strong>Flagged:</strong> {{ flagged }}</p>
</div>
{% if png %}<div class="card"><label>Signal as the model received it (100 Hz, 10 s)</label>
<img src="data:image/png;base64,{{ png }}"></div>{% endif %}
{% endif %}

<div class="card">
  <form method="post" enctype="multipart/form-data">
    <label>WFDB recording (select the .hea <em>and</em> .dat together), or a 12-column CSV</label>
    <input type="file" name="files" multiple required>
    <label>Sampling rate in Hz &mdash; only needed for CSV, or to override the header</label>
    <input type="number" name="fs" step="any" placeholder="e.g. 500">
    <br><button type="submit">Analyse</button>
  </form>
</div>

<p class="note">
Each row shows the predicted probability against that class's decision threshold.
Thresholds were selected on the PTB-XL validation fold and frozen; the test fold played no part.<br><br>
<strong>This is not a medical device and its output is not a diagnosis.</strong>
The model was trained and tested only on PTB-XL &mdash; 10-second resting ECGs at
standard lead placement, largely from European adults &mdash; and has never been
validated on another population, on other recording equipment, or in clinical use.
</p>

</div></body></html>"""


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = dict(mode=MODE, n_models=len(MODELS), thr_note=THR_NOTE,
               results=None, error=None, png=None, src_name="", flagged="")
    if request.method == "POST":
        incoming = request.files.getlist("files")
        print(f"\n[upload] {len(incoming)} file(s): {[f.filename for f in incoming]}")
        try:
            fs_raw = (request.form.get("fs") or "").strip()
            x, source = load_upload(incoming, float(fs_raw) if fs_raw else None)
            print(f"[upload] parsed {source}, signal shape {x.shape}")

            xn = ((x[None, ...] - MU) / SD).astype(np.float32)
            probs = ensemble_proba(MODELS, xn)[0]
            print("[upload] " + "  ".join(f"{c}={probs[i]:.3f}" for i, c in enumerate(CLASSES)))

            rows = [dict(name=c, full=FULL_NAME[c], p=float(probs[i]),
                         t=float(THR[c]), hit=bool(probs[i] >= THR[c]))
                    for i, c in enumerate(CLASSES)]
            rows.sort(key=lambda r: -r["p"])
            hits = [r["name"] for r in rows if r["hit"]]

            ctx.update(results=rows, src_name=source, png=ecg_png(x),
                       flagged=", ".join(hits) if hits else "nothing above threshold")
            print(f"[upload] rendering {len(rows)} rows, flagged: {ctx['flagged']}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            ctx["error"] = f"{e.__class__.__name__}: {e}"
    return render_template_string(PAGE, **ctx)


if __name__ == "__main__":
    print("\nOpen http://127.0.0.1:5000 in your browser.  Ctrl+C to stop.\n")
    app.run(host="127.0.0.1", port=5000, debug=False)