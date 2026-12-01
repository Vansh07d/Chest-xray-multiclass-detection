"""Demo web UI for the CXR pipeline.

 * "Random test image": picks an unseen test-split X-ray automatically, shows what the model
   classifies it as AND the true label, with a match / miss verdict.
 * Or upload your own PNG/JPG (if it is a dataset image, its true label is looked up by file name).

Run from the project folder (the one containing configs/ and cxr/):
    python app.py --run dn121_v2
then open http://127.0.0.1:8000   (standard library + your pipeline only)
Research prototype - NOT a diagnostic device.
"""
import argparse
import base64
import json
import random
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from cxr.config import load_config
from cxr.infer import predict_image

MAX_BYTES = 25 * 1024 * 1024
ALLOWED = {".png", ".jpg", ".jpeg"}
LOCK = threading.Lock()          # one prediction at a time (single GPU)
S = {}                           # run state: cfg, run_dir, classes, truth lookup, test table


def load_truth(cfg):
    """image name -> (finding_labels, split) from the splits written by `cxr prepare`."""
    truth, test = {}, None
    for name in ("train", "val", "test"):
        f = cfg.splits_dir / f"{name}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for im, lab in zip(df["image"], df["finding_labels"]):
            truth[im] = (lab, name)
        if name == "test":
            test = df
    return truth, test


def analyze(img_path, true_labels=None, split=None):
    classes = S["cfg"].data.classes
    with tempfile.TemporaryDirectory() as td:
        with LOCK:
            res = predict_image(S["cfg"], S["run_dir"], img_path, out_dir=Path(td) / "out")
        overlay = res.pop("_overlay", None)
        disc = res.pop("_disclaimer", "")
        b64 = base64.b64encode(Path(overlay).read_bytes()).decode() if overlay else None
    pred = sorted([c for c in classes if res[c]["above_threshold"]], key=lambda c: -res[c]["probability"])
    thr = S["thr"]
    top = max(classes, key=lambda c: res[c]["probability"] / max(thr[c], 1e-6))   # closest to its own threshold
    cam_for = pred if pred else [max(classes, key=lambda c: res[c]["probability"])]  # same rule as predict_image
    out = {"results": res, "overlay": b64, "disclaimer": disc, "predicted": pred, "top": top,
           "thr": thr, "cam_for": cam_for, "truth": None}
    if true_labels is not None:
        t = [c for c in classes if c in true_labels.split("|")]
        out["truth"] = {"labels": true_labels, "split": split, "in_classes": t,
                        "matched": [c for c in pred if c in t],
                        "missed": [c for c in t if c not in pred],
                        "false_alarm": [c for c in pred if c not in t]}
    return out


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CXR Demo</title>
<style>
:root{--bg:#0f1419;--card:#1a212b;--line:#2a3441;--fg:#e6edf3;--mut:#8b98a5;--acc:#4da3ff;--hit:#ff6b5e;--ok:#3ecf8e;--warn:#f5b942}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px}h1{font-size:22px;margin:0 0 4px}
.sub{color:var(--mut);margin:0 0 20px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.ctl{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
select{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px}
img{max-width:100%;border-radius:8px;display:block}
.row{display:grid;grid-template-columns:110px 1fr 56px;gap:8px;align-items:center;margin:8px 0;font-size:14px}
.bar{position:relative;height:10px;background:var(--line);border-radius:5px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
.bar>u{position:absolute;top:-3px;bottom:-3px;width:2px;background:#fff;opacity:.85}.row.hit .bar>i{background:var(--hit)}.row.hit b{color:var(--hit)}.tag{font-size:12.5px;color:var(--mut)}
.warn{margin-top:16px;color:var(--mut);font-size:12.5px}#status{color:var(--mut);margin-top:10px}
button{background:var(--acc);color:#04121f;border:0;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer}
button.sec{background:var(--line);color:var(--fg)}button:disabled{opacity:.5;cursor:default}h2{font-size:15px;margin:0 0 10px}
#verdict{display:none;margin-top:16px}.big{font-size:19px;font-weight:700}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px;font-weight:600;margin:2px 4px 2px 0}
.ok{background:#12372b;color:var(--ok)}.bad{background:#3d1a17;color:var(--hit)}.mid{background:#3b2f12;color:var(--warn)}
.kv{margin-top:8px;font-size:14px}.kv span{color:var(--mut)}
</style></head><body><main>
<h1>Chest X-ray classifier</h1><p class="sub">Model: <b id="run"></b> &middot; 7 findings (multi-label)</p>
<div class="card"><div class="ctl">
 <select id="cls"></select><button id="rnd">Random test image</button>
 <span class="tag">or</span><button class="sec" id="up">Upload your own</button>
 <input id="file" type="file" accept=".png,.jpg,.jpeg,image/png,image/jpeg" hidden></div>
 <div id="status"></div></div>
<div class="card" id="verdict"></div>
<div class="grid" style="margin-top:16px"><div class="card"><h2>X-ray</h2><img id="prev" alt=""></div>
<div class="card"><h2>Model probabilities</h2><div id="res" class="tag">Nothing yet.</div></div></div>
<div class="card" style="margin-top:16px"><h2>Grad-CAM (where the model looked for the finding)</h2>
<img id="cam" alt=""><div id="camnote" class="tag">Nothing yet.</div></div>
<p class="warn" id="disc"></p></main>
<script>
const $=s=>document.querySelector(s);const pills=(a,c)=>a.length?a.map(x=>`<span class="pill ${c}">${x}</span>`).join(''):'<span class="tag">none</span>';
fetch('/info').then(r=>r.json()).then(j=>{$('#run').textContent=j.run;
 $('#cls').innerHTML='<option value="any">Any test image</option><option value="healthy">Healthy (no target finding)</option>'+j.classes.map(c=>`<option>${c}</option>`).join('')});
function render(j){
 const rows=Object.entries(j.results).sort((a,b)=>b[1].probability-a[1].probability);
 $('#res').className='';$('#res').innerHTML=rows.map(([c,v])=>
  `<div class="row ${v.above_threshold?'hit':''}"><span>${c}</span><div class="bar"><i style="width:${(v.probability*100).toFixed(1)}%"></i><u style="left:${(j.thr[c]*100).toFixed(1)}%" title="decision threshold"></u></div><b>${(v.probability*100).toFixed(1)}%</b></div>`).join('')
  +'<div class="tag">White tick = that finding\\'s decision threshold. A finding counts as detected (red) only when its bar passes its tick.</div>';
 if(j.overlay){$('#cam').src='data:image/png;base64,'+j.overlay;$('#camnote').textContent='Heatmap for: '+j.cam_for.join(', ')+(j.predicted.length?'':' (highest-probability finding; nothing passed its threshold)')}
 let h='<div class="big">Model classifies as: '+(j.predicted.length?j.predicted.join(', '):'No finding (healthy)')+'</div>';
 if(!j.predicted.length)h+='<div class="tag">Closest to a call: '+j.top+' at '+(j.results[j.top].probability*100).toFixed(1)+'%, but it needs '+(j.thr[j.top]*100).toFixed(1)+'% to count as detected.</div>';
 const t=j.truth;
 if(t){const exact=!t.missed.length&&!t.false_alarm.length;const healthyOK=!t.in_classes.length&&!j.predicted.length;
  const tl=t.labels==='No Finding'?'No finding (healthy)':t.labels.replaceAll('|',', ');
  h+='<div class="kv"><span>True label:</span> <b>'+tl+'</b> <span>('+t.split+' split)</span></div>';
  h+='<div class="kv"><span>Correct:</span> '+(healthyOK?'<span class="pill ok">No finding</span>':pills(t.matched,'ok'))+' <span>Missed:</span> '+pills(t.missed,'bad')+' <span>False alarm:</span> '+pills(t.false_alarm,'mid')+'</div>';
  h+='<div class="kv">'+(exact?'<span class="pill ok">Correct: matches the true label</span>':'')+(t.split!=='test'?'<span class="pill mid">Image was in the training/validation data - not a fair test</span>':'')+'</div>';
 }else h+='<div class="tag kv">True label unknown for this image (not found in the dataset splits).</div>';
 $('#verdict').style.display='block';$('#verdict').innerHTML=h;$('#disc').textContent=j.disclaimer}
async function call(p,opts){$('#status').textContent='Analyzing...';$('#rnd').disabled=$('#up').disabled=true;
 try{const r=await fetch(p,opts);const j=await r.json();if(!r.ok)throw new Error(j.error||r.statusText);
  if(j.image)$('#prev').src='data:image/png;base64,'+j.image;render(j);$('#status').textContent=j.name?('Image: '+j.name):'Done.'}
 catch(e){$('#status').textContent='Error: '+e.message}
 $('#rnd').disabled=$('#up').disabled=false}
$('#rnd').onclick=()=>call('/random?cls='+encodeURIComponent($('#cls').value));
$('#up').onclick=()=>$('#file').click();
$('#file').onchange=e=>{const f=e.target.files[0];if(!f)return;$('#prev').src=URL.createObjectURL(f);
 call('/predict',{method:'POST',headers:{'X-Filename':f.name},body:f})};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code, msg):
        self._send(code, json.dumps({"error": msg}))

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif u.path == "/info":
                self._send(200, json.dumps({"run": S["run_dir"].name, "classes": S["cfg"].data.classes}))
            elif u.path == "/random":
                self._random(parse_qs(u.query).get("cls", ["any"])[0])
            else:
                self._err(404, "not found")
        except Exception as e:
            self._err(500, f"{type(e).__name__}: {e}")

    def _random(self, cls):
        test = S["test"]
        if test is None or test.empty:
            return self._err(400, "work/splits/test.csv not found - run `cxr prepare` first")
        classes = S["cfg"].data.classes
        if cls == "healthy":
            pool = test[test[classes].sum(axis=1) == 0]
        elif cls in classes:
            pool = test[test[cls] == 1]
        else:
            pool = test
        if pool.empty:
            return self._err(400, f"no test images for '{cls}'")
        row = pool.iloc[random.randrange(len(pool))]
        p = Path(row["path"])
        if not p.exists():
            return self._err(400, f"image file missing on disk: {p}")
        out = analyze(p, row["finding_labels"], "test")
        out["image"] = base64.b64encode(p.read_bytes()).decode()
        out["name"] = row["image"]
        self._send(200, json.dumps(out))

    def do_POST(self):
        if self.path != "/predict":
            return self._err(404, "not found")
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BYTES:
                return self._err(400, "empty or too large (max 25 MB)")
            fname = Path(self.headers.get("X-Filename", "x.png")).name
            suffix = Path(fname).suffix.lower()
            if suffix not in ALLOWED:
                return self._err(400, "please upload a PNG or JPG image")
            raw = self.rfile.read(n)
            with tempfile.TemporaryDirectory() as td:
                img = Path(td) / f"upload{suffix}"
                img.write_bytes(raw)
                lab, split = S["truth"].get(fname, (None, None))
                out = analyze(img, lab, split)
            self._send(200, json.dumps(out))
        except Exception as e:  # show the real reason in the UI
            self._err(500, f"{type(e).__name__}: {e}")

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dn121_v2", help="run name or path (folder under work/runs)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=None, help="fix the order of 'Random test image' picks (repeatable demo)")
    a = ap.parse_args()
    if a.seed is not None:
        random.seed(a.seed)
    cfg = load_config(a.config, [])
    run_dir = Path(a.run) if Path(a.run).exists() else cfg.runs_dir / a.run
    if not (run_dir / "best.pt").exists():
        raise SystemExit(f"No best.pt in {run_dir} - check --run (train that run first).")
    truth, test = load_truth(cfg)
    thr = json.loads((run_dir / "thresholds.json").read_text())["thresholds"]
    S.update(cfg=cfg, run_dir=run_dir, truth=truth, test=test, thr=thr)
    print(f"Serving run '{run_dir.name}' | {len(truth)} labelled images known | http://127.0.0.1:{a.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()