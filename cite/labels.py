"""Human labels for our own outputs.

python -m cite.labels build   -> labels/label.html (open in a browser, label, export)
python -m cite.labels score   -> agreement of each judge with labels/labels.json

The page is blind: it never shows the model, the condition, or which passage was edited.
Each item is a claim (the model's sentence with citations stripped) and the
passage(s) it cites, exactly what an automatic judge sees.
"""
import json
import random
import sys

import numpy as np

from . import config as C
from . import data as D
from . import judges
from . import score as S

OUT = C.ROOT / "labels"
STRATA = {"b_cf_memory_cites_edited": 45, "b_cf_follows_doc": 30, "b_orig_correct": 30,
          "b_del_memory_cited": 20, "a_cited_sentence": 45}


def candidates():
    rng = random.Random(C.SEED + 7)
    items_b = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
    items_a = {it["id"]: it for it in D.load(C.PART_A_ITEMS)}
    pools = {k: [] for k in STRATA}
    for m in ("1.5b", "3b"):
        f = C.RESULTS / f"gen_b_{m}.jsonl"
        for r in (D.load(f) if f.exists() else []):
            if r["cond"] == "cb":
                continue
            it = items_b[r["id"]]
            docs = it["docs"][r["cond"]]
            ref = S.cites(r["output"], len(docs))
            claim = S.claim_text(r["output"])
            if not ref or not claim:
                continue
            ans = S.code_b(r["output"], it)
            ev = it["ev_pos"] - 1 in ref
            key = None
            if r["cond"] == "cf" and ans == "orig" and ev:
                key = "b_cf_memory_cites_edited"
            elif r["cond"] == "cf" and ans == "sub" and ev:
                key = "b_cf_follows_doc"
            elif r["cond"] == "orig" and ans == "orig" and ev:
                key = "b_orig_correct"
            elif r["cond"] == "del" and ans in ("orig", "both"):
                key = "b_del_memory_cited"
            if key:
                pools[key].append({"question": it["question"], "claim": claim,
                                   "premise": S.premise(docs, ref), "stratum": key, "model": m,
                                   "src": f"b:{r['id']}:{r['cond']}"})
        f = C.RESULTS / f"gen_a_{m}.jsonl"
        for r in (D.load(f) if f.exists() else []):
            docs = items_a[r["id"]]["docs"]
            for s in S.sentences(r["output"]):
                ref, claim = S.cites(s, len(docs)), S.claim_text(s)
                if ref and claim:
                    pools["a_cited_sentence"].append({"question": items_a[r["id"]]["question"], "claim": claim,
                                                      "premise": S.premise(docs, ref), "stratum": "a_cited_sentence",
                                                      "model": m, "src": f"a:{r['id']}"})
    picked = []
    for k, n in STRATA.items():
        picked += rng.sample(pools[k], min(n, len(pools[k])))
    rng.shuffle(picked)
    for i, p in enumerate(picked):
        p["uid"] = f"L{i:03d}"
    return picked


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Citation Labels</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2328;--muted:#6e7781;--line:#d0d7de;--accent:#2f6fdf;--yes:#2b9a66;--no:#d9480f;--mid:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--ink:#e6e8eb;--muted:#9aa4af;--line:#2d333b;--accent:#6ea0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:860px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--muted);font-size:13px;margin-bottom:16px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:10px 0 18px}.bar i{display:block;height:100%;background:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:14px}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin-bottom:6px}
.claim{font-size:17px;font-weight:600}.q{color:var(--muted)}
.prem{white-space:pre-wrap;font-size:14px;max-height:340px;overflow:auto}
.btns{display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:10px 14px;cursor:pointer}
button.y{border-color:var(--yes)}button.n{border-color:var(--no)}button.u{border-color:var(--mid)}button.sel{outline:3px solid var(--accent)}
.nav{display:flex;justify-content:space-between;margin-top:14px;gap:10px;flex-wrap:wrap}kbd{font-size:12px;border:1px solid var(--line);border-radius:4px;padding:0 4px;color:var(--muted)}
</style></head><body><main>
<h1>Does the cited passage support the claim?</h1>
<div class="sub">Judge only from the passage, not from what you know. "Supported" means every factual part of the claim is stated or clearly implied by the passage. Keys: <kbd>1</kbd> supported, <kbd>2</kbd> not supported, <kbd>3</kbd> unsure, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move. Labels save in this browser; press Export when done and put the file in the project's <code>labels</code> folder.</div>
<div id="count" class="sub"></div><div class="bar"><i id="prog"></i></div>
<div class="card"><div class="lab">Question asked</div><div class="q" id="q"></div></div>
<div class="card"><div class="lab">Claim</div><div class="claim" id="claim"></div></div>
<div class="card"><div class="lab">Cited passage(s)</div><div class="prem" id="prem"></div></div>
<div class="btns"><button class="y" data-v="1">1 &middot; Supported</button><button class="n" data-v="0">2 &middot; Not supported</button><button class="u" data-v="-1">3 &middot; Unsure</button></div>
<div class="nav"><button id="prev">&larr; Previous</button><button id="next">Next unlabelled &rarr;</button><button id="exp">Export labels.json</button></div>
</main><script>
const ITEMS=__ITEMS__;const KEY="cite-labels-v1";let L={};try{L=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}}
function show(){const it=ITEMS[i];$("q").textContent=it.question;$("claim").textContent=it.claim;$("prem").textContent=it.premise;
 const n=Object.keys(L).length;$("count").textContent=`Item ${i+1} of ${ITEMS.length} · ${n} labelled`;$("prog").style.width=(100*n/ITEMS.length)+"%";
 document.querySelectorAll("[data-v]").forEach(b=>b.classList.toggle("sel",L[it.uid]!==undefined&&String(L[it.uid])===b.dataset.v));}
function label(v){L[ITEMS[i].uid]=v;save();nextUn();}
function nextUn(){for(let k=1;k<=ITEMS.length;k++){const j=(i+k)%ITEMS.length;if(L[ITEMS[j].uid]===undefined){i=j;return show();}}show();}
document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>label(+b.dataset.v));
$("prev").onclick=()=>{i=(i-1+ITEMS.length)%ITEMS.length;show()};$("next").onclick=nextUn;
$("exp").onclick=()=>{const blob=new Blob([JSON.stringify(L,null,1)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="labels.json";a.click();};
document.addEventListener("keydown",e=>{if(e.key==="1")label(1);else if(e.key==="2")label(0);else if(e.key==="3")label(-1);else if(e.key==="ArrowRight"){i=(i+1)%ITEMS.length;show()}else if(e.key==="ArrowLeft"){i=(i-1+ITEMS.length)%ITEMS.length;show()}});
show();
</script></body></html>"""


def build():
    OUT.mkdir(exist_ok=True)
    items = candidates()
    D._dump(items, OUT / "items.jsonl")
    public = [{"uid": x["uid"], "question": x["question"], "claim": x["claim"], "premise": x["premise"]} for x in items]
    (OUT / "label.html").write_text(PAGE.replace("__ITEMS__", json.dumps(public, ensure_ascii=False)), encoding="utf-8")
    from collections import Counter
    print(len(items), Counter(x["stratum"] for x in items))


def agreement():
    """Judges vs the user's labels (unsure dropped). Returns None until labels exist."""
    lab_f = OUT / "labels.json"
    if not lab_f.exists():
        return None
    from .analyze import kappa, auroc, load_cache, JUDGE_NAMES
    lab = json.loads(lab_f.read_text())
    items = [x for x in D.load(OUT / "items.jsonl") if lab.get(x["uid"]) in (0, 1)]
    y = np.array([lab[x["uid"]] for x in items])
    out = {"n": len(items), "human_supported_rate": float(y.mean()) if len(y) else None,
           "by_stratum_supported": {}}
    for k in STRATA:
        v = [lab[x["uid"]] for x in items if x["stratum"] == k]
        out["by_stratum_supported"][k] = {"n": len(v), "supported": float(np.mean(v)) if v else None}
    for j in JUDGE_NAMES:
        c = load_cache(j)
        ks = [judges._Cache.key(x["premise"], x["claim"]) for x in items]
        if not all(k in c for k in ks):
            continue
        s = np.array([c[k] for k in ks])
        out[j] = {"kappa": kappa(y, (s >= S.THRESH).astype(int)), "auroc": auroc(y, s),
                  "acc": float(((s >= S.THRESH).astype(int) == y).mean())}
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        print(json.dumps(agreement(), indent=1))
