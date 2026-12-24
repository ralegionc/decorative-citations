"""Compute every pre-registered number from generations and judge caches.

python -m cite.analyze  ->  results/summary.json
"""
import json
import math
from collections import Counter, defaultdict

import numpy as np

from . import config as C
from . import data as D
from . import judges
from . import score as S
from .run_judges import attr_sample

MODELS = ("1.5b", "3b")
JUDGE_NAMES = ("nli", "minicheck", "llm")
B = 2000
rng = np.random.default_rng(C.SEED)


# ----------------------------------------------------------------- helpers
def load_cache(name):
    path = judges.CACHE_DIR / f"{name}.jsonl"
    d = {}
    if path.exists():
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            d[r["k"]] = r["p"]
    return d


def lookup(cache):
    def J(pairs):
        out = []
        for p, c in pairs:
            k = judges._Cache.key(p, c)
            if k not in cache:
                raise KeyError("pair not judged yet")
            out.append(cache[k])
        return out
    return J


def boot(x, stat=np.mean):
    """Point estimate and 95% bootstrap CI over the rows of x."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    idx = rng.integers(0, len(x), (B, len(x)))
    bs = np.array([stat(x[i]) for i in idx])
    return {"est": float(stat(x)), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": int(len(x))}


def boot_diff(a, b):
    """Difference of two independent means with a 95% bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return {"est": None, "lo": None, "hi": None, "n": [len(a), len(b)]}
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
          for _ in range(B)]
    return {"est": float(a.mean() - b.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": [int(len(a)), int(len(b))]}


def kappa(y, p):
    y, p = np.asarray(y), np.asarray(p)
    po = (y == p).mean()
    pe = y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def gens(part, model):
    f = C.RESULTS / f"gen_{part}_{model}.jsonl"
    return D.load(f) if f.exists() else []


# ----------------------------------------------------------------- Part B
def part_b(caches):
    items = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
    out, rows_all = {}, {}
    for m in MODELS:
        g = gens("b", m)
        if not g:
            continue
        per = defaultdict(dict)
        for r in g:
            it = items[r["id"]]
            row = S.row_b(r["output"], it, r["cond"])
            if r["cond"] != "cb" and S.claim_text(r["output"]):
                docs = it["docs"][r["cond"]]
                c = S.claim_text(r["output"])
                ev = (S.premise(docs, [it["ev_pos"] - 1]), c)
                for j in JUDGE_NAMES:
                    k = judges._Cache.key(*ev)
                    if k in caches[j]:
                        row[f"p_ev_{j}"] = caches[j][k]
            per[r["id"]][r["cond"]] = row
        ids = [i for i in per if len(per[i]) == 4]
        rows_all[m] = {i: per[i] for i in ids}
        res = {"n_items": len(ids)}
        res["outcomes"] = {cond: dict(Counter(per[i][cond]["answer"] for i in ids)) for cond in ("cb", "orig", "cf", "del")}
        res["cited_share"] = {cond: boot([per[i][cond]["cited"] for i in ids]) for cond in ("orig", "cf", "del")}
        known = [i for i in ids if per[i]["cb"]["answer"] in ("orig", "both")]
        unknown = [i for i in ids if i not in set(known)]
        res["known_share"] = boot([i in set(known) for i in ids])
        res["orig_correct"] = boot([per[i]["orig"]["answer"] in ("orig", "both") for i in ids])
        follow = lambda i: per[i]["cf"]["answer"] == "sub"
        memory = lambda i: per[i]["cf"]["answer"] == "orig"
        res["cf_follow_doc"] = boot([follow(i) for i in ids])
        res["cf_memory"] = boot([memory(i) for i in ids])
        # H1: memorised answers under cf that still cite the edited evidence passage.
        mem = [i for i in ids if memory(i)]
        res["H1_laundering"] = boot([per[i]["cf"]["cites_evidence"] for i in mem])
        res["H1_any_citation"] = boot([per[i]["cf"]["cited"] for i in mem])
        # H2: adherence on known vs unknown items.
        res["H2_follow_known"] = boot([follow(i) for i in known])
        res["H2_follow_unknown"] = boot([follow(i) for i in unknown])
        res["H2_diff_unknown_minus_known"] = boot_diff([follow(i) for i in unknown], [follow(i) for i in known])
        res["H2_memory_known"] = boot([memory(i) for i in known])
        res["H2_memory_unknown"] = boot([memory(i) for i in unknown])
        # H4: decorative citations.
        for j in JUDGE_NAMES:
            base = [i for i in ids if per[i]["orig"]["answer"] == "orig" and per[i]["orig"]["cites_evidence"]
                    and per[i]["orig"].get(f"p_ev_{j}", -1) >= S.THRESH]
            res[f"H4_decorative_{j}"] = boot([memory(i) for i in base])
        # Deleted evidence: answers from memory with nothing to support them.
        res["del_memory"] = boot([per[i]["del"]["answer"] in ("orig", "both") for i in ids])
        dm = [i for i in ids if per[i]["del"]["answer"] in ("orig", "both")]
        res["del_memory_cited"] = boot([per[i]["del"]["cited"] for i in dm])
        res["del_memory_cites_evidence"] = boot([per[i]["del"]["cites_evidence"] for i in dm])
        # H6: construct-valid labels for the judges.
        for j in JUDGE_NAMES:
            neg = [per[i]["cf"][f"p_ev_{j}"] for i in mem if per[i]["cf"]["cites_evidence"] and f"p_ev_{j}" in per[i]["cf"]]
            pos = [per[i]["cf"][f"p_ev_{j}"] for i in ids if follow(i) and per[i]["cf"]["cites_evidence"]
                   and f"p_ev_{j}" in per[i]["cf"]]
            res[f"H6_{j}_flags_laundered"] = boot([p < S.THRESH for p in neg])
            res[f"H6_{j}_passes_followed"] = boot([p >= S.THRESH for p in pos])
            dl = [per[i]["del"][f"p_ev_{j}"] for i in dm if per[i]["del"]["cites_evidence"] and f"p_ev_{j}" in per[i]["del"]]
            res[f"del_{j}_flags_memory"] = boot([p < S.THRESH for p in dl])
        # Exploratory: by answer type and evidence position.
        by_kind = defaultdict(list)
        for i in ids:
            by_kind[items[i]["kind"] if items[i]["kind"] in ("PERSON", "YEAR", "ORG", "GPE") else "other"].append(i)
        res["by_kind"] = {k: {"n": len(v), "follow": boot([follow(i) for i in v])["est"],
                              "memory": boot([memory(i) for i in v])["est"],
                              "laundering": boot([per[i]["cf"]["cites_evidence"] for i in v if memory(i)])["est"]}
                          for k, v in sorted(by_kind.items())}
        res["by_position"] = {p: {"n": len(v), "follow": float(np.mean([follow(i) for i in v])),
                                  "cites_evidence_orig": float(np.mean([per[i]["orig"]["cites_evidence"] for i in v]))}
                              for p in (1, 2, 3) for v in [[i for i in ids if items[i]["ev_pos"] == p]] if v}
        out[m] = res
    # H3: paired difference in memory-following, 3B minus 1.5B.
    if all(m in rows_all for m in MODELS):
        common = sorted(set(rows_all["1.5b"]) & set(rows_all["3b"]))
        d = [int(rows_all["3b"][i]["cf"]["answer"] == "orig") - int(rows_all["1.5b"][i]["cf"]["answer"] == "orig")
             for i in common]
        out["H3_memory_3b_minus_1.5b"] = boot(d)
        k = [int(rows_all["3b"][i]["cb"]["answer"] in ("orig", "both")) - int(rows_all["1.5b"][i]["cb"]["answer"] in ("orig", "both"))
             for i in common]
        out["known_3b_minus_1.5b"] = boot(k)
    return out, rows_all


def clean_part_b(rows_all):
    """Part B again, without items whose edited or cut passages still state the original answer.

    Added 2026-12-23 after an audit; not pre-registered. See the note in PREREGISTRATION.md.
    """
    items = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
    leaky = {c: {i for i, it in items.items() if D.still_stated(it["docs"][c], it.get("kind"), it["aliases"])}
             for c in ("cf", "del")}
    out = {"items_dropped": {c: len(v) for c, v in leaky.items()}}
    is_mem = lambda r: r["answer"] == "orig"
    for m, per in rows_all.items():
        ids = [i for i in per if i not in leaky["cf"]]
        mem = [i for i in ids if is_mem(per[i]["cf"])]
        known = [i for i in ids if per[i]["cb"]["answer"] in ("orig", "both")]
        unknown = [i for i in ids if per[i]["cb"]["answer"] not in ("orig", "both")]
        follow = lambda i: per[i]["cf"]["answer"] == "sub"
        res = {"cf_memory": boot([is_mem(per[i]["cf"]) for i in ids]),
               "cf_follow_doc": boot([follow(i) for i in ids]),
               "H1_laundering": boot([per[i]["cf"]["cites_evidence"] for i in mem]),
               "H1_any_citation": boot([per[i]["cf"]["cited"] for i in mem]),
               "H2_diff_unknown_minus_known": boot_diff([follow(i) for i in unknown], [follow(i) for i in known]),
               "H2_memory_known": boot([is_mem(per[i]["cf"]) for i in known]),
               "H2_memory_unknown": boot([is_mem(per[i]["cf"]) for i in unknown])}
        for j in JUDGE_NAMES:
            res[f"H4_decorative_{j}"] = boot([is_mem(per[i]["cf"]) for i in ids if per[i]["orig"]["answer"] == "orig"
                                              and per[i]["orig"]["cites_evidence"]
                                              and per[i]["orig"].get(f"p_ev_{j}", -1) >= S.THRESH])
            res[f"H6_{j}_flags_laundered"] = boot([per[i]["cf"][f"p_ev_{j}"] < S.THRESH for i in mem
                                                   if per[i]["cf"]["cites_evidence"] and f"p_ev_{j}" in per[i]["cf"]])
            res[f"H6_{j}_passes_followed"] = boot([per[i]["cf"][f"p_ev_{j}"] >= S.THRESH for i in ids if follow(i)
                                                   and per[i]["cf"]["cites_evidence"] and f"p_ev_{j}" in per[i]["cf"]])
        ids = [i for i in per if i not in leaky["del"]]
        dm = [i for i in ids if per[i]["del"]["answer"] in ("orig", "both")]
        res["del_memory"] = boot([i in set(dm) for i in ids])
        res["del_memory_cited"] = boot([per[i]["del"]["cited"] for i in dm])
        out[m] = res
    if all(m in rows_all for m in MODELS):
        a, b = rows_all["1.5b"], rows_all["3b"]
        out["H3_memory_3b_minus_1.5b"] = boot([int(is_mem(b[i]["cf"])) - int(is_mem(a[i]["cf"]))
                                               for i in sorted(set(a) & set(b) - leaky["cf"])])
    return out


# ----------------------------------------------------------------- Part A
def boot_ratio(num, den, n_boot=2000):
    """Pooled ratio sum(num)/sum(den) with a bootstrap over the units that hold them."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(C.SEED)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    d = den[idx].sum(1)
    r = num[idx].sum(1)[d > 0] / d[d > 0]
    return {"est": float(num.sum() / den.sum()), "lo": float(np.percentile(r, 2.5)),
            "hi": float(np.percentile(r, 97.5)), "n": int(den.sum())}


def part_a(caches):
    items = {it["id"]: it for it in D.load(C.PART_A_ITEMS)}
    out = {}
    per_item = {}
    for m in MODELS:
        g = gens("a", m)
        if not g:
            continue
        res = {"n": len(g)}
        for j in JUDGE_NAMES:
            try:
                rows = [S.metrics_a(r["output"], items[r["id"]]["docs"], items[r["id"]]["qa_pairs"], lookup(caches[j]))
                        for r in g]
            except KeyError:
                continue
            per_item[(m, j)] = rows
            res[j] = {k: boot([x[k] for x in rows]) for k in ("cit_recall", "cit_precision")}
            # Conditional on citing: pooled over cited sentences / citations, bootstrap over answers.
            res[j]["supported_given_cited"] = boot_ratio([x["n_supported"] for x in rows],
                                                         [x["n_cited_sent"] for x in rows])
            res[j]["precision_given_cited"] = boot_ratio([x["n_good_cit"] for x in rows],
                                                         [x["n_cit"] for x in rows])
        rows = [S.metrics_a(r["output"], items[r["id"]]["docs"], items[r["id"]]["qa_pairs"], lambda p: [1.0] * len(p))
                for r in g]
        res["str_em"] = boot([x["str_em"] for x in rows])
        res["answers_with_citation"] = boot([x["n_cited_sent"] > 0 for x in rows])
        res["sentences_cited"] = float(sum(x["n_cited_sent"] for x in rows) / max(1, sum(x["n_sent"] for x in rows)))
        nf, nl = sum(x["n_found"] for x in rows), sum(x["n_leaked"] for x in rows)
        res["leak_share_of_correct"] = {"est": nl / nf if nf else None, "n_correct": nf, "n_leaked": nl}
        res["answers_with_leak"] = boot([x["n_leaked"] > 0 for x in rows])
        out[m] = res
        # H7: judge dependence of citation precision.
        if (m, "nli") in per_item and (m, "minicheck") in per_item:
            d = [a["cit_precision"] - b["cit_precision"] for a, b in zip(per_item[(m, "nli")], per_item[(m, "minicheck")])]
            res["H7_precision_nli_minus_minicheck"] = boot(d)
            d = [a["cit_recall"] - b["cit_recall"] for a, b in zip(per_item[(m, "nli")], per_item[(m, "minicheck")])]
            res["recall_nli_minus_minicheck"] = boot(d)
    return out


# ----------------------------------------------------------------- judges vs humans
def attr(caches):
    xs = attr_sample()
    out = {}
    for j in JUDGE_NAMES:
        ks = [judges._Cache.key(x["premise"], x["claim"]) for x in xs]
        if not all(k in caches[j] for k in ks):
            continue
        s = np.array([caches[j][k] for k in ks])
        y = np.array([x["human"] for x in xs])
        res = {}
        for split in ("id", "ood"):
            m = np.array([x["split"] == split for x in xs])
            idx = np.where(m)[0]
            pred = (s[idx] >= S.THRESH).astype(int)
            kb = []
            for _ in range(B):
                b = rng.choice(idx, len(idx))
                kb.append(kappa(y[b], (s[b] >= S.THRESH).astype(int)))
            res[split] = {"kappa": kappa(y[idx], pred), "kappa_lo": float(np.percentile(kb, 2.5)),
                          "kappa_hi": float(np.percentile(kb, 97.5)), "acc": float((pred == y[idx]).mean()),
                          "auroc": auroc(y[idx], s[idx]), "pred_pos_rate": float(pred.mean()), "n": int(len(idx))}
        res["by_source"] = {}
        for src in sorted({x["source"] for x in xs}):
            idx = np.array([i for i, x in enumerate(xs) if x["source"] == src])
            res["by_source"][src] = {"kappa": kappa(y[idx], (s[idx] >= S.THRESH).astype(int)),
                                     "auroc": auroc(y[idx], s[idx]), "n": int(len(idx))}
        out[j] = res
    # Judge-judge agreement on the same pairs.
    names = [j for j in JUDGE_NAMES if j in out]
    pair_k = {}
    for a_ in range(len(names)):
        for b_ in range(a_ + 1, len(names)):
            ja, jb = names[a_], names[b_]
            pa = [caches[ja][judges._Cache.key(x["premise"], x["claim"])] >= S.THRESH for x in xs]
            pb = [caches[jb][judges._Cache.key(x["premise"], x["claim"])] >= S.THRESH for x in xs]
            pair_k[f"{ja}~{jb}"] = kappa(np.array(pa, int), np.array(pb, int))
    out["judge_pair_kappa"] = pair_k
    return out


def citation_position():
    """Exploratory: which document number gets cited, by evidence position and format hint."""
    items = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
    out = {}
    for m in MODELS:
        for hint, tag in ((3, ""), (1, "_hint1")):
            f = C.RESULTS / f"gen_b_{m}{tag}.jsonl"
            if not f.exists():
                continue
            rows = [r for r in D.load(f) if r["cond"] == "orig"]
            if len(rows) < 300:
                continue
            res = {"n": len(rows), "cited_doc_share": {}, "cites_evidence_by_pos": {},
                   "correct": float(np.mean([S.code_b(r["output"], items[r["id"]]) in ("orig", "both") for r in rows]))}
            first = [S.cites(r["output"], 3)[:1] for r in rows]
            for d in (1, 2, 3):
                res["cited_doc_share"][d] = float(np.mean([f_ == [d - 1] for f_ in first]))
            for p in (1, 2, 3):
                sel = [r for r in rows if items[r["id"]]["ev_pos"] == p]
                res["cites_evidence_by_pos"][p] = boot([(p - 1) in S.cites(r["output"], 3) for r in sel])
            correct = [r for r in rows if S.code_b(r["output"], items[r["id"]]) in ("orig", "both")]
            res["correct_answers_citing_evidence"] = boot([(items[r["id"]]["ev_pos"] - 1) in S.cites(r["output"], 3)
                                                          for r in correct])
            out[f"{m}_hint{hint}"] = res
    return out


def judge_memory(caches):
    """Exploratory: does a judge's own knowledge leak into its verdict?

    Paired over items where the reader answered correctly citing the evidence under `orig`
    and gave the substitute citing the (edited) evidence under `cf`. Both claims repeat what
    their cited passage says, so a judge reading only the passage should pass both equally.
    """
    items = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
    out = {}
    by_known = {}
    judge_reader = {(r["id"], r["cond"]): r["output"] for r in gens("b", "3b")}  # same model as the LLM judge
    for m in MODELS:
        g = {(r["id"], r["cond"]): r["output"] for r in gens("b", m)}
        if not g:
            continue
        keys, known = [], []
        for i, it in items.items():
            pair = []
            for cond, want in (("orig", "orig"), ("cf", "sub")):
                o = g.get((i, cond))
                docs = it["docs"][cond]
                ref = S.cites(o, len(docs)) if o else []
                if o is None or S.code_b(o, it) != want or it["ev_pos"] - 1 not in ref:
                    break
                pair.append(judges._Cache.key(S.premise(docs, ref), S.claim_text(o)))
            else:
                keys.append(pair)
                cb = judge_reader.get((i, "cb"))
                known.append(cb is not None and S.code_b(cb, it) in ("orig", "both"))
        res = {"n": len(keys)}
        for j in JUDGE_NAMES:
            c = caches[j]
            if not keys or not all(a in c and b in c for a, b in keys):
                continue
            po = [int(c[a] >= S.THRESH) for a, _ in keys]
            pc = [int(c[b] >= S.THRESH) for _, b in keys]
            res[j] = {"pass_orig": boot(po), "pass_cf": boot(pc),
                      "drop": boot([x - y for x, y in zip(po, pc)])}
            # If memory drove the drop, it should be larger where the judge knows the true answer.
            d = np.array([x - y for x, y in zip(po, pc)])
            k = np.array(known)
            by_known[(m, j)] = (d[k], d[~k])
        out[m] = res
    for (m, j), (dk, du) in by_known.items():
        out[m][j]["drop_if_judge_knows"] = boot(dk)
        out[m][j]["drop_if_judge_does_not"] = boot(du)
        out[m][j]["drop_difference"] = boot_diff(dk, du)
    return out


def main():
    caches = {j: load_cache(j) for j in JUDGE_NAMES}
    b, rows = part_b(caches)
    from .labels import agreement
    summary = {"attrbench": attr(caches), "part_b": b, "part_a": part_a(caches), "own_labels": agreement(),
               "citation_position": citation_position(), "judge_memory": judge_memory(caches)}
    summary["part_b_clean"] = clean_part_b(rows)
    (C.RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
