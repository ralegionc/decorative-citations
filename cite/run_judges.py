"""Score every (premise, claim) pair a judge will be asked about, into its disk cache.

python -m cite.run_judges --judge nli --what attr b a
"""
import argparse
import json
import random
import time
from collections import defaultdict

from . import config as C
from . import data as D
from . import judges
from . import score as S

ATTR_SAMPLE = C.DATA / "attrbench_sample.jsonl"
PER_SOURCE = {"AttributedQA": 100, "LFQA": 100, "ExpertQA": 100, "Stanford-GenSearch": 100,
              "AttrScore-GenSearch": 100, "HAGRID": 150, "BEGIN": 150}


def attr_sample():
    """Balanced, seeded sample of human-labelled AttributionBench pairs (400 ID, 400 OOD)."""
    if ATTR_SAMPLE.exists():
        return D.load(ATTR_SAMPLE)
    rng = random.Random(C.SEED)
    out = []
    for split, path in C.ATTRBENCH.items():
        groups = defaultdict(list)
        for l in open(path, encoding="utf-8"):
            x = json.loads(l)
            groups[(x["src_dataset"], x["attribution_label"])].append(x)
        for (src, lab), rows in sorted(groups.items()):
            for x in rng.sample(rows, PER_SOURCE[src] // 2):
                out.append({"id": x["id"], "split": split, "source": src,
                            "human": int(x["attribution_label"] == "attributable"),
                            "claim": x["claim"], "premise": "\n".join(x["references"]),
                            "question": x["question"]})
    D._dump(out, ATTR_SAMPLE)
    return out


def gen_rows(part):
    for m in ("1.5b", "3b"):
        f = C.RESULTS / f"gen_{part}_{m}.jsonl"
        if f.exists():
            yield from D.load(f)


def pairs(what):
    out = []
    if "attr" in what:
        out += [(x["premise"], x["claim"]) for x in attr_sample()]
    if "b" in what:
        items = {it["id"]: it for it in D.load(C.PART_B_ITEMS)}
        for r in gen_rows("b"):
            if r["cond"] != "cb":
                it = items[r["id"]]
                out += S.pairs_b(r["output"], it["docs"][r["cond"]], it["ev_pos"])
    if "a" in what:
        items = {it["id"]: it for it in D.load(C.PART_A_ITEMS)}
        for r in gen_rows("a"):
            out += S.pairs_a(r["output"], items[r["id"]]["docs"])
    return list(dict.fromkeys(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=list(C.JUDGES), required=True)
    ap.add_argument("--what", nargs="+", default=["attr", "b", "a"])
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()
    J = judges.make(a.judge)
    todo = [p for p in pairs(a.what) if judges._Cache.key(*p) not in J.cache.d]
    print(f"{a.judge}: {len(todo)} pairs to score", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), a.chunk):
        J.score(todo[i:i + a.chunk])
        n = min(i + a.chunk, len(todo))
        el = time.time() - t0
        print(f"  {n}/{len(todo)}  {el / n:.2f} s/pair  eta {el / n * (len(todo) - n) / 60:.0f} min", flush=True)
    if hasattr(J, "close"):
        J.close()


if __name__ == "__main__":
    main()
