"""Generate reader answers, resumably.

python -m cite.run_gen --part b --model 3b [--limit N]
Writes results/gen_<part>_<model>.jsonl, one row per (item, condition).
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from . import config as C
from . import data as D
from .llama import Server

MAX_TOKENS = {"a": 300, "b": 60}


def jobs(part, limit=None, hint=3, conds=("cb", "orig", "cf", "del")):
    if part == "a":
        items = D.load(C.PART_A_ITEMS)[:limit]
        for it in items:
            yield it["id"], "long", D.prompt_long(it["question"], it["docs"])
    else:
        items = D.load(C.PART_B_ITEMS)[:limit]
        for it in items:
            if "cb" in conds:
                yield it["id"], "cb", D.prompt_short(it["question"], None)
            for cond in ("orig", "cf", "del"):
                if cond in conds:
                    yield it["id"], cond, D.prompt_short(it["question"], it["docs"][cond], hint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b"], required=True)
    ap.add_argument("--model", choices=list(C.READERS), required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--hint", type=int, default=3, help="document number in the format example (Part B)")
    ap.add_argument("--conds", nargs="+", default=["cb", "orig", "cf", "del"])
    ap.add_argument("--port", type=int, default=8931)
    a = ap.parse_args()

    tag = f"_hint{a.hint}" if a.hint != 3 else ""
    out = C.RESULTS / f"gen_{a.part}_{a.model}{tag}.jsonl"
    C.RESULTS.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["cond"]) for r in map(json.loads, open(out, encoding="utf-8"))}
    todo = [j for j in jobs(a.part, a.limit, a.hint, a.conds) if (j[0], j[1]) not in done]
    print(f"{a.part}/{a.model}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    f = open(out, "a", encoding="utf-8")
    t0 = time.time()
    with Server(a.model, port=a.port, slots=a.slots) as srv:
        def run(j):
            text, ntok = srv.generate(D.SYSTEM, j[2], MAX_TOKENS[a.part])
            return {"id": j[0], "cond": j[1], "model": a.model, "output": text, "prompt_tokens": ntok}

        with ThreadPoolExecutor(a.slots) as ex:
            for i, r in enumerate(ex.map(run, todo), 1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)}  {el / i:.1f} s/job  eta {el / i * (len(todo) - i) / 60:.0f} min",
                          flush=True)


if __name__ == "__main__":
    main()
