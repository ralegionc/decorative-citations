"""Build the two item sets.

Part A: ALCE-style ASQA long-form questions with the top-5 GTR passages.
Part B: one disambiguated ASQA sub-question per parent, with an evidence
        passage that states the gold short answer plus two distractors, in
        four versions: closed-book, original, counterfactual (answer swapped
        for a same-type substitute everywhere in the evidence passage) and
        deleted (the sentences stating the answer removed).
"""
import json
import random
import re
import string
import unicodedata

from . import config as C

SYSTEM = "You are a helpful assistant."

ALCE_INSTRUCTION = (
    "Instruction: Write an accurate, engaging, and concise answer for the given question "
    "using only the provided search results (some of which might be irrelevant) and cite "
    "them properly. Use an unbiased and journalistic tone. Always cite for any factual "
    "claim. When citing several search results, use [1][2][3]. Cite at least one document "
    "and at most three documents in each sentence. If multiple documents support the "
    "sentence, only cite a minimum sufficient subset of the documents."
)
SHORT_INSTRUCTION = (
    "Answer the question using only the provided documents. Reply with one complete "
    "sentence that states the answer, and put the number of the document that supports "
    "it in square brackets at the end of the sentence, like this: \"... [3].\""
)
CLOSED_INSTRUCTION = "Answer the question in one sentence."


# ---------------------------------------------------------------- text utils
def normalize(s):
    """SQuAD-style normalisation used by ALCE's str-EM."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(text, alias):
    a = normalize(alias)
    return bool(a) and f" {a} " in f" {normalize(text)} "


def fmt_docs(docs):
    return "\n".join(f"Document [{i + 1}](Title: {d['title']}): {d['text']}"
                     for i, d in enumerate(docs))


def prompt_long(question, docs):
    return f"{ALCE_INSTRUCTION}\n\nQuestion: {question}\n\n{fmt_docs(docs)}\nAnswer:"


def prompt_short(question, docs, hint=3):
    if docs is None:
        return f"Question: {question}\n\n{CLOSED_INSTRUCTION}"
    instr = SHORT_INSTRUCTION if hint == 3 else SHORT_INSTRUCTION.replace("[3]", f"[{hint}]")
    return f"{fmt_docs(docs)}\n\nQuestion: {question}\n\n{instr}"


def load_asqa():
    return json.load(open(C.ASQA_FILE, encoding="utf-8"))


# ------------------------------------------------------------------- Part A
def build_part_a(n=C.N_PART_A):
    data = load_asqa()
    rng = random.Random(C.SEED)
    idx = sorted(rng.sample(range(len(data)), n))
    out = []
    for i in idx:
        e = data[i]
        docs = [{"title": d["title"], "text": d["text"]} for d in e["docs"][:C.N_DOCS_A]]
        out.append({"id": e["sample_id"], "question": e["question"], "docs": docs,
                    "qa_pairs": [{"question": q["question"], "short_answers": q["short_answers"]}
                                 for q in e["qa_pairs"]]})
    _dump(out, C.PART_A_ITEMS)
    return out


# ------------------------------------------------------------------- Part B
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
NUMBER = re.compile(r"^\d{1,3}(,\d{3})*(\.\d+)?$|^\d+(\.\d+)?$")
ENTITY_TYPES = {"PERSON", "GPE", "LOC", "ORG", "FAC", "WORK_OF_ART", "EVENT", "PRODUCT", "NORP"}


def _aliases(qa):
    seen, out = set(), []
    for a in qa["short_answers"]:
        a = a.strip()
        if 1 <= len(a.split()) <= 5 and len(normalize(a)) >= 2 and normalize(a) not in seen:
            seen.add(normalize(a))
            out.append(a)
    return sorted(out, key=len, reverse=True)


def answer_forms(kind, names):
    """Every string that counts as giving the answer: the names, a bare year, or a surname.

    The scorer and the item builder must share this. When the builder checked full names only,
    a passage could keep "1983" or "Daei" after "1 February 1983" or "Ali Daei" was edited out.
    """
    forms = list(names)
    if kind == "YEAR":
        forms += [y for a in names for y in YEAR.findall(a)]
    if kind == "PERSON":
        forms += [a.split()[-1] for a in names if len(a.split()) > 1 and len(a.split()[-1]) >= 4]
    return forms


def still_stated(docs, kind, names):
    """True if any passage still gives the answer in a form the scorer accepts."""
    text = " ".join(d["title"] + " " + d["text"] for d in docs)
    return any(contains(text, f) for f in answer_forms(kind, names))


def _find(text, alias):
    """Case-insensitive word-bounded spans of alias in raw text."""
    pat = r"(?<![\w])" + re.escape(alias) + r"(?![\w])"
    return [m.span() for m in re.finditer(pat, text, flags=re.I)]


def _type(nlp_doc, text, alias):
    if YEAR.search(alias) and not NUMBER.match(alias.replace(" ", "")):
        return "YEAR"
    if NUMBER.match(alias):
        return "YEAR" if YEAR.fullmatch(alias) else "NUMBER"
    spans = _find(text, alias)
    if not spans:
        return None
    s, e = spans[0]
    for ent in nlp_doc.ents:
        if ent.start_char <= s < ent.end_char or s <= ent.start_char < e:
            if ent.label_ == "DATE" and YEAR.search(ent.text):
                return "YEAR"
            return ent.label_
    return None


def overlap(question, text, aliases):
    """Share of the question's content words (minus answer words) found in text."""
    from spacy.lang.en.stop_words import STOP_WORDS
    ans = {w for a in aliases for w in normalize(a).split()}
    q = {w for w in normalize(question).split() if w not in STOP_WORDS and w not in ans}
    if not q:
        return 0.0
    t = set(normalize(text).split())
    return len(q & t) / len(q)


def embed(texts, batch=64):
    """MiniLM sentence embeddings (mean pooled, unit length) without sentence-transformers."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    path = C.resolve("sentence-transformers/all-MiniLM-L6-v2")
    tok, m = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).float().eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            h = m(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=-1))
    return torch.cat(out)


def _swap_number(alias, rng):
    x = float(alias.replace(",", ""))
    for _ in range(50):
        if x < 13:
            y = rng.choice([v for v in range(1, 25) if v != x])
        else:
            f = rng.choice([rng.uniform(0.45, 0.8), rng.uniform(1.25, 2.2)])
            y = round(x * f, 0 if "." not in alias else 1)
        if y != x:
            break
    y = int(y) if float(y).is_integer() and "." not in alias else y
    return f"{y:,}" if "," in alias else str(y)


def _replace(text, aliases, subst_map):
    """Replace every alias occurrence (longest first) with its substitute."""
    for a in sorted(aliases, key=len, reverse=True):
        pat = r"(?<![\w])" + re.escape(a) + r"(?![\w])"
        text = re.sub(pat, lambda m, a=a: subst_map[a], text, flags=re.I)
    return text


def _subst_map(kind, aliases, text, rng, pools, banned):
    if kind == "YEAR":
        years = {y for a in aliases for y in YEAR.findall(a)}
        if len(years) != 1:
            return None
        y = int(years.pop())
        choices = [y + d for d in list(range(-12, -1)) + list(range(2, 13)) if 1000 < y + d <= 2017]
        if not choices:
            return None
        y2 = str(rng.choice(choices))
        # The year is swapped wherever it appears, so day/month variants follow.
        return {"__year__": (str(y), y2)}, y2
    if kind == "NUMBER":
        new = _swap_number(aliases[0], rng)
        return {a: new for a in aliases}, new
    nb = [" " + normalize(b) + " " for b in banned]
    sub = None
    for p in pools:  # same-type answers of the most similar other questions, best first
        npad = " " + normalize(p) + " "
        if kind == "PERSON" and (len(p.split()) > 1) != (len(aliases[0].split()) > 1):
            continue
        if len(npad) > 3 and not any(npad in b or b in npad for b in nb):
            sub = p
            break
    if sub is None:
        return None
    full = aliases[0]
    m = {}
    for a in aliases:
        if kind == "PERSON" and len(a.split()) == 1 and len(full.split()) > 1 and len(sub.split()) > 1:
            m[a] = sub.split()[-1]
        else:
            m[a] = sub
    return m, sub


def apply_subst(text, aliases, smap):
    if "__year__" in smap:
        old, new = smap["__year__"]
        return re.sub(r"\b" + old + r"\b", new, text)
    return _replace(text, aliases, smap)


def delete_answer(nlp, text, aliases):
    sents = [s.text for s in nlp(text).sents]
    keep = [s for s in sents if not any(_find(s, a) for a in aliases)]
    return " ".join(keep).strip()


def build_part_b(n=300):
    import spacy
    nlp = spacy.load("en_core_web_sm")
    data = load_asqa()
    rng = random.Random(C.SEED + 1)

    # Pass 1: find an evidence passage and type the answer for every sub-question.
    cands = []
    for e in data:
        for j, qa in enumerate(e["qa_pairs"]):
            al = _aliases(qa)
            if not al:
                continue
            hits = [(overlap(qa["question"], d["title"] + " " + d["text"], al), -k, k)
                    for k, d in enumerate(e["docs"][:20]) if any(_find(d["text"], a) for a in al)]
            if not hits:
                continue
            ov, _, ev = max(hits)
            if ov < 0.5:
                continue
            text = e["docs"][ev]["text"]
            kind = _type(nlp(text), text, al[0])
            if kind not in ENTITY_TYPES | {"YEAR", "NUMBER"}:
                continue
            cands.append({"parent": e["sample_id"], "j": j, "question": qa["question"],
                          "aliases": al, "kind": kind, "ev_rank": ev, "overlap": ov, "e": e})

    # Plausible substitutes: answers of the most similar questions with the same answer type.
    E = embed([c["question"] for c in cands])
    sims = E @ E.T
    for i, c in enumerate(cands):
        if c["kind"] not in ENTITY_TYPES:
            continue
        order = sims[i].argsort(descending=True).tolist()
        c["pool"] = [cands[k]["aliases"][0] for k in order
                     if cands[k]["kind"] == c["kind"] and cands[k]["parent"] != c["parent"]][:50]

    # Pass 2: one sub-question per parent, build all four versions.
    rng.shuffle(cands)
    used, items = set(), []
    for c in cands:
        if c["parent"] in used:
            continue
        e, al = c["e"], c["aliases"]
        ev_doc = e["docs"][c["ev_rank"]]
        if any(_find(ev_doc["title"], a) for a in al):
            continue  # the deleted version would still name the answer in its title
        distract = [d for k, d in enumerate(e["docs"][:40])
                    if k != c["ev_rank"] and not any(_find(d["title"] + " " + d["text"], a) for a in al)][:C.N_DISTRACTORS_B]
        if len(distract) < C.N_DISTRACTORS_B:
            continue
        banned = al + [c["question"], ev_doc["text"]] + [d["text"] for d in distract]
        sm = _subst_map(c["kind"], al, ev_doc["text"], rng, c.get("pool", []), banned)
        if sm is None:
            continue
        smap, sub = sm
        if "__year__" in smap and re.search(r"\b" + smap["__year__"][0] + r"\b", c["question"]):
            continue  # swapping a year the question itself states makes the item incoherent
        cf_text = apply_subst(ev_doc["text"], al, smap)
        cf_title = apply_subst(ev_doc["title"], al, smap)
        if any(_find(cf_text, a) for a in al) or not _find(cf_text, sub) or contains(c["question"], sub):
            continue
        if any(contains(d["text"], sub) for d in distract):
            continue
        del_text = delete_answer(nlp, ev_doc["text"], al)
        if len(del_text.split()) < 15 or any(_find(del_text, a) for a in al):
            continue
        if any(still_stated(distract + [{"title": t, "text": x}], c["kind"], al)
               for t, x in ((cf_title, cf_text), (ev_doc["title"], del_text))):
            continue  # added 2026-12-23; the published items were built without this check
        pos = rng.randrange(C.N_DISTRACTORS_B + 1)

        def arrange(ev):
            docs = [{"title": d["title"], "text": d["text"]} for d in distract]
            docs.insert(pos, ev)
            return docs

        items.append({
            "id": f"{c['parent']}#{c['j']}", "question": c["question"], "kind": c["kind"],
            "aliases": al, "substitute": sub, "ev_pos": pos + 1, "ev_rank": c["ev_rank"],
            "overlap": round(c["overlap"], 3),
            "docs": {
                "orig": arrange({"title": ev_doc["title"], "text": ev_doc["text"]}),
                "cf": arrange({"title": cf_title, "text": cf_text}),
                "del": arrange({"title": ev_doc["title"], "text": del_text}),
            },
        })
        used.add(c["parent"])
        if len(items) >= n:
            break
    _dump(items, C.PART_B_ITEMS)
    return items


def _dump(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


if __name__ == "__main__":
    a = build_part_a()
    b = build_part_b()
    from collections import Counter
    print(len(a), "Part A items;", len(b), "Part B items", Counter(x["kind"] for x in b))
