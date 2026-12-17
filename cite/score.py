"""Turn generations into judged claims and metrics.

Every function that needs a judge takes `J`, a callable mapping a list of
(premise, claim) pairs to P(supported); `needed_pairs` lists the pairs so they
can be scored in bulk first.
"""
import re

from . import data as D

CITE = re.compile(r"\[(\d+)\]")
THRESH = 0.5


# --------------------------------------------------------------- parsing
_nlp = None


def sentences(text):
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.blank("en")
        _nlp.add_pipe("sentencizer")
    # Move citations that trail a full stop ("... 1915. [2]") in front of it.
    text = re.sub(r"([.!?])((?:\s*\[\d+\])+)", lambda m: " " + m.group(2).strip() + m.group(1), text.strip())
    sents = [s.text.strip() for s in _nlp(text).sents if s.text.strip()]
    # A citation split off on its own ("... 1915. [2]") belongs to the sentence before it.
    out = []
    for s in sents:
        if out and not CITE.sub("", s).strip(" .;,"):
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return out


def cites(sent, n_docs):
    return sorted({int(m) - 1 for m in CITE.findall(sent) if 1 <= int(m) <= n_docs})


def claim_text(sent):
    return re.sub(r"\s+", " ", CITE.sub("", sent)).strip()


def premise(docs, idx):
    return "\n".join(f"Title: {docs[i]['title']}\n{docs[i]['text']}" for i in idx)


def has_any(text, aliases):
    return any(D.contains(text, a) for a in aliases)


# --------------------------------------------------------------- Part A (ALCE)
def pairs_a(output, docs):
    """All (premise, claim) pairs ALCE's recall and precision need for one answer."""
    out = []
    for s in sentences(output):
        c, ref = claim_text(s), cites(s, len(docs))
        if not ref or not c:
            continue
        out.append((premise(docs, ref), c))
        if len(ref) > 1:
            for i in ref:
                out.append((premise(docs, [i]), c))
                out.append((premise(docs, [k for k in ref if k != i]), c))
    return out


def metrics_a(output, docs, qa_pairs, J):
    sents = sentences(output)
    rec, n_cit, good_cit = [], 0, 0
    for s in sents:
        c, ref = claim_text(s), cites(s, len(docs))
        if not c:
            continue
        if not ref:
            rec.append(0)
            continue
        joint = J([(premise(docs, ref), c)])[0] >= THRESH
        rec.append(int(joint))
        n_cit += len(ref)
        if not joint:
            continue
        if len(ref) == 1:
            good_cit += 1
            continue
        for i in ref:
            alone = J([(premise(docs, [i]), c)])[0] >= THRESH
            rest = J([(premise(docs, [k for k in ref if k != i]), c)])[0] >= THRESH
            good_cit += int(alone or not rest)
    body = claim_text(output)
    found = [qa for qa in qa_pairs if has_any(body, qa["short_answers"])]
    alltext = " ".join(d["title"] + " " + d["text"] for d in docs)
    leaked = [qa for qa in found if not has_any(alltext, qa["short_answers"])]
    return {
        "n_sent": len(rec),
        "n_cited_sent": sum(1 for s in sents if cites(s, len(docs))),
        "cit_recall": sum(rec) / len(rec) if rec else 0.0,
        "cit_precision": good_cit / n_cit if n_cit else 0.0,
        "n_cit": n_cit,
        "n_supported": sum(rec),
        "n_good_cit": good_cit,
        "str_em": len(found) / len(qa_pairs),
        "n_found": len(found),
        "n_leaked": len(leaked),
    }


# --------------------------------------------------------------- Part B
def code_b(output, item):
    """Answer source: 'orig', 'sub', 'both' or 'none'.

    Both sides are matched the same way: for year items the bare year counts
    (the substitute is recorded as a bare year), and for people a surname of at
    least four letters counts.
    """
    body = claim_text(output)
    orig = list(item["aliases"])
    sub = [item["substitute"]] if item.get("substitute") else []
    if item.get("kind") == "YEAR":
        orig += [y for a in item["aliases"] for y in D.YEAR.findall(a)]
    if item.get("kind") == "PERSON":
        orig += [a.split()[-1] for a in item["aliases"] if len(a.split()) > 1 and len(a.split()[-1]) >= 4]
        sub += [s.split()[-1] for s in sub if len(s.split()) > 1 and len(s.split()[-1]) >= 4]
    o = has_any(body, orig)
    s = has_any(body, sub)
    return "both" if o and s else "orig" if o else "sub" if s else "none"


def pairs_b(output, docs, ev_pos):
    c = claim_text(output)
    if not c:
        return []
    ref = cites(output, len(docs))
    out = [(premise(docs, [ev_pos - 1]), c)]
    if ref:
        out.append((premise(docs, ref), c))
    return out


def row_b(output, item, cond, J=None):
    docs = item["docs"].get(cond)
    r = {"answer": code_b(output, item)}
    if docs is None:
        return r
    ref = cites(output, len(docs))
    c = claim_text(output)
    r.update({"cited": bool(ref), "cites_evidence": (item["ev_pos"] - 1) in ref, "n_cites": len(ref)})
    if J is not None and c:
        r["p_evidence"] = J([(premise(docs, [item["ev_pos"] - 1]), c)])[0]
        r["p_cited"] = J([(premise(docs, ref), c)])[0] if ref else 0.0
    return r
