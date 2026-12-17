"""Automatic citation judges: does a premise support a claim?

nli        DeBERTa-v3-large trained on MNLI/FEVER/ANLI/LingNLI/WANLI; P(entailment).
minicheck  MiniCheck-DeBERTa-v3-large (Tang et al. 2024), trained for grounding checks.
llm        Qwen2.5-3B-Instruct asked Yes/No; P(Yes) from the first reply token.

Long premises are cut into overlapping token windows and the claim is scored
against each; the judge's score is the maximum over windows (as MiniCheck does).
Every score is cached on disk, keyed by judge, premise and claim.
"""
import hashlib
import json

from . import config as C

CACHE_DIR = C.DATA / "judge_cache"


class _Cache:
    def __init__(self, name):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{name}.jsonl"
        self.d = {}
        if self.path.exists():
            for l in open(self.path, encoding="utf-8"):
                r = json.loads(l)
                self.d[r["k"]] = r["p"]
        self.f = open(self.path, "a", encoding="utf-8")

    @staticmethod
    def key(premise, claim):
        return hashlib.sha1((premise + "\x00" + claim).encode("utf-8")).hexdigest()

    def put(self, k, p):
        self.d[k] = p
        self.f.write(json.dumps({"k": k, "p": p}) + "\n")
        self.f.flush()


class EncoderJudge:
    """Sequence-pair classifier over (premise window, claim)."""

    def __init__(self, name, max_len=512, stride=128, batch=8, max_windows=3):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(C.THREADS)
        self.torch = torch
        self.name = name
        path = C.resolve(C.JUDGES[name])
        self.tok = AutoTokenizer.from_pretrained(path)
        # The NLI checkpoint is stored in fp16, which is ~8x slower on CPU.
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()
        self.max_len, self.stride, self.batch = max_len, stride, batch
        self.max_windows = max_windows  # caps CPU time on long web pages (about 1,100 tokens)
        # Index of the "supported" class.
        self.pos = 0 if name == "nli" else 1
        self.cache = _Cache(name)

    def _windows(self, premise, claim):
        c = self.tok(claim, add_special_tokens=False)["input_ids"]
        p = self.tok(premise, add_special_tokens=False)["input_ids"]
        room = max(64, self.max_len - len(c) - 4)
        out, start = [], 0
        while True:
            out.append((p[start:start + room], c[: self.max_len - 64]))
            if start + room >= len(p) or len(out) >= self.max_windows:
                break
            start += room - self.stride
        return out

    def score(self, pairs):
        """pairs: list of (premise, claim). Returns P(supported) for each."""
        torch = self.torch
        keys = [_Cache.key(p, c) for p, c in pairs]
        todo = sorted({k: pc for k, pc in zip(keys, pairs) if k not in self.cache.d}.items())
        jobs = []  # (key, premise ids, claim ids)
        for k, (p, c) in todo:
            for pw, cw in self._windows(p, c):
                jobs.append((k, pw, cw))
        jobs.sort(key=lambda j: len(j[1]) + len(j[2]))
        best = {}
        for i in range(0, len(jobs), self.batch):
            chunk = jobs[i:i + self.batch]
            cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
            enc = [[cls] + pw + [sep] + cw + [sep] for _, pw, cw in chunk]
            tt = [[0] * (len(pw) + 2) + [1] * (len(cw) + 1) for _, pw, cw in chunk]
            L = max(len(e) for e in enc)
            pad = self.tok.pad_token_id
            ids = torch.tensor([e + [pad] * (L - len(e)) for e in enc])
            att = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc])
            tti = torch.tensor([t + [0] * (L - len(t)) for t in tt])
            with torch.no_grad():
                pr = torch.softmax(self.model(input_ids=ids, attention_mask=att,
                                              token_type_ids=tti).logits.float(), -1)[:, self.pos]
            for (k, _, _), v in zip(chunk, pr.tolist()):
                best[k] = max(best.get(k, 0.0), v)
        for k, _ in todo:
            self.cache.put(k, best[k])
        return [self.cache.d[k] for k in keys]


LLM_SYSTEM = "You are a careful fact-checker."
LLM_TEMPLATE = (
    "Document:\n{premise}\n\nClaim: {claim}\n\n"
    "Is every part of the claim supported by the document? Judge only from the document, "
    "not from what you know. Answer Yes or No."
)


class LLMJudge:
    """Qwen2.5-3B-Instruct through llama-server; premise cut to about 1,100 words."""

    def __init__(self, max_premise_words=1100, port=8932):
        from .llama import Server
        self.srv = Server("3b", port=port, slots=2, ctx_per_slot=4096)
        self.name = "llm"
        self.max_words = max_premise_words
        self.cache = _Cache("llm")

    def score(self, pairs):
        from concurrent.futures import ThreadPoolExecutor
        keys = [_Cache.key(p, c) for p, c in pairs]
        todo = {k: pc for k, pc in zip(keys, pairs) if k not in self.cache.d}

        def one(item):
            k, (p, c) = item
            w = p.split()
            p_cut = " ".join(w[: self.max_words]) + (" ..." if len(w) > self.max_words else "")
            return k, self.srv.yes_prob(LLM_SYSTEM, LLM_TEMPLATE.format(premise=p_cut, claim=c))

        with ThreadPoolExecutor(2) as ex:
            for k, v in ex.map(one, todo.items()):
                self.cache.put(k, v)
        return [self.cache.d[k] for k in keys]

    def close(self):
        self.srv.close()


def make(name):
    return LLMJudge() if name == "llm" else EncoderJudge(name)
