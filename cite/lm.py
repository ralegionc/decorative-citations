"""Local instruct models: greedy generation and yes/no scoring."""
import math

from . import config as C


class Reader:
    def __init__(self, key, threads=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads or C.THREADS)
        self.torch = torch
        self.key = key
        path = C.resolve(C.READERS.get(key, key))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        self.model.eval()

    def _ids(self, system, user):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False, return_tensors="pt")

    def generate(self, system, user, max_new_tokens=200):
        enc = self._ids(system, user)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), int(enc["input_ids"].shape[1])

    def yes_prob(self, system, user):
        """P(Yes) / (P(Yes) + P(No)) for the first reply token."""
        enc = self._ids(system, user)
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        lp = self.torch.log_softmax(logits, -1)
        y = max(float(lp[i]) for i in self._first_ids(["Yes", "yes"]))
        n = max(float(lp[i]) for i in self._first_ids(["No", "no"]))
        return 1 / (1 + math.exp(n - y))

    def _first_ids(self, words):
        return {self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words}
