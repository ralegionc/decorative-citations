"""Readers served by llama.cpp (Vulkan build on the integrated GPU).

Qwen2.5 Instruct Q8_0 GGUFs. One llama-server per model with a few parallel
slots, greedy decoding through the OpenAI-style chat endpoint, which applies
the model's own chat template.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from . import config as C

# Defaults are this project's machine; set LLAMA_DIR and GGUF_DIR to run elsewhere.
LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "D:/Useful/tools/llama.cpp/vulkan"))
GGUF_DIR = Path(os.environ.get("GGUF_DIR", "D:/hf-cache/gguf"))
GGUF = {k: GGUF_DIR / f"qwen2.5-{k}-instruct-q8_0.gguf" for k in ("0.5b", "1.5b", "3b")}


class Server:
    def __init__(self, key, port=8931, slots=4, ctx_per_slot=2560, threads=6):
        self.key, self.port, self.slots = key, port, slots
        self.url = f"http://127.0.0.1:{port}"
        (C.ROOT / "logs").mkdir(exist_ok=True)
        log = open(C.ROOT / "logs" / f"llama_server_{key}.log", "w")
        self.proc = subprocess.Popen(
            [str(LLAMA_DIR / "llama-server.exe"), "-m", str(GGUF[key]), "--port", str(port),
             "-np", str(slots), "-c", str(slots * ctx_per_slot), "-t", str(threads),
             "-ngl", "99", "--seed", str(C.SEED), "--no-webui"],
            stdout=log, stderr=subprocess.STDOUT)
        for _ in range(300):
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=2)).get("status") == "ok":
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see logs/llama_server_{key}.log")
            time.sleep(1)
        raise TimeoutError("llama-server did not become ready")

    def close(self):
        self.proc.terminate()
        self.proc.wait(30)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _post(self, body):
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=1800))

    def generate(self, system, user, max_new_tokens=200):
        r = self._post({"messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": user}],
                        "max_tokens": max_new_tokens, "temperature": 0, "top_k": 1,
                        "seed": C.SEED, "cache_prompt": True})
        return r["choices"][0]["message"]["content"].strip(), r["usage"]["prompt_tokens"]

    def yes_prob(self, system, user):
        """P(Yes) / (P(Yes) + P(No)) over the first reply token's top-20 alternatives."""
        import math
        r = self._post({"messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": user}],
                        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20})
        top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        lp = {}
        for t in top:
            w = t["token"].strip().lower()
            if w in ("yes", "no"):
                lp[w] = max(lp.get(w, -1e9), t["logprob"])
        y, n = lp.get("yes", -30.0), lp.get("no", -30.0)
        return 1 / (1 + math.exp(n - y))
