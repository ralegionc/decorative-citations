"""Paths, models and shared settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

ASQA_FILE = RAW / "alce" / "ALCE-data" / "asqa_eval_gtr_top100.json"
ATTRBENCH = {
    "id": RAW / "attrbench" / "test_all_subset_balanced.jsonl",
    "ood": RAW / "attrbench" / "test_ood_all_subset_balanced.jsonl",
}

PART_A_ITEMS = DATA / "part_a_items.jsonl"   # ASQA long-form prompts
PART_B_ITEMS = DATA / "part_b_items.jsonl"   # counterfactual short-answer items

# Hugging Face caches: new downloads go to D:, older models live in the
# default user cache. Both are searched, D: first.
HF_CACHES = [Path(os.environ.get("HF_CACHE_DIR", "D:/hf-cache")), Path.home() / ".cache" / "huggingface" / "hub"]

READERS = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
}
JUDGES = {
    "nli": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "minicheck": "lytang/MiniCheck-DeBERTa-v3-Large",
    "llm": "Qwen/Qwen2.5-3B-Instruct",
}

# The user's PC slows under load: keep torch to a modest share of 16 threads.
THREADS = int(os.environ.get("CITE_THREADS", "6"))
SEED = 20261110

N_PART_A = 300      # ASQA questions per reader
N_DOCS_A = 5        # ALCE default: top-5 GTR passages
N_DISTRACTORS_B = 2  # Part B: evidence passage + 2 distractors


def resolve(repo):
    """Local snapshot folder for a repo id, searching every cache."""
    folder = "models--" + repo.replace("/", "--")
    for c in HF_CACHES:
        snaps = c / folder / "snapshots"
        if snaps.exists():
            for s in sorted(snaps.iterdir()):
                if any(s.glob("*.json")):
                    return str(s)
    raise FileNotFoundError(f"{repo} not in {HF_CACHES}")
