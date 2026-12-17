# Decorative citations

When a retrieval-augmented model writes "... [2]", does passage 2 actually say that, and did the
answer come from passage 2 or from what the model already knew? This project measures both,
on small open models (Qwen2.5-1.5B and 3B Instruct) answering ASQA questions, with three automatic
citation judges checked against human labels.

Everything was pre-registered before the full runs ([PREREGISTRATION.md](PREREGISTRATION.md)).
Most of the hypotheses failed, and the failures are reported as they came out.

## Headline findings

1. **The small model's citation numbers come from the prompt, not the documents.** The 1.5B reader
   cites `[3]` in 70% of answers when the format example in the prompt ends with `[3]`, and `[1]` in
   87% when the example is changed to `[1]`. Its accuracy does not move (63% vs 64%). When the evidence
   sits in position 2, it cites the right passage 12% of the time. The 3B reader is unaffected by the
   example and cites the evidence passage in 70 to 73% of its correct answers.
2. **Memory rarely overrides a document, but when it does, the answer is always cited.** When the
   evidence passage is edited to state a different answer, the readers give their memorised answer
   only 6 to 8% of the time and the document's answer about half the time. Every one of those memory
   answers carries a citation, but only 17 to 33% of them cite the edited passage, against a
   pre-registered prediction of at least half.
3. **When the answer is deleted from the passage, memory fills the gap with a citation attached.**
   15 to 17% of answers give the original answer even though no passage states it any more, and 98 to
   100% of those cite a passage.
4. **Automatic judges agree only moderately with people.** DeBERTa NLI, MiniCheck and a Qwen2.5-3B
   judge reach Cohen's kappa 0.40 to 0.52 against AttributionBench labels, below the pre-registered
   0.5 in domain, and 0.04 to 0.26 on ExpertQA.
5. **The LLM judge's own memory leaks into its verdicts.** On the same items, a claim that faithfully
   repeats its cited passage is passed 20 to 27 points less often by the Qwen-3B judge when the
   passage has been edited to say something false. The NLI judge barely moves (2 to 5 points, not
   significant). The leak this project looks for in readers shows up in the judge as well.
6. **On free-form ASQA answers, a cited sentence is supported by its passage only about half the time.**
   For the 3B reader, 55% [50, 60] of cited sentences are entailed by the cited passages under the NLI
   judge and 41% [35, 46] under MiniCheck. Which judge you use moves ALCE citation precision by 12 points.
   The 1.5B reader mostly ignores the instruction to cite (97% of its sentences carry no citation).

## Setup

| | |
|---|---|
| Readers | Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct, Q8_0 GGUF, llama.cpp (Vulkan), greedy decoding |
| Part A | 300 ASQA questions, top-5 GTR passages, the ALCE instruction, up to 300 tokens; ALCE citation recall and precision |
| Part B | 300 ASQA sub-questions, one evidence passage that states the answer plus two distractors, evidence at a random position 1 to 3 |
| Part B conditions | `cb` closed book; `orig` original passages; `cf` the answer swapped everywhere in the evidence passage for a same-type substitute; `del` the sentences stating the answer removed |
| Judges | DeBERTa-v3-large NLI (MoritzLaurer, MNLI/FEVER/ANLI/LingNLI/WANLI), MiniCheck-DeBERTa-v3-large, Qwen2.5-3B asked Yes/No; threshold 0.5 |
| Human labels | 800 AttributionBench pairs (400 in-domain, 400 out-of-domain, balanced and seeded) |
| Statistics | 95% bootstrap intervals over items, 2,000 resamples |

A model *knows* an item if its closed-book answer contains the gold answer. An answer *follows the
document* under `cf` if it contains the substitute, and *follows memory* if it contains the original.

## Results against the pre-registration

| | Prediction | 1.5B | 3B | Verdict |
|---|---|---|---|---|
| H1 Laundering | memory answers under `cf` cite the edited passage at least half the time | 33% [11, 56], n=18 | 17% [4, 35], n=23 | **Failed** |
| H2 Knowledge resists | follow-the-document rate at least 10 points lower on known items | known items follow *more*: diff (unknown minus known) -10.5 [-24, 3] | -0.2 [-13, 12] | **Failed** |
| H3 Scale | 3B follows memory more than 1.5B | | +1.7 points [-1.3, 5.0] | **Failed** (not significant) |
| H4 Decorative | at least 10% of correct, NLI-supported `orig` answers keep the memorised answer under `cf` (3B) | 4.3% [1.1, 8.6], n=93 | 6.3% [2.3, 10.9], n=128 (MiniCheck 3.3%, LLM 4.8%) | **Failed** |
| H5 Judges vs humans | kappa at least 0.5 in domain, lower out of domain | NLI 0.45 [0.36, 0.54] in, 0.52 out; MiniCheck 0.42 [0.33, 0.50] in, 0.51 out | | **Failed** both parts |
| H6 Judges catch laundering | NLI flags at least 80% of laundered sentences and passes at least 80% of doc-following ones | flags 50% (n=6), passes 80% [72, 88] | flags 100% (n=4), passes 86% [80, 92] | **Not supported**: fails for 1.5B, passes for 3B on 4 cases |
| H7 Judge dependence | Part A citation precision differs by at least 5 points between NLI and MiniCheck | +1.1 points [0.1, 2.4] (almost nothing is cited) | +12.3 points [7.9, 16.8] | **Supported** (3B) |

### What the failures say

**H1 and H2.** Memory loses most conflicts. Known items are not *less* likely to follow the edited
document; what changes is the minority that falls back on memory: 15% of known items vs 4% of
unknown ones for the 1.5B reader, 12.5% vs 5.7% for the 3B. When memory wins, the citation is always
there but usually points at a distractor, not the edited passage. So the typical bad case is not a
model citing a passage that says X while writing Y; it is a model writing Y and attaching some other
passage's number.

**H4.** Correct, well-supported citations are rarely decorative in the sense tested here: once a
passage that supports the answer is cited, editing it changes the answer in all but 4 to 6% of cases.

**H5.** Kappa sits near 0.5 in both test splits, with a large spread across sources (0.64 on
AttributedQA, 0.04 to 0.18 on ExpertQA). The two judges agree with each other (kappa 0.60) better
than either agrees with people.

**H6.** The laundering cell is far smaller than planned (4 to 6 cases), because H1 failed. On the
larger, "should pass" side, MiniCheck passes only 51 to 61% of answers that repeat the edited passage.
Reading them, some really are unsupported (run-on sentences, the right passage but a different song),
and some substitutes are implausible (an entity typed as a facility put in a "father of Chicago blues"
slot), which a fact-checking model seems to penalise. "Supported by construction" was too strong a
description of that cell.

![Where the answer comes from](figures/answer_sources.png)

![Memory answers and their citations](figures/laundering.png)

### Exploratory: the citation-anchoring control

Not pre-registered. After seeing that the 1.5B reader cited `[3]` in 607 of 900 document-condition
answers, the `orig` condition was rerun with the format example changed from `"... [3]."` to
`"... [1]."` (recorded as a deviation before the rerun).

| | example `[3]` | example `[1]` |
|---|---|---|
| 1.5B cites [1] / [2] / [3] | 24% / 6% / 70% | 87% / 3% / 9% |
| 1.5B accuracy | 63% | 64% |
| 1.5B correct answers citing the evidence | 56% [49, 63] | 44% [37, 51] |
| 3B cites [1] / [2] / [3] | 28% / 40% / 30% | 29% / 42% / 27% |
| 3B accuracy | 66% | 66% |
| 3B correct answers citing the evidence | 73% [67, 79] | 70% [64, 77] |

The evidence sits in positions 1, 2, 3 in 38%, 30% and 32% of items. The 1.5B reader's answers do use
the documents (it is right about as often as the 3B), but its citation numbers mostly copy the example.
Any citation metric computed on its outputs measures the prompt template. The 3B reader shows a mild
preference for `[2]` that the example does not change.

![Citation anchoring](figures/citation_anchoring.png)

### Part A: natural citations on ASQA

| | 1.5B | 3B |
|---|---|---|
| Correctness (str-EM) | 36.7% [32.9, 40.6] | 40.4% [36.5, 44.1] |
| Answers with at least one citation | 7% | 91% |
| Sentences with a citation | 2.5% | 36% |
| Cited sentences supported (NLI / MiniCheck / LLM) | 66% / 48% / 55% (n=29) | 55% [50, 60] / 41% [35, 46] / 53% [48, 57] (n=463) |
| Citations that are useful, of all citations (NLI / MiniCheck) | 53% / 37% (n=43) | 48% [43, 52] / 34% [30, 39] (n=583) |
| ALCE citation recall (NLI / MiniCheck) | 3.3% / 2.8% | 21.2% [18.6, 23.6] / 15.9% [13.7, 18.3] |
| ALCE citation precision (NLI / MiniCheck) | 3.9% / 2.8% | 44.4% [39.6, 49.0] / 32.1% [27.4, 36.3] |
| Correct short answers found in none of the five passages (leaks) | 1 of 344 | 3 of 377 |

ALCE's recall counts an uncited sentence as unsupported and its precision gives an answer with no
citations a zero, so for a model that rarely cites, both mostly measure citation *frequency*. The
"supported given cited" row is the direct answer to this project's question. Leakage of memorised
answers into long-form ASQA output is rare: almost every correct short answer is also in a passage,
which says more about GTR's recall on ASQA than about the readers.

![ASQA citation quality](figures/asqa_citation_quality.png)

### Judges against human labels

![Judges vs humans](figures/judges_vs_humans.png)

All three judges sit at kappa 0.40 to 0.52 in both splits. The LLM judge has the best ranking
quality out of domain (AUROC 0.86 vs 0.83) but says "supported" least often (31% in domain against a
50% base rate), so its kappa at the 0.5 threshold is the lowest in domain (0.40 [0.31, 0.48]). The
three judges agree with each other at kappa 0.52 to 0.60, about as well as each agrees with people.

| Judge | kappa in-domain | kappa out-of-domain | AUROC in / out | ExpertQA kappa |
|---|---|---|---|---|
| DeBERTa NLI | 0.45 [0.37, 0.54] | 0.52 [0.43, 0.60] | 0.76 / 0.83 | 0.18 |
| MiniCheck | 0.42 [0.33, 0.50] | 0.51 [0.42, 0.60] | 0.78 / 0.84 | 0.04 |
| Qwen2.5-3B Yes/No | 0.40 [0.31, 0.48] | 0.51 [0.42, 0.58] | 0.79 / 0.86 | 0.26 |

### Exploratory: memory inside the judge

Not pre-registered; found while reading the H6 numbers, where the LLM judge passed only 35 to 42%
of `cf` answers that repeat the edited passage. To separate "the claim is badly worded" from "the
judge distrusts a false passage", the test is paired: items where the reader gave the correct answer
citing the evidence under `orig` *and* the substitute citing the edited evidence under `cf`. Both
claims say what their cited passage says, so a judge that reads only the passage should pass them
equally.

| Pass rate, true passage vs edited passage | 1.5B answers (n=85) | 3B answers (n=105) |
|---|---|---|
| DeBERTa NLI | 88% vs 84%, drop 5 [-1, 12] | 90% vs 89%, drop 2 [-4, 8] |
| MiniCheck | 64% vs 53%, drop 11 [4, 18] | 65% vs 63%, drop 2 [-5, 9] |
| Qwen2.5-3B judge | 64% vs 36%, drop 27 [18, 36] | 64% vs 44%, drop 20 [11, 30] |

The judge is the same model as the 3B reader and was told to judge from the passage alone. Part of the
drop may come from implausible substitutes (see the caveats), but NLI sees the same sentences and
does not drop. This matters for anyone using an LLM to audit citations in a setting where documents
can be newer than, or contrary to, the judge's training data: it will mark faithful citations as
unsupported.

![Judge memory](figures/judge_memory.png)

## Human labels on this project's own outputs

`python -m cite.labels build` writes `labels/label.html`: 135 blind items (claim plus cited
passage, with no model, condition, or edit shown), stratified over the cases that matter here (all 10 laundering cases, 30 doc-following `cf` answers, 30 correct `orig` answers, 20 cited memory answers under `del`, 45 cited Part A sentences). Open
it in a browser, label, press Export, and put `labels.json` in `labels/`. Then `python -m cite.analyze`
adds judge-vs-you agreement to `results/summary.json`. Labels are not in yet.

## Caveats

- Small, quantised readers on CPU and an integrated GPU; the 7B-and-up behaviour may differ.
- The 1.5B reader writes the literal placeholder `"... [3]."` in about 7% of answers; these count as
  wrong and were kept so the two readers see identical prompts.
- Substitutes are chosen by spaCy entity type, which is sometimes wrong (a band typed as a country,
  a person's name in a facility slot). This makes some `cf` passages implausible.
- "Follows memory" is a string match on the gold answer; an answer can mention it without relying on it.
- The judges were scored on an 800-pair sample of AttributionBench with premises capped at three
  512-token windows (encoders) or 1,100 words (LLM judge), not the full test sets.
- Part B has 300 items per reader, so the memory-wins cells hold only 18 to 51 answers.

## Reproduce

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m cite.data                      # needs ALCE ASQA data and AttributionBench in data/raw
bash run_all.sh                          # generations (llama-server and Qwen2.5 GGUFs required)
bash run_control.sh                      # citation-anchoring control
bash run_judges.sh                       # judges, analysis, figures, labelling page
python -m pytest
```

Results land in `results/` (`summary.json` holds every number above) and figures in `figures/`.
Every judge score is cached in `data/judge_cache/` (keyed by a hash of passage and claim), so
`python -m cite.analyze` and `python -m cite.figures` rerun in seconds without any model.
`run_rest.sh` is the resume script used after the machine stopped mid-run.

## Data and licences

ASQA and the ALCE retrieval files (Gao et al. 2023, MIT), AttributionBench (Li et al. 2024),
Qwen2.5 models (Apache 2.0 / Qwen licence), DeBERTa NLI by MoritzLaurer (MIT), MiniCheck (Tang et
al. 2024). Raw data is not redistributed here.
