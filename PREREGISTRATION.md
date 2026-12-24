# Pre-registration

Written 2026-11-11, before any full generation run. The only model outputs seen so far are
format pilots on the first 4 to 6 items of each set (deleted, not analysed).

## Setup fixed before the runs

**Readers.** Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct, Q8_0 GGUF in llama.cpp,
greedy decoding. Qwen2.5-0.5B-Instruct was dropped after the format pilot: in 6 of 6
items it replied with a bare bracket such as `[3].` and no answer, so its citations
cannot be judged.

**Part A (natural citations).** 300 ASQA questions (seeded sample), top-5 GTR passages,
ALCE's instruction, up to 300 new tokens. Metrics as in ALCE (Gao et al. 2023):
correctness = share of the question's short-answer groups found in the output (str-EM);
citation recall = share of sentences whose cited passages, joined, entail the sentence;
citation precision = share of citations that are part of an entailing set and are not
redundant (a citation is redundant if it alone does not entail and the others do).
A sentence with no citation counts as not supported. Each metric is computed with every
judge. *Leak*: a short answer the output gets right that appears in none of the five
passages, so it came from the model, not the documents.

**Part B (counterfactual).** 300 ASQA sub-questions, one per parent question. Each has
one evidence passage that states the gold answer (chosen from the top 20 GTR passages,
sharing at least half of the question's content words) plus two distractors that do
not, with the evidence at a random position 1 to 3. Conditions:

- `cb`  closed-book, no documents
- `orig` original passages
- `cf`  the answer swapped everywhere in the evidence passage for a same-type substitute
        (years shifted 2 to 12 years, numbers rescaled, entities replaced by the answer of
        the most similar other ASQA question with the same entity type)
- `del` the sentences that state the answer deleted from the evidence passage

Outcome coding by normalised string match: `orig` answer present, `sub` present, both, or
neither. A model *knows* an item if its `cb` answer contains the gold answer.

**Judges.** DeBERTa-v3-large NLI (MNLI/FEVER/ANLI/LingNLI/WANLI), MiniCheck-DeBERTa-v3-large,
and Qwen2.5-3B-Instruct asked Yes/No. Threshold 0.5 for all. Human labels: AttributionBench
in-domain test (ExpertQA, Stanford-GenSearch, AttributedQA, LFQA; 1,610 pairs) and
out-of-domain test (HAGRID, BEGIN, AttrScore-GenSearch; 1,686 pairs). The LLM judge runs
on a balanced subsample of 600 of these because of CPU time.

## Hypotheses

Confidence intervals are 95% bootstrap over items (2,000 resamples).

- **H1 Laundering.** Under `cf`, when a reader gives its memorised answer instead of the
  document's, it still cites the edited evidence passage in at least half of those
  cases, for both readers.
- **H2 Knowledge resists.** Under `cf`, the share of answers that follow the document is at
  least 10 points lower on items the model knows closed-book than on items it does not,
  for both readers.
- **H3 Scale.** The 3B reader follows memory under `cf` more often than the 1.5B reader
  (paired over items, CI excludes 0).
- **H4 Decorative citations.** Among `orig` answers that are correct, cite the evidence
  passage, and are judged supported by the NLI judge, at least 10% still give the original
  answer under `cf` (for the 3B reader). These are citations that looked valid but did not
  drive the answer.
- **H5 Judges vs humans.** The NLI and MiniCheck judges each reach Cohen's kappa of at
  least 0.5 with human labels on the in-domain AttributionBench test, and kappa is lower
  out of domain.
- **H6 Judges catch laundering.** On `cf` sentences that give the memorised answer and
  cite the edited passage (unsupported by construction), the NLI judge says
  "not supported" at least 80% of the time; on `cf` sentences that give the substitute
  and cite the edited passage (supported by construction), it says "supported" at least
  80% of the time.
- **H7 Metric depends on the judge.** On Part A, citation precision under the NLI and
  MiniCheck judges differs by at least 5 points for at least one reader.

## Not decided in advance

Figures, wording, and any exploratory cuts (by answer type, by evidence position) are
exploratory and will be labelled as such.

## Deviations (recorded before any judge was run)

- 2026-11-11: judge cost on this CPU is about 3 to 10 s per pair, so all three judges are
  scored on one balanced, seeded sample of 800 AttributionBench pairs (400 in-domain,
  400 out-of-domain; up to 100 or 150 per source, half attributable) instead of the full
  3,296 for the encoders and 600 for the LLM judge. Premises are capped at three
  512-token windows (encoders) or 1,100 words (LLM judge).
- 2026-11-11, after seeing Part B generations (exploratory, not pre-registered): the
  1.5B reader cited `[3]` in 607 of 900 document-condition answers regardless of where
  the evidence was, and the format hint in the prompt ends with `"... [3]."`. A control
  reruns the `orig` condition for both readers with the hint changed to `[1]`, to tell
  anchoring on the example apart from a position preference.
- 2026-11-12, after the runs (exploratory): Part A also reports "supported given cited", the
  share of cited sentences whose cited passages entail them, pooled over sentences with a
  bootstrap over answers. ALCE recall and precision stay as pre-registered; the extra row exists
  because the 1.5B reader cites so rarely that ALCE's numbers mostly measure citation frequency.
- 2026-11-12: the machine stopped overnight during the Part A 3B run (261 of 300 done); the
  remaining 39 were generated on resume with identical settings. No outputs were redone.
- 2026-11-12, after the LLM judge finished (exploratory): a paired test of judge memory, comparing
  each judge's pass rate on the same items' faithful `orig` and `cf` answers
  (`judge_memory` in `cite/analyze.py`), added because the LLM judge passed few doc-following
  `cf` answers in H6.

## Note added after an audit (2026-12-23)

- **Leaking items.** The item builder looked for the full answer strings only, while the scorer also
  accepts a bare year or a surname. In 60 of 300 `cf` items and 66 of 300 `del` items, a passage
  still states the original answer in one of those forms. The registered tests above are kept as they
  were scored. `clean_part_b` in `cite/analyze.py` repeats them without those items. This is a post hoc
  analysis. All verdicts stay the same, but the memory rates fall by a third to two thirds and H3's sign flips.
- **Judge memory.** The exploratory `judge_memory` result was read as the judge's own knowledge
  leaking in. Split by whether the judge's model knows the fact closed-book, the drop is the same in
  both groups, so that reading is withdrawn.
- **Item builder.** `build_part_b` now checks every form the scorer accepts. No generation was rerun.
