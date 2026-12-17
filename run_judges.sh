#!/usr/bin/env bash
# Judge chain: waits for each generation file to be complete, then scores it.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 CITE_THREADS=4
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
wait_for() { until [ "$(lines "$1")" -ge "$2" ]; do sleep 60; done; }
until grep -q -E "800/800|Traceback" logs/judge_nli_attr.log; do sleep 30; done
python -m cite.run_judges --judge minicheck --what attr
wait_for results/gen_b_3b.jsonl 1200
python -m cite.run_judges --judge nli --what b
python -m cite.run_judges --judge minicheck --what b
wait_for results/gen_a_3b.jsonl 300
python -m cite.run_judges --judge llm --what attr b a
python -m cite.run_judges --judge nli --what a
python -m cite.run_judges --judge minicheck --what a
python -m cite.analyze > logs/analyze.log 2>&1
python -m cite.figures >> logs/analyze.log 2>&1
python -m cite.labels build >> logs/analyze.log 2>&1
echo CHAIN DONE
