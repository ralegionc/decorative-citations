#!/usr/bin/env bash
# Resume after the machine stopped: finish Part A 3B, then the remaining judges.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 CITE_THREADS=4
mkdir -p logs
python -m cite.run_gen --part a --model 3b
python -m cite.run_judges --judge nli --what a
python -m cite.run_judges --judge minicheck --what a
python -m cite.run_judges --judge llm --what attr b a
python -m cite.analyze > logs/analyze.log 2>&1
python -m cite.figures >> logs/analyze.log 2>&1
python -m cite.labels build >> logs/analyze.log 2>&1
echo CHAIN DONE
