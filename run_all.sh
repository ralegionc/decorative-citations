#!/usr/bin/env bash
# Full generation run: Part B first (the core test), then Part A.
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
for job in "b 1.5b" "b 3b" "a 1.5b" "a 3b"; do
  set -- $job
  python -m cite.run_gen --part $1 --model $2
done
