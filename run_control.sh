#!/usr/bin/env bash
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
for m in 1.5b 3b; do python -m cite.run_gen --part b --model $m --hint 1 --conds orig --port 8933 --slots 2; done
echo CONTROL DONE
