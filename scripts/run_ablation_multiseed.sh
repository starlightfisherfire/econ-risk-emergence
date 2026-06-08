#!/bin/bash
# Multi-seed absorption ablation sweep
# Seeds: 42, 123, 456  x  Death Penalties: -10, -100, -500, -1000
cd /home/brucewu/econ_risk_emergence

PYTHON=/home/brucewu/miniconda3/bin/python
SCRIPT=scripts/run_absorption_ablation.py
OUTBASE=runs/ablation_multiseed

mkdir -p $OUTBASE

for dp in -10 -100 -500 -1000; do
  for seed in 42 123 456; do
    echo "=== dp=$dp seed=$seed ==="
    $PYTHON $SCRIPT \
      --episodes 600 --seed $seed --death-penalty $dp \
      --output-dir $OUTBASE/dp${dp#-}_s${seed} \
      2>&1 | grep -E "(KEY RESULT|Alpha)"
    echo "---"
  done
done

echo "ALL DONE"
