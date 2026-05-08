# Per-Neighbor Budget as a Dominant Confound in Multi-Agent LLM Topology Studies

Code for the paper "Per-Neighbor Information Budget Determines Multi-Agent System Quality Under Truncation Aggregation".

## Directory Structure

```
experiment/             # Experiment runners
  run_kregular_ablation.py     # k-regular sweep, budget sweep, equalized budget (main experiments)
  run_robustness_ablation.py   # Round count, agent count, length-matched controls
  run_distributed.py           # Multi-node distributed MAS discussion
  comm_cost_model.py           # Analytical communication cost model
  ctkcap_study.py              # CTK-cap per-neighbor capped truncation study

pipeline/               # Core infrastructure
  agent_pipeline.py             # Agent discussion pipeline (16 agents, 3 rounds)
  utils.py                      # Shared utilities (topology builders, evaluation helpers)
  quality_eval.py               # Evaluation metrics (SC, MV, Bo4, Wilson CI, TOST)
  toposched.py                  # Topology-aware scheduling algorithms
  topo_experiment.py            # Topology experiment framework

analysis/               # Result analysis and figure generation
  analyze_kregular.py           # Statistical analysis for k-regular ablation
  analyze_robustness.py         # Analysis for robustness ablation experiments
  analyze_distributed.py        # Analysis for distributed experiments
  analyze_cost_normalized.py    # Cost-normalized quality analysis
  analyze_copy_rate.py          # Copy-rate proxy analysis

scheduler/              # GPU job schedulers
  run_kregular.sh               # Scheduler for k-regular experiments
  run_cliff_diagnosis.sh        # Scheduler for budget cliff diagnosis
  run_cross_benchmark.sh        # Scheduler for MATH/HumanEval cross-benchmark
  run_multiseed_erdosrenyi.sh   # Scheduler for multi-seed + Erdos-Renyi validation
  run_distributed.sh            # Scheduler for distributed experiments
```

## Requirements

- Python 3.10+
- PyTorch 2.x
- vLLM 0.18.0
- transformers, datasets, networkx, numpy, scipy, matplotlib

## Quick Start

```bash
# k-regular ablation on GSM8K
python experiment/run_kregular_ablation.py \
  --model Qwen7B --topology KRegular --k-degree 4 \
  --budget 256 --dataset gsm8k --n-tasks 500 --seed 42

# Equalized per-neighbor budget
python experiment/run_kregular_ablation.py \
  --model Qwen7B --topology KRegular --k-degree 8 \
  --budget 2048 --budget-per-neighbor \
  --dataset gsm8k --n-tasks 500 --seed 42

# Cross-benchmark (MATH)
python experiment/run_kregular_ablation.py \
  --model Qwen7B --topology Ring --budget 256 \
  --dataset math --n-tasks 500 --seed 42
```

## Benchmarks

| Benchmark | Tasks | Metric |
|-----------|-------|--------|
| GSM8K | 500 (subset) | Exact numeric match |
| MATH (algebra) | 500 | `\boxed{}` extraction |
| HumanEval | 164 | Pass@1 |
| ARC-Challenge | 500 | Multiple-choice |

All datasets loaded via HuggingFace `datasets`.
