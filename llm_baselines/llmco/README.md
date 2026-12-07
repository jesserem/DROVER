# LLMCoSolver on PCond (TSP, CVRP, MIS)

LLMCoSolver (Jiang et al., *Large Language Models as End-to-end Combinatorial Optimization Solvers*, NeurIPS 2025,
[arXiv:2509.16865](https://arxiv.org/abs/2509.16865)) fine-tunes an LLM to write the solution directly: supervised
fine-tuning (SFT) on text-attributed instances, then FOARL, a GRPO stage with feasibility and optimality rewards.
Here it is trained on PCond data with a `google/gemma-4-E2B` backbone, so the preference sentence is part of the
instruction and the target is the PCond label, which satisfies it.

```bibtex
@inproceedings{jiang2025large,
  title     = {Large Language Models as End-to-end Combinatorial Optimization Solvers},
  author    = {Xia Jiang and Yaoxin Wu and Minshuo Li and Zhiguang Cao and Yingqian Zhang},
  booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year      = {2025},
  url       = {https://arxiv.org/abs/2509.16865}
}
```

**Licence.** LLMCoSolver is MIT-licensed (Copyright (c) 2025 Xia Jiang; `LICENSE-LLMCoSolver`). No upstream file is
copied here; `tai.py` reproduces its instance text and Alpaca prompt (`Envs/*Env.py`, `main_train.py`) string for
string, `rl_reward.py` its feasibility reward (`rewards.py`), and `train_sft.py` / `train_rl.py` its recipes
(`main_train.py`, `rl_train.py`, paper App. C). Gemma is subject to Google's Gemma terms of use.

## What differs from LLMCoSolver

- **Data** (`tai.py`): nodes are named by the line's NodeIdx ids, the ids the sentence uses (CVRP depot 0; the
  zero-shot files have no NodeIdx and use 1..N); the sentence is added verbatim to the instruction ("Additional
  requirement: ..."); the target is the PCond label. Condition types, Extra and labels are never in the prompt.
- **Training** (`train_sft.py`, `train_rl.py`): transformers + PEFT instead of unsloth + TRL (which cannot load
  Gemma-4), with the same objective (LoRA r = 64, alpha = 64, global batch 16, LR 2e-4, one epoch; FOARL with TRL
  0.15.2's GRPO loss); the docstrings list every implementation difference.
- **FOARL's optimality reward is DROVER's penalized gap** (`rl_reward.py`): R_o = 1 / (1 + G/100), with G the gap to
  the label if the answer is feasible and satisfies the preference (DROVER's evaluator, `score.py`) and 100 otherwise.
  The evaluator is used during RL training only; at test time the model gets the sentence and nothing else.
- **Option B**, the reported models: one model per problem on mixed 50 + 100 node data (250k + 250k samples), RL
  on 1,600 + 1,600 training lines SFT never saw (`make_rl_set.py`). MIS: SFT only, 40k samples of RB-[200-300].
- **Evaluation** (`evaluate.py`): one greedy answer per instance (P = 1). An answer that does not parse or breaks
  the base problem fails. Scores use DROVER's evaluators: SR, g_succ, penalized gap, feasibility rate.

## Setup

- A GPU container with torch, transformers (Gemma-4 support), peft, flash-attn, numpy, scipy and wandb, and the
  `drover` package importable (its Cython merge extension built); the repository root is put on `sys.path` by
  `tai.py` (or `DROVER_ROOT`). Training ran on 2 x H100 (DDP; 40 GB A100s work with gradient checkpointing).
- `LLMCO_DIR`: where the model, converted data, runs and evaluations go; `LLMCO_MODEL_DIR` (or `--model_dir`): the
  text-only checkpoint written by `prepare_model.py`.
- Data under `$DATA_DIR`: `pcond_tsp/tsp{50,100}`, `pcond_cvrp/cvrp{50,100}`, `pcond_mis/rb200_300`
  (`train.txt`, `val.txt`, `test.txt`); larger and zero-shot test files as listed in `slurm/common.sh`.

## Run

The scripts import each other by module name: run them from `llm_baselines/llmco` (the SLURM scripts run a copy of
the folder).

```bash
cd llm_baselines/llmco
export DATA_DIR=/path/to/data LLMCO_DIR=/path/to/llmco_runs LLMCO_MODEL_DIR=$LLMCO_DIR/gemma-4-E2B-text
# 1. text-only Gemma-4-E2B checkpoint (drops the vision and audio towers)
python prepare_model.py --src google/gemma-4-E2B --out $LLMCO_MODEL_DIR
# 2. tokenize the training files once (option B: 250k lines per size; MIS 64k)
python convert.py --problem tsp --src $DATA_DIR/pcond_tsp/tsp50/train.txt  --out $LLMCO_DIR/data/tsp50  --max_lines 250000
python convert.py --problem tsp --src $DATA_DIR/pcond_tsp/tsp100/train.txt --out $LLMCO_DIR/data/tsp100 --max_lines 250000
# 3. SFT on the mixed data (DDP over 2 GPUs; global batch 16 either way)
torchrun --standalone --nproc_per_node 2 train_sft.py --problem tsp \
    --data $LLMCO_DIR/data/tsp50:250000,$LLMCO_DIR/data/tsp100:250000 --out $LLMCO_DIR/runs/tsp_mix \
    --val_file $DATA_DIR/pcond_tsp/tsp50/val.txt,$DATA_DIR/pcond_tsp/tsp100/val.txt --compile 1 --resume auto
# 4. FOARL from the SFT adapter, on training lines SFT never read
python make_rl_set.py --data $LLMCO_DIR/data/tsp50,$LLMCO_DIR/data/tsp100 --n 1600 --out $LLMCO_DIR/data/rl/rl_tsp.txt
torchrun --standalone --nproc_per_node 2 train_rl.py --problem tsp --prompts $LLMCO_DIR/data/rl/rl_tsp.txt \
    --sft $LLMCO_DIR/runs/tsp_mix/final --out $LLMCO_DIR/runs/tsp_mix_rl \
    --val_file $DATA_DIR/pcond_tsp/tsp50/val.txt,$DATA_DIR/pcond_tsp/tsp100/val.txt --resume auto
# 5. evaluate and score a test file: writes answers and summaries to --out_dir
python evaluate.py --problem tsp --test_file $DATA_DIR/pcond_tsp/tsp50/test.txt \
    --adapter $LLMCO_DIR/runs/tsp_mix_rl/final --out_dir $LLMCO_DIR/eval/tsp_mix_rl/tsp50
```

CVRP is the same with `--problem cvrp` and `pcond_cvrp/cvrp{50,100}`; MIS uses `--problem mis`,
`pcond_mis/rb200_300`, `--max_lines 64000` and `--max_samples 40000`. With `--wandb_project`, training and evaluation log to
wandb (`WANDB_MODE=offline` works without a login).

**SLURM examples** (`slurm/`, for a cluster with Apptainer; `IMG` is the container, `APPTAINER_BIND` the folders to
bind): `convert.slurm`, `train.slurm` (`PROBLEM=tsp_mix|cvrp_mix|mis`), `rl.slurm` (`PROBLEM=tsp_mix|cvrp_mix`),
`eval.slurm` (`PROBLEM`, `NAME`, `TEST`); `common.sh` holds the paths and the data set keys.

## Checks (no GPU)

```bash
cd llm_baselines/llmco
python rl_reward.py $DATA_DIR/pcond_tsp/tsp50/val.txt tsp 50                       # labels score 2, garbage 0
python evaluate.py --problem cvrp --test_file $DATA_DIR/pcond_cvrp/cvrp50/test.txt --mock_gt --per_type 2 \
    --out_dir /tmp/llmco_mock                                                       # labels as answers: SR 1
```
