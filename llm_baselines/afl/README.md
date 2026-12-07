# AFL on PCond (TSP, CVRP)

AFL, the agentic framework of Zhang et al., *An Agentic Framework with LLMs for Solving Complex Vehicle Routing
Problems*, ICLR 2026 ([OpenReview](https://openreview.net/forum?id=BMOgYw4EhQ), code:
<https://github.com/ZHANG-NI/AFL>), run on PCond instances with a local LLM. AFL turns a VRPLIB instance into a
problem description, writes and judges a Python solver for it, and runs that solver. Each PCond instance becomes a
VRPLIB file with one extra field, `PREFERENCE`, holding the preference sentence verbatim.

```bibtex
@inproceedings{zhang2026afl,
  title     = {An Agentic Framework with LLMs for Solving Complex Vehicle Routing Problems},
  author    = {Zhang, Ni and Cao, Zhiguang and Zhou, Jianan and Zhang, Cong and Ong, Yew-Soon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=BMOgYw4EhQ}
}
```

## Licence and what this folder holds

Upstream AFL has no licence, so this repository holds none of its files; the patch carries only the changed lines.
This folder holds:

- `pcond/`: our adaptation (the instance converter, the LLM backend, the prompt extensions, the per-instance driver
  and the scorer);
- `afl_pcond.patch`: our changes to five upstream files (`describe.py`, `describe_judgement.py`,
  `code_generation.py`, `code_judgement.py`, `complete_code_revise.py`), without context lines (apply with
  `git apply --unidiff-zero`; `setup.sh` does this);
- `setup.sh`: clones upstream at the commit the runs used (`602c6be26f98204e514adef982577a9d5d5c215f`), without
  its `vrp/` instance folder, and applies the patch.

```bash
bash llm_baselines/afl/setup.sh                 # -> llm_baselines/afl/upstream (git-ignored)
# or: AFL_UPSTREAM=/some/dir bash llm_baselines/afl/setup.sh, and export AFL_UPSTREAM=/some/dir for the runs
```

## Protocol

- **What AFL sees:** coordinates, demands, capacity, node ids (the NodeIdx ids the sentence uses; CVRP depot 0) and
  the sentence verbatim (`pcond/data.py`). Not the condition type, Extra, the label or any cost; these go to
  `<run>/meta/`, which only `pcond/score.py` reads, once, after all runs. Uids and paths are type-neutral.
- **What the patch adds** (`pcond/afl_ext.py`): prompt lines saying that `PREFERENCE` is a hard constraint whose
  parameters are read from its text (no line names a preference type), caps on AFL's judge/revise loops (with an
  open model they can repeat forever), and tolerant parsing of the agents' replies.
- **LLM** (`pcond/llm_backend.py`, replacing AFL's OpenAI client; every agent uses the served model): Gemma-4-26B-A4B-it,
  RedHatAI's FP8-dynamic checkpoint (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, snapshot
  `ed35d7abe5d940da41b4ff06eb482feb0be8cb44`), served by vLLM 0.31 with Google's MTP drafter
  (`google/gemma-4-26B-A4B-it-assistant`, snapshot `6e5aaaf4c42b98394530b8fda2e95cadd65c151c`; lossless). Thinking off,
  temperature 1.0, top-p 0.95, top-k 64, at most 12,288 tokens per reply (`AFL_LLM_*` variables). Gemma is subject
  to Google's Gemma terms of use.
- **Solver runs:** AFL's generated solver at two iteration budgets, `--iterations 500,2000`; the tables report
  T = 2000.

## Setup

- Upstream AFL (`setup.sh`); git.
- The AFL driver (`pcond.run`) needs only the Python standard library; it runs inside the vLLM image in the SLURM
  example. The generated solvers import numpy.
- vLLM: `apptainer build vllm.sif docker://vllm/vllm-openai:v0.31.0-cu129` (or any OpenAI-compatible endpoint:
  `AFL_LLM_BASE_URL`, `AFL_LLM_MODEL`). In that image vLLM 0.31 needs `llm_baselines/common/vllm_shim` on
  `PYTHONPATH` (its torchcodec build does not load; the shim makes the optional import fail cleanly).
- Selection and scoring (`pcond.data`, `pcond.score`): a Python where the `drover` package imports (numpy, scipy,
  its Cython merge extension built).
- Data under `$DATA_DIR` (default `<repository>/data`). `--problems` takes: `tsp`, `tsp100`, `tsp500`, `tsp1000`
  (`$DATA_DIR/pcond_tsp/tsp<N>/test.txt`), `cvrp`, `cvrp100`, `cvrp200`, `cvrp500` (`pcond_cvrp/cvrp<N>/test.txt`),
  and zero-shot `tsp_zs`, `tsp_zs100`, `cvrp_zs`, `cvrp_zs100` (`$DATA_DIR/zero_shot/{tsp50,tsp100,cvrp50,cvrp100}/test.txt`).
  AFL is not run on MIS.

## Run

The modules run as the `pcond` package with `llm_baselines/afl` on `PYTHONPATH`; they find the repository root
themselves (or `DROVER_ROOT`).

```bash
cd llm_baselines/afl
export PYTHONPATH=$PWD DATA_DIR=/path/to/data
RUN=$PWD/../../runs/afl/tsp50
# 1. instances: --per_type 0 takes every line (corrupted sentences excluded), --per_type k draws k per type
python -P -m pcond.data --out $RUN --problems tsp --per_type 0
# 2. an LLM server, then AFL on every instance without a result.json (resumable; --shard i/k splits a run)
vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --revision ed35d7abe5d940da41b4ff06eb482feb0be8cb44 --port 8000 \
    --max-model-len 40960 --reasoning-parser gemma4 --seed 0 --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
    --speculative-config '{"model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 6}' &
AFL_LLM_BASE_URL=http://127.0.0.1:8000/v1 AFL_LLM_MODEL=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
    python -P -m pcond.run --out $RUN --workers 16
# 3. score: writes $RUN/scores.csv and $RUN/summary.md (SR, penalized gap, runtime per T)
python -P -m pcond.score --out $RUN
```

Use `--max-model-len 65536` for TSP-500/1000 and CVRP-500 (prompts reach ~36K tokens). The SLURM example
`pcond/slurm/afl_run.slurm` does steps 2 and 3 on one GPU (`OUT`, `VLLM_IMG`, `SCORE_PY`, `WORKERS`, `MODEL`,
`DRAFTER`, `SPEC`, `MAX_MODEL_LEN`, `RUN_ARGS`).

## Test (CPU)

A fake LLM server answers AFL's agents in their formats (a bracketed node list in the constraints, verdicts with
markdown, a first program that fails AFL's output check); one instance per type must end `ok` after one repair:

```bash
DATA_DIR=/path/to/data PY=python bash llm_baselines/afl/pcond/tests/test_pipeline.sh /tmp/afl_test
```
