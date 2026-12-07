# Two-stage baseline: an LLM writes the constraints, a solver solves

Our own LLM baseline. Stage 1: an LLM reads the preference sentence and writes it as constraints into a base program
that solves the plain problem with the label pipeline's solver (LKH-3 for TSP, OR-Tools for CVRP, Gurobi for MIS).
Stage 2: that program solves the instance, at a fixed budget (10 s in the paper's tables), at the label pipeline's
budget (`natural`) or at DROVER's time per instance (`drover`).

## Protocol

- **What the LLM sees** (`prompts.py`, one template for all problems): the base program (`base_programs/*.py`), the
  solver's complete public interface (`base_programs/reference_*.txt`, listed mechanically by `make_reference.py`, so
  nothing in it was chosen with the preference types in mind), the instance size and the sentence, verbatim. Nodes
  are named by the NodeIdx ids the sentence uses (CVRP depot: 0).
- **What it does not see:** the condition type, Extra, the label, any cost, our checker, or advice on which solver
  feature fits which requirement.
- **No checker.** Nothing checks the preference before scoring, which runs once at the end (`score.py`, the only
  module that reads `meta/`). `data.py --lock_meta` makes `meta/` unreadable until then.
- **Repairs: runtime and base-problem errors only**, at most 2, in the same conversation: a crash, a timeout, no
  `SOLUTION:` line or `SOLUTION: null`, or a solution that breaks the base problem (`validate.py`: not a tour, a
  customer not served once, a route over capacity, two adjacent selected nodes). Error text has all directory names
  removed. Each program runs alone in a fresh temporary directory with only `program.py` and `instance.json`.
- One program per instance, a fixed seed per instance and round, no best-of-k. The `first` run reports the round-0
  program without repairs.

## Setup

- **LLM:** Gemma-4-26B-A4B-it, RedHatAI's FP8-dynamic checkpoint (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, snapshot
  `ed35d7abe5d940da41b4ff06eb482feb0be8cb44`), served by vLLM 0.31 (`docker://vllm/vllm-openai:v0.31.0-cu129`) with
  Google's MTP drafter (`google/gemma-4-26B-A4B-it-assistant`, snapshot `6e5aaaf4c42b98394530b8fda2e95cadd65c151c`;
  speculative decoding is lossless) and the `gemma4` reasoning parser. Thinking on; temperature 1.0, top-p 0.95,
  top-k 64; at most 30,000 tokens per reply in a 49,152-token context (`llm.py`). Gemma is subject to Google's Gemma
  terms of use.
- **Harness** (`data`, `generate`, `execute`): Python >= 3.10, standard library only.
- **Solvers** (the environments the generated programs run in):
  - LKH-3.0.13 (`LKH_BIN`, else `LKH` on the PATH); download and build it from the LKH-3 site (academic licence, not
    shipped here);
  - `TWO_STAGE_PY_ROUTING`: a Python with numpy and OR-Tools 9.15 (Apache 2.0), for TSP and CVRP;
  - `TWO_STAGE_PY_MIS`: a Python with numpy and gurobipy 13.0.2, for MIS; Gurobi needs a licence
    (`GRB_LICENSE_FILE`; free academic licences exist).
  Both Pythons default to the one running the harness.
- **Scoring** (`score.py`): a Python where the `drover` package imports (numpy, scipy, its Cython merge extension
  built), with the repository root on `PYTHONPATH`.
- **Data:** `$DATA_DIR` (default `<repository>/data`) laid out as on Hugging Face; `common.SETS` maps set names to
  files: `tsp`, `tsp100`, `tsp500`, `tsp1000` -> `$DATA_DIR/pcond_tsp/tsp<N>/{test,val}.txt`; `cvrp`, `cvrp100`,
  `cvrp200`, `cvrp500` -> `pcond_cvrp/cvrp<N>/`; `mis`, `mis800` -> `pcond_mis/rb200_300/`, `pcond_mis/rb800_1200/`;
  zero-shot `tsp_zs`, `tsp_zs100`, `cvrp_zs`, `cvrp_zs100`, `mis_zs`, `mis_zs800` ->
  `$DATA_DIR/zero_shot/{tsp50,tsp100,cvrp50,cvrp100,mis_rb200_300,mis_rb800_1200}/test.txt`.

## Run

From the repository root, with `PYTHONPATH=$PWD` (all modules run as `python -P -m llm_baselines.two_stage.<step>`):

```bash
export PYTHONPATH=$PWD DATA_DIR=/path/to/data LKH_BIN=/path/to/LKH-3.0.13/LKH \
       TWO_STAGE_PY_ROUTING=/path/to/routing/python TWO_STAGE_PY_MIS=/path/to/gurobi/python GRB_LICENSE_FILE=/path/to/gurobi.lic
RUN=runs/two_stage/tsp50
# 1. instances (every line, corrupted sentences excluded); the paper's run: --runs 10,drover,natural --main 10
python -P -m llm_baselines.two_stage.data --out $RUN --sets tsp --runs 10,drover,natural --main 10 --lock_meta
# 2. an LLM server (any OpenAI-compatible chat endpoint), then stage 1
vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --revision ed35d7abe5d940da41b4ff06eb482feb0be8cb44 --port 8000 \
    --max-model-len 49152 --reasoning-parser gemma4 --seed 0 --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
    --speculative-config '{"model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 6}' &
python -P -m llm_baselines.two_stage.generate --out $RUN --base_url http://127.0.0.1:8000/v1 \
    --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
# 3. stage 2: every final program at each budget (and `first`), each pinned to its own cores
python -P -m llm_baselines.two_stage.execute --out $RUN
# 4. score once, after every run: writes $RUN/scores.csv and $RUN/summary.md
chmod 700 $RUN/meta
python -P -m llm_baselines.two_stage.score --out $RUN
```

`--sets` takes several sets (e.g. `tsp,tsp100,cvrp,mis,cvrp_zs`); `--split val` selects from the validation files
(standard sets only); `--per_type k` draws k lines per condition type. Resubmitting `generate` or `execute` resumes.
The paper's tables use run `10s` (SR, penalized Gap; Overall = the mean over condition types, as in `summary.md`)
and `first` for the numbers without repairs.

**SLURM examples** (`slurm/`, written for one cluster's partitions; adapt them): `prepare.slurm` (step 1 on a CPU
node), `generate.slurm` (vLLM in an Apptainer image + stage 1; `VLLM_IMG`, `MODEL`, `DRAFTER`), `execute.slurm`
(stage 2 + scoring; `SCORE_PY`), `submit.sh` (both, chained) and `launch_full.sh` (the full run: generation jobs on
several GPU partitions sharing one instance queue, then execution per set).

## Files

| File | What |
|---|---|
| `data.py` | Instance selection (the shared parser and corrupted-sentence filter in `llm_baselines/common`, AFL's seeds). Writes `work/<uid>/{instance.json, sentence.txt}`, `meta/<uid>.json`, `instances.jsonl`, `config.json`. |
| `common.py` | Test sets, budgets (`natural`, `drover`), solvers, environment variables. |
| `prompts.py`, `llm.py` | Prompt template and repair message; chat client. `python -m llm_baselines.two_stage.prompts <work dir>` prints a prompt. |
| `generate.py` | Stage 1: LLM, validation run, repairs. Several jobs can share a run (claims). |
| `runner.py`, `run_wrapper.py`, `validate.py` | Run one program pinned to its cores, with an 8 GB memory cap and a timeout; read its output; check the base problem. |
| `execute.py`, `score.py` | Stage 2; scoring with DROVER's evaluator. |
| `make_reference.py`, `base_programs/` | Base programs and each solver's complete interface. |
| `tests/` | `test_units.py` (no pytest needed) and `test_pipeline.sh` (label programs must score SR 1 / gap 0; a fake LLM whose first program is broken must be repaired). |

## Tests (CPU)

```bash
PYTHONPATH=$PWD LKH_BIN=... python -P -m llm_baselines.two_stage.tests.test_units
PY=python SCORE_PY=python LKH_BIN=... TWO_STAGE_PY_ROUTING=... TWO_STAGE_PY_MIS=... GRB_LICENSE_FILE=... \
    bash llm_baselines/two_stage/tests/test_pipeline.sh /tmp/two_stage_test
```
