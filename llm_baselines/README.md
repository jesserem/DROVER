# LLM baselines

Three baselines that take the preference as language, each scored once at the end with DROVER's evaluators
(`drover.conditions`). During solving none of them sees the condition type, Extra, the label or a checker verdict.

| Folder | Baseline | Problems |
|---|---|---|
| `two_stage/` | Our two-stage baseline: an LLM writes the preference as constraints into an LKH-3 / OR-Tools / Gurobi program | TSP, CVRP, MIS |
| `afl/` | AFL (Zhang et al., ICLR 2026), agentic code generation; upstream fetched and patched by `afl/setup.sh` | TSP, CVRP |
| `llmco/` | LLMCoSolver (Jiang et al., NeurIPS 2025), SFT + FOARL of Gemma-4-E2B on PCond data | TSP, CVRP, MIS |

`common/` holds what several baselines share: the dataset paths (`paths.py`: `DROVER_ROOT`, `DATA_DIR`), the PCond
routing-line parser (`pcond_routing.py`), the routing scorer (`routing_score.py`), the filter that drops corrupted
preference sentences before selection (`sentence_filter.py`) and a torchcodec shim for the vLLM 0.31 image
(`vllm_shim/`).

Datasets are read from `$DATA_DIR` (default `<repository>/data`), laid out as on Hugging Face:
`$DATA_DIR/pcond_{tsp,cvrp,mis}/<size>/{train,val,test}.txt` and `$DATA_DIR/zero_shot/<set>/test.txt`.
