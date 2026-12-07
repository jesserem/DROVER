# DROVER: Diffusion-Based Routing with Verbal Preferences

Code, data and checkpoints for the AAAI-27 paper *DROVER: Diffusion-Based Routing with Verbal Preferences*.

DROVER solves combinatorial optimization problems (TSP, CVRP and Maximum Independent Set) under a preference stated
in natural language, such as "visit node 12 right after node 40" or "use at most 3 vehicles". A frozen text encoder
(Gemma-4-E2B-it) embeds the sentence; a masked discrete diffusion model, conditioned on the embedding, predicts the
solution, and its sampler projects every step onto feasible partial solutions. Guidance mixes the conditional
prediction with a learned reference prediction (`--guidance`, the w of the paper; w = 1 in all main tables).

## Contents

```
train.py                  training and testing (one entry point)
precompute_embeddings.py  text embeddings of every command, computed once per dataset file
drover/                   the model: network, diffusion sampler, data loading, decoders, constraint checkers
scripts/                  train.sh / test.sh / zero_shot.sh with the settings of every released model
env/                      container definition and package versions
llm_baselines/            the LLM baselines of the paper (two-stage LLM + solver, AFL, LLMCoSolver)
```

## Installation

The paper models were trained and tested in the NVIDIA PyTorch 26.02 container (Python 3.12, PyTorch 2.11, CUDA 13.1)
with the packages in `env/requirements.txt`. To build the same environment with Apptainer:

```bash
apptainer build drover.sif env/drover.def
export PYTHON="apptainer exec --nv drover.sif python"   # used by the scripts
```

or install into an existing Python 3.12 environment with a CUDA build of PyTorch 2.11:

```bash
pip install -r env/requirements.txt
```

`dion` (the Muon optimizer) is only needed for training. The scripts compile the two Cython decoding modules on first
use (`cd drover/decoding/cython_merge && python setup.py build_ext --inplace`, same for `cython_merge_cvrp`); the C++
projection kernels are compiled by PyTorch on first use (needs a C++17 compiler with OpenMP; set `NEXCO_NO_OPENMP=1`
without OpenMP). The text encoder `google/gemma-4-E2B-it` is downloaded from Hugging Face on first use.

## Data and checkpoints

Datasets: <https://huggingface.co/datasets/jesserem/DROVER>. Checkpoints: <https://huggingface.co/jesserem/DROVER>.

```bash
hf download jesserem/DROVER --repo-type dataset --local-dir data   # all sets, 35 GB gzipped
# one set only, e.g.: --include "pcond_tsp/tsp50/*"
(cd data && md5sum -c --ignore-missing MD5SUMS.txt)
find data -name "*.txt.gz" -exec gunzip {} +
hf download jesserem/DROVER --local-dir checkpoints                # 3.5 GB
```

(`hf` comes with `huggingface_hub`, which is in `env/requirements.txt`.) The scripts expect this layout in `data/`
(or point `DATA_DIR` to it):

```
data/pcond_tsp/{tsp50,tsp100,tsp500,tsp1000}/{train,val,test}.txt
data/pcond_cvrp/{cvrp50,cvrp100,cvrp200,cvrp500}/{train,val,test}.txt
data/pcond_mis/{rb200_300,rb800_1200}/{train,val,test}.txt
data/zero_shot/{tsp50,tsp100,cvrp50,cvrp100,mis_rb200_300,mis_rb800_1200}/test.txt
```

Each line is one instance: node ids (`NodeIdx`), the instance (`points`; CVRP adds `depots`, `demands`, `capacity`;
MIS gives the graph), the labeled solution (`output` / `label`), the sentence (`command`), its condition type
(`CondType`) and the parameters the checker needs (`Extra`). Instances with `CondType 1` are unconstrained (standard)
instances; their command is empty and the model uses the learned reference instead of a sentence.

Put the checkpoints in `checkpoints/` (or point `CKPT_DIR` to them). Each model is one file,
`checkpoints/<model>.safetensors`, with the trained weights used for all results in the paper; its metadata holds the
architecture (checked when the code loads the model) and the training settings. The model name is also the name the
scripts take:

| Model | Problem | Training data |
|---|---|---|
| `tsp_50`, `tsp_100` | TSP | `pcond_tsp/tsp50`, `tsp100` |
| `tsp_500` | TSP | `pcond_tsp/tsp500` |
| `tsp_1000` | TSP | `pcond_tsp/tsp1000` |
| `cvrp_50` | CVRP | `pcond_cvrp/cvrp50` |
| `cvrp_100` | CVRP | `pcond_cvrp/cvrp100` |
| `cvrp_200`, `cvrp_500` | CVRP | `pcond_cvrp/cvrp200`, `cvrp500` |
| `mis_200_300` | MIS | `pcond_mis/rb200_300` |
| `mis_800_1200` | MIS | `pcond_mis/rb800_1200` |

## Testing

```bash
scripts/test.sh tsp_50           # T_s = 5 and 25, w = 1, P = 1, one GPU
scripts/test.sh cvrp_200 25      # one T_s
P=4 scripts/test.sh tsp_100 5    # four samples per instance
```

The script first embeds the commands of the validation and test files (`precompute_embeddings.py`; cached in
`EMB_DIR`), then validates on 50 instances and tests on the test file with the paper's settings for that model
(`scripts/models.sh`). Results are logged to Weights & Biases (`WANDB_MODE=offline` works without an account;
`LOGGER=csv` writes CSV files instead) and printed at the end. Per-instance results are written to
`runs/<run>/instance_results/`.

The paper's columns per condition type `<type>`:

| Paper | Logged metric |
|---|---|
| SR | `test_<type>/success_rate` |
| g_succ (gap on the instances that satisfy the preference, %) | `test_<type>/success_greedy_drop` |
| Gap | SR · g_succ + (1 − SR) · 100 |
| Overall | mean over the conditional types (all types except `standard`) |
| Time | `test/all_greedy_time` (seconds per instance) |
| Standard CO (App. F.6): length, gap, time | `test_standard/greedy_cost_raw`, `test_standard/greedy_drop`, `test_standard/all_greedy_time` |

For MIS the costs are set sizes. MIS sampling is stochastic, so reruns differ slightly.

### Zero-shot condition types (Table 2, App. F.4)

```bash
scripts/zero_shot.sh tsp_50      # also tsp_100, cvrp_50, cvrp_100, mis_200_300, mis_800_1200
```

runs the model on the zero-shot set of its size for w in {0.5, 0.6, ..., 1.5} and T_s in {5, 25} (`W_GRID`,
`TS_LIST`). App. F.4 reports, per condition type and T_s, the w with the lowest Gap.

## Training

```bash
scripts/train.sh tsp_50
```

trains with the settings of the paper run (per-GPU batch, learning rate, warm-up, number of GPUs; see
`scripts/models.sh`). The script embeds the training, validation and test commands first; for the training sets this
takes long and needs a lot of disk space (`EMB_DIR`). Checkpoints are written to `runs/train_<model>/`; the best ones
by validation success rate and by validation gap are kept. These Lightning `.ckpt` files hold the raw and the EMA
weights; `scripts/test.sh` tests them with `CKPT=<file>` (`TEST_WEIGHTS=ema` for the EMA weights).

The larger models start from the run of the next smaller size (`INIT` in `scripts/models.sh`). Give the starting
checkpoint with `INIT_FROM`: the `.ckpt` of your own run of the smaller model (as in the paper), or the released
file with raw weights:

```bash
INIT_FROM=runs/train_tsp_500/<...>/checkpoints/<...>.ckpt scripts/train.sh tsp_1000
INIT_FROM=checkpoints/tsp_500.safetensors INIT_WEIGHTS=raw scripts/train.sh tsp_1000
```

Other options of `train.py` (`python train.py --help`): `--guide_training cfg` trains with classifier-free guidance
(reference instances dropped, conditional dropout) and `--no_adaln` / `--no_joint_attention` remove the AdaLN
conditioning or the joint attention (the ablations of Table 5).

## Running on SLURM

The scripts work inside an allocation: multi-GPU runs are started with `srun` (one task per GPU). For example

```bash
sbatch --gpus-per-node=2 --ntasks-per-node=2 --cpus-per-task=16 --time=48:00:00 \
       --wrap "scripts/train.sh tsp_50"
sbatch --gpus=1 --cpus-per-task=16 --time=02:00:00 --wrap "scripts/test.sh tsp_50"
```

## LLM baselines

See `llm_baselines/README.md`.

## Citation

```bibtex
@inproceedings{vanremmerden2027drover,
  title     = {{DROVER}: Diffusion-Based Routing with Verbal Preferences},
  author    = {van Remmerden, Jesse and Wu, Yaoxin and Zhang, Yingqian and Bukhsh, Zaharah},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`). The text encoder Gemma-4-E2B-it has its own license on Hugging Face.
