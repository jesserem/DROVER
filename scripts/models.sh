# Settings of the released models, as the paper runs used them (sourced, not run).
#
# load_model <name> sets:
#   DATASET     data folder under $DATA_DIR
#   ZERO_SHOT   zero-shot test set under $DATA_DIR (models that have one)
#   NGPU        GPUs of the training run (BATCH is per GPU)
#   ARCH        network settings (must match the checkpoint)
#   TRAIN       training settings
#   INIT        warm start of the paper run: "<parent> raw|ema <epoch>" (the raw or EMA weights of the
#               parent run's checkpoint at that epoch)
#   TEST        test settings
# The model name is also the name of its checkpoint file ($CKPT_DIR/<name>.safetensors).
# The models of the larger sizes were trained from the model of the next smaller size.

MODELS="tsp_50 tsp_100 tsp_500 tsp_1000 cvrp_50 cvrp_100 cvrp_200 cvrp_500 mis_200_300 mis_800_1200"

# Validation during training: 512 instances, T_s 6 (MIS: 10), w = 1.
COMMON_TRAIN="--validation_examples 512 --eval_batch_size 32 --guidance 1 --min_lr 1e-6"

load_model() {
  local tsp_arch="--problem_type tsp"
  local cvrp_arch="--problem_type cvrp --hidden_dim 512 --head_dim 64"
  local mis_arch="--problem_type mis --head_dim 64 --n_encoder_layers 8 --n_decoder_layers 16
    --mis_degree_features --mis_rwpe_steps 8 --rand_dim 8 --mis_struct_id_gain 4"
  # Validation alpha: the TSP runs used 0.05, the CVRP runs 0.1, the MIS runs --mis_alpha 0.5.
  local tsp_train="--inference_diffusion_steps 6 --nexco_alpha 0.05 --learning_rate 1e-3 --weight_decay 0.01"
  local cvrp_train="--inference_diffusion_steps 6 --nexco_alpha 0.1"
  local mis_train="--inference_diffusion_steps 10 --learning_rate 1e-3 --weight_decay 0.01 --warmup_steps 50
    --mis_relabel_unmentioned"
  local io12="--num_workers 12 --prefetch_factor 4 --shard_prefetch_depth 2"
  local io8="--num_workers 8 --prefetch_factor 2 --shard_prefetch_depth 1 --no_persistent_workers"
  # Test: T_s and w are set by test.sh; 2-opt runs on the unconstrained (standard) instances only.
  local tsp_test="--two_opt_iterations 1000"
  local cvrp_test="--two_opt_iterations 1000 --nexco_alpha 0.4 --eval_batch_size 1"
  INIT=""; ZERO_SHOT=""
  case $1 in
    tsp_50)
      DATASET=pcond_tsp/tsp50; ZERO_SHOT=zero_shot/tsp50; NGPU=2; ARCH=$tsp_arch
      TRAIN="$tsp_train --batch_size 1024 --warmup_steps 0 --num_epochs 50 $io12"
      TEST="$tsp_test --nexco_alpha 0.6 --eval_batch_size 32" ;;
    tsp_100)
      DATASET=pcond_tsp/tsp100; ZERO_SHOT=zero_shot/tsp100; NGPU=2; ARCH=$tsp_arch
      TRAIN="$tsp_train --batch_size 512 --warmup_steps 0 --num_epochs 50 $io12"
      TEST="$tsp_test --nexco_alpha 0.05 --eval_batch_size 1" ;;
    tsp_500)
      DATASET=pcond_tsp/tsp500; NGPU=2; ARCH=$tsp_arch
      TRAIN="$tsp_train --batch_size 128 --warmup_steps 0 --num_epochs 100 $io8"
      INIT="tsp_100 raw 33"
      TEST="$tsp_test --nexco_alpha 0.05 --eval_batch_size 1" ;;
    tsp_1000)
      DATASET=pcond_tsp/tsp1000; NGPU=2; ARCH=$tsp_arch
      TRAIN="$tsp_train --batch_size 32 --warmup_steps 50 --num_epochs 50 --fp32_encoder_attention $io8"
      INIT="tsp_500 ema 83"
      TEST="$tsp_test --nexco_alpha 0.05 --eval_batch_size 4" ;;
    cvrp_50)
      DATASET=pcond_cvrp/cvrp50; ZERO_SHOT=zero_shot/cvrp50; NGPU=2; ARCH=$cvrp_arch
      TRAIN="$cvrp_train --batch_size 512 --learning_rate 1e-3 --weight_decay 0.1 --warmup_steps 50 --num_epochs 50 $io12"
      TEST=$cvrp_test ;;
    cvrp_100)
      DATASET=pcond_cvrp/cvrp100; ZERO_SHOT=zero_shot/cvrp100; NGPU=2; ARCH=$cvrp_arch
      TRAIN="$cvrp_train --batch_size 512 --learning_rate 1e-3 --weight_decay 0.1 --warmup_steps 50 --num_epochs 50 $io12"
      INIT="cvrp_50 ema 46"
      TEST=$cvrp_test ;;
    cvrp_200)
      DATASET=pcond_cvrp/cvrp200; NGPU=2; ARCH=$cvrp_arch
      TRAIN="$cvrp_train --batch_size 128 --learning_rate 5e-4 --weight_decay 0.01 --warmup_steps 500 --num_epochs 50 $io12"
      INIT="cvrp_100 ema 48"
      TEST=$cvrp_test ;;
    cvrp_500)
      DATASET=pcond_cvrp/cvrp500; NGPU=4; ARCH=$cvrp_arch
      TRAIN="$cvrp_train --batch_size 64 --learning_rate 3e-5 --weight_decay 0.01 --warmup_steps 250 --num_epochs 50
        --ema_decay 0.999 $io12"
      INIT="cvrp_200 ema 48"
      TEST=$cvrp_test ;;
    mis_200_300)
      DATASET=pcond_mis/rb200_300; ZERO_SHOT=zero_shot/mis_rb200_300; NGPU=1; ARCH=$mis_arch
      TRAIN="$mis_train --batch_size 256 --num_epochs 50 --num_workers 12 --prefetch_factor 2 --shard_prefetch_depth 2"
      TEST="--eval_batch_size 32" ;;
    mis_800_1200)
      DATASET=pcond_mis/rb800_1200; ZERO_SHOT=zero_shot/mis_rb800_1200; NGPU=1; ARCH=$mis_arch
      TRAIN="$mis_train --batch_size 32 --num_epochs 50 --num_workers 12 --prefetch_factor 2 --shard_prefetch_depth 2"
      INIT="mis_200_300 ema 45"
      TEST="--eval_batch_size 8" ;;
    *) die "unknown model '$1' (one of: $MODELS)" ;;
  esac
}
