#!/bin/bash
#SBATCH --gpus=1
#SBATCH --job-name=nmr_logprob
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_logprob_%j.log
#SBATCH --error=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_logprob_%j.err
module load compilers/cuda/12.1 2>/dev/null
export LD_LIBRARY_PATH=/home/bingxing2/apps/compilers/cuda/cuda12.2_cudnn8/targets/sbsa-linux/lib:${LD_LIBRARY_PATH}
cd /home/bingxing2/home/scx9kyg/NMR/code/NMRTrans || exit 1
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
P=/home/bingxing2/home/scx9kyg/NMR/venv/bin/python
CFG_BASE=configs/exp_c_h_formula_off_base_cont.yaml
CFG_VIA=configs/new_via_shift.yaml
run_one () {
  NAME=$1; CFG=$2; CKPT=$3; PRED=$4
  OUT=results/logprob_${NAME}.json
  if [ -s "$OUT" ]; then echo "SKIP $NAME ($OUT exists)"; return; fi
  echo "=== START $NAME cfg=$CFG $(date) ==="
  start=$(date +%s)
  $P src/compute_member_logprobs.py --config_path "$CFG" --ckpt_path "$CKPT" --pred_json "$PRED" --out "$OUT" --batch_size 64 --threads 8 --device cuda
  rc=$?; dur=$(( $(date +%s) - start )); echo "=== END $NAME rc=$rc dur=${dur}s ==="
}
run_one avgbase1 $CFG_BASE checkpoints/avg_base_e119_e139/avg.ckpt results/full_avgbase1_merged/eval_tool_per_sample.json
run_one avgbcc $CFG_BASE checkpoints/avg_base_e119_bcc_e99/avg.ckpt results/full_avgbcc_merged/eval_tool_per_sample.json
run_one avgvia $CFG_VIA checkpoints/avg_via_e39_e99/avg.ckpt results/full_avgvia_merged/eval_tool_per_sample.json
echo "ALL_DONE $(date)"
