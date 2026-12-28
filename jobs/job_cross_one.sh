#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --job-name=nmr_cross
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_cross_%j.log
#SBATCH --error=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_cross_%j.err
module load compilers/cuda/12.1 2>/dev/null
export LD_LIBRARY_PATH=/home/bingxing2/apps/compilers/cuda/cuda12.2_cudnn8/targets/sbsa-linux/lib:${LD_LIBRARY_PATH}
cd /home/bingxing2/home/scx9kyg/NMR/code/NMRTrans || exit 1
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
P=/home/bingxing2/home/scx9kyg/NMR/venv/bin/python
NAME=$1; CFG=$2; CKPT=$3; UNION=$4; OUT=$5
if [ -s "$OUT" ]; then echo "SKIP $NAME"; exit 0; fi
echo "START $NAME $(date)"
start=$(date +%s)
$P src/beam_cross_score.py --config_path "$CFG" --ckpt_path "$CKPT" --union_json "$UNION" --out "$OUT" --batch_size 64 --threads 8
rc=$?; dur=$(( $(date +%s) - start )); echo "END $NAME rc=$rc dur=${dur}s $(date)"
