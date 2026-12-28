#!/bin/bash
#SBATCH --gpus=1
#SBATCH --job-name=nmr_beam10
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_beam10_%j.log
#SBATCH --error=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_beam10_%j.err
module load compilers/cuda/12.1 2>/dev/null
export LD_LIBRARY_PATH=/home/bingxing2/apps/compilers/cuda/cuda12.2_cudnn8/targets/sbsa-linux/lib:${LD_LIBRARY_PATH}
cd /home/bingxing2/home/scx9kyg/NMR/code/NMRTrans || exit 1
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
P=/home/bingxing2/home/scx9kyg/NMR/venv/bin/python
NAME=$1; CFG=$2; CKPT=$3; OUT=$4
if [ -s "$OUT/beam_candidates.json" ]; then echo "SKIP $NAME"; exit 0; fi
echo "START $NAME $(date)"
start=$(date +%s)
$P src/eval_beam_candidates.py --config_path "$CFG" --ckpt_path "$CKPT" --features c_nmr,h_nmr,formula --test_file cache/test.pkl.lz4 --output_dir "$OUT" --beam_size 10 --batch_size 32 --threads 8
rc=$?; dur=$(( $(date +%s) - start )); echo "END $NAME rc=$rc dur=${dur}s $(date)"
