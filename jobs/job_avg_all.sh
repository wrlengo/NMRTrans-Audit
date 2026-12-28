#!/bin/bash
#SBATCH --gpus=1
#SBATCH --job-name=nmr_avg
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_avg_%j.log
#SBATCH --error=/home/bingxing2/home/scx9kyg/NMR/logs/nmr_avg_%j.err
module load compilers/cuda/12.1 2>/dev/null
export LD_LIBRARY_PATH=/home/bingxing2/apps/compilers/cuda/cuda12.2_cudnn8/targets/sbsa-linux/lib:${LD_LIBRARY_PATH}
cd /home/bingxing2/home/scx9kyg/NMR/code/NMRTrans || exit 1
P=/home/bingxing2/home/scx9kyg/NMR/venv/bin/python
BASE=checkpoints/c_h_formula_off_base_cont/ar-epoch=119-step=step=19920-valacc=val_seq_acc=0.4360.ckpt
LASTBASE=checkpoints/c_h_formula_off_base_cont/last.ckpt
BCC=checkpoints/new_base_cont_cont/ar-epoch=99-step=step=16600-valacc=val_seq_acc=0.4223.ckpt
VIA=checkpoints/new_via_shift/ar-epoch=39-step=step=6640-valacc=val_seq_acc=0.4305.ckpt
VIAL=checkpoints/new_via_shift/last.ckpt
BIAS=checkpoints/new_bias_shift/ar-epoch=19-step=step=3320-valacc=val_seq_acc=0.4230.ckpt
BIASL=checkpoints/new_bias_shift/last.ckpt
$P src/avg_ckpts.py --ckpts "$BASE" "$LASTBASE" --out checkpoints/avg_base_e119_e139/avg.ckpt
$P src/avg_ckpts.py --ckpts "$BASE" "$BCC" --out checkpoints/avg_base_e119_bcc_e99/avg.ckpt
$P src/avg_ckpts.py --ckpts "$VIA" "$VIAL" --out checkpoints/avg_via_e39_e99/avg.ckpt
$P src/avg_ckpts.py --ckpts "$BIAS" "$BIASL" --out checkpoints/avg_bias_e19_e99/avg.ckpt
echo AVG_ALL_DONE
