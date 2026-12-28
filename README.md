# NMRTrans-Audit

Reproducible audit protocol and complementary ensemble value of peak-coupling attention
in NMR structure elucidation.

This repository contains the audit code, configurations, cluster job scripts, and derived
metrics for the paper:

> **A Reproducible Audit Protocol and Complementary Ensemble Value of Peak-Coupling Attention in NMR Structure Elucidation**

- Paper PDF (GitHub): [`paper/Audit_Protocol_Peak_Coupling_NMR.pdf`](paper/Audit_Protocol_Peak_Coupling_NMR.pdf)
- Paper PDF (Hugging Face): <https://huggingface.co/wrlengo/NMRTrans-Audit/blob/main/paper/Audit_Protocol_Peak_Coupling_NMR.pdf>
- Model checkpoints: <https://huggingface.co/wrlengo/NMRTrans-Audit>
- Base backbone: <https://github.com/little1d/NMRTrans> (MIT License; see `LICENSE`)
- Dataset: <https://huggingface.co/datasets/little1d/NMRTrans-Data>

The files in `src/` are the modified/audit version used in the paper, including the
corrected padding-mask semantics, VIA coupling block, beam candidate generation,
cross-model scoring, and hierarchical reranking.

## Repository layout

```text
paper/                       paper PDF (Audit_Protocol_Peak_Coupling_NMR.pdf)
src/                         modified NMRTrans source + audit scripts
configs/                     experiment YAML configurations
jobs/                        Slurm job scripts used on the cluster
logs/                        logs for beam=10 generation, cross-scoring, and averaging
results/beam_rerank/         final beam rerank metrics (cross-scored and beam-score variants)
results/beam10_summaries/    per-model beam=10 summary metrics
figs/attn_sample.json        attention-audit sample used for Table 1 inset
```

## Dataset

The experiments use the structure-annotated NMR corpus released with NMRTrans
(NMRSpec; data release `SA-MolNMR-SI-240K` / `little1d/NMRTrans-Data`,
<https://huggingface.co/datasets/little1d/NMRTrans-Data>), with official splits of
169,863 training, 21,279 validation and 21,298 test molecules. Each example contains a
canonical SMILES, molecular formula, 1H NMR peak list and 13C NMR chemical shifts. A
custom regex SMILES tokenizer yields a 73-token vocabulary; the training unknown-token
rate is 0.18%. All runs use the corrected mask (`MASK_PADDING=true`).

Checkpoints for the released legacy model, the repaired softmax control, the three
ensemble members, and the best warm-start VIA model are hosted at
<https://huggingface.co/wrlengo/NMRTrans-Audit>.

## Main results

Full test split, 21,298 molecules. Three averaged members:

- `avgbase1`: average of `base-cont` checkpoints (config `configs/exp_c_h_formula_off_base_cont.yaml`)
- `avgbcc`: average of `base-cont` and `base_cont_cont` checkpoints (same config)
- `avgvia`: average of VIA checkpoints (config `configs/new_via_shift.yaml`)

Beam candidate generation uses `num_beams=10`, `num_return_sequences=10`, no sampling.
Each member's top-10 candidates are RDKit-canonicalised and deduplicated; the three-model
pool contains 18.95 unique candidates on average (union oracle 68.30%).

Final cross-scored beam reranking (teacher-forced mean logprob, valid-filtered):

| Rule | Top-1 | Top-3 | Top-5 | Top-10 | Token | Tanimoto | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| score-rank (V) | **46.16** | 58.36 | 62.27 | 66.73 | 73.29 | 0.7653 | 94.90 |
| confidence (V) | **46.32** | 59.19 | 63.14 | 66.93 | 73.57 | 0.7683 | 94.69 |
| fixed-priority (V) | 45.45 | 58.47 | 62.42 | 66.13 | 72.91 | 0.7619 | 94.61 |
| loglik-sum (V) | 43.77 | 51.03 | 55.32 | 63.86 | 71.34 | 0.7417 | 94.90 |

`loglik-sum` is an equal-weight negative control and underperforms. Beam LOO under
score-rank (V): `avgbase1+avgbcc` 45.78, `avgbase1+avgvia` 45.91, `avgbcc+avgvia` 46.04,
three models 46.16. Removing `avgvia` costs +0.38 points Top-1; three models improve over
the best two-model subset by +0.12.

The greedy score-rank (V) result is 46.09; beam score-rank is 46.16 (+0.07). Beam reranking
therefore mainly adds ranked Top-3/5/10 coverage, while score-based reranking accounts for
most of the Top-1 gain. Full per-rule and leave-one-out metrics are in
`results/beam_rerank/beam_rerank_metrics_cross.json`.

## Reproducing beam reranking

The commands below assume a checkout of the modified NMRTrans code at `NMRTrans/`
(this repository's `src/` can be overlaid on the base checkout). The original jobs ran
on an aarch64 Slurm cluster with one GPU per job.

### 1. Build the three averaged checkpoints

```bash
python src/avg_ckpts.py \
  --ckpts checkpoints/c_h_formula_off_base_cont/ar-epoch=119-step=step=19920-valacc=val_seq_acc=0.4360.ckpt \
          checkpoints/c_h_formula_off_base_cont/last.ckpt \
  --out checkpoints/avg_base_e119_e139/avg.ckpt

python src/avg_ckpts.py \
  --ckpts checkpoints/c_h_formula_off_base_cont/ar-epoch=119-step=step=19920-valacc=val_seq_acc=0.4360.ckpt \
          checkpoints/new_base_cont_cont/ar-epoch=99-step=step=16600-valacc=val_seq_acc=0.4223.ckpt \
  --out checkpoints/avg_base_e119_bcc_e99/avg.ckpt

python src/avg_ckpts.py \
  --ckpts checkpoints/new_via_shift/ar-epoch=39-step=step=6640-valacc=val_seq_acc=0.4305.ckpt \
          checkpoints/new_via_shift/last.ckpt \
  --out checkpoints/avg_via_e39_e99/avg.ckpt
```

### 2. Generate beam=10 candidates for each member

```bash
python src/eval_beam_candidates.py \
  --config_path configs/exp_c_h_formula_off_base_cont.yaml \
  --ckpt_path checkpoints/avg_base_e119_e139/avg.ckpt \
  --features c_nmr,h_nmr,formula --test_file cache/test.pkl.lz4 \
  --output_dir results/beam10_avgbase1 --beam_size 10 --batch_size 32 --threads 8

python src/eval_beam_candidates.py \
  --config_path configs/exp_c_h_formula_off_base_cont.yaml \
  --ckpt_path checkpoints/avg_base_e119_bcc_e99/avg.ckpt \
  --features c_nmr,h_nmr,formula --test_file cache/test.pkl.lz4 \
  --output_dir results/beam10_avgbcc --beam_size 10 --batch_size 32 --threads 8

python src/eval_beam_candidates.py \
  --config_path configs/new_via_shift.yaml \
  --ckpt_path checkpoints/avg_via_e39_e99/avg.ckpt \
  --features c_nmr,h_nmr,formula --test_file cache/test.pkl.lz4 \
  --output_dir results/beam10_avgvia --beam_size 10 --batch_size 32 --threads 8
```

On Slurm, the same commands are wrapped by `jobs/job_beam10_one.sh`:

```bash
sbatch jobs/job_beam10_one.sh avgbase1 configs/exp_c_h_formula_off_base_cont.yaml \
  checkpoints/avg_base_e119_e139/avg.ckpt results/beam10_avgbase1
# similarly for avgbcc and avgvia
```

### 3. Build the candidate union

```bash
python src/build_beam_union.py \
  --members avgbase1=results/beam10_avgbase1/beam_candidates.json \
            avgbcc=results/beam10_avgbcc/beam_candidates.json \
            avgvia=results/beam10_avgvia/beam_candidates.json \
  --out results/beam_rerank/beam_union.json
```

### 4. Cross-score all pooled candidates under each member

```bash
python src/beam_cross_score.py \
  --config_path configs/exp_c_h_formula_off_base_cont.yaml \
  --ckpt_path checkpoints/avg_base_e119_e139/avg.ckpt \
  --union_json results/beam_rerank/beam_union.json \
  --out results/beam_rerank/cross_avgbase1.json --batch_size 64 --threads 8

python src/beam_cross_score.py \
  --config_path configs/exp_c_h_formula_off_base_cont.yaml \
  --ckpt_path checkpoints/avg_base_e119_bcc_e99/avg.ckpt \
  --union_json results/beam_rerank/beam_union.json \
  --out results/beam_rerank/cross_avgbcc.json --batch_size 64 --threads 8

python src/beam_cross_score.py \
  --config_path configs/new_via_shift.yaml \
  --ckpt_path checkpoints/avg_via_e39_e99/avg.ckpt \
  --union_json results/beam_rerank/beam_union.json \
  --out results/beam_rerank/cross_avgvia.json --batch_size 64 --threads 8
```

On Slurm, use `jobs/job_cross_one.sh`.

### 5. Rerank, compute metrics, and run leave-one-out

```bash
python src/eval_beam_rerank.py \
  --config_path configs/exp_c_h_formula_off_base_cont.yaml \
  --members avgbase1=results/beam10_avgbase1/beam_candidates.json \
            avgbcc=results/beam10_avgbcc/beam_candidates.json \
            avgvia=results/beam10_avgvia/beam_candidates.json \
  --cross avgbase1=results/beam_rerank/cross_avgbase1.json \
          avgbcc=results/beam_rerank/cross_avgbcc.json \
          avgvia=results/beam_rerank/cross_avgvia.json \
  --output_dir results/beam_rerank/cross_rerank2
```

Output: `results/beam_rerank/cross_rerank2/beam_rerank_metrics.json`.
The script reports all four ranking rules (fixed-priority vote, confidence vote,
score-rank, log-likelihood sum) under majority (`M`) and valid-filtered (`V`) modes, plus
all leave-one-out subsets.

## Notes

- `M` = majority over all candidates (invalid candidates retained); `V` = valid-filtered
  (invalid candidates removed per member before voting).
- Candidate logprob is the teacher-forced mean logprob under each member; the cross-score
  files score every candidate in the union under every member.
- The beam reranking results are post-hoc, single-seed exploratory analyses. The paper's
  primary pre-registered result remains the fixed-priority greedy vote.
- Full beam candidate JSON files (~40 MB per member), the union (~83 MB), and cross-score
  files (~28 MB per member) are not stored in the git history; they can be regenerated
  with the commands above. The derived metrics and summaries are included.
