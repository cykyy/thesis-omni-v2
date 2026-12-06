# Re-run report: thesis training repeated with four seeds (December 2026)

**Date of runs:** 5 December 2026
**Code:** [`cykyy/omnilingual-asr`, branch `rayth1`](https://github.com/cykyy/omnilingual-asr/tree/rayth1), script [`scripts/rerun/rerun.sh`](https://github.com/cykyy/omnilingual-asr/blob/rayth1/scripts/rerun/rerun.sh)

## Summary

- The thesis result **reproduces within about half a point**. Four new training runs with the thesis settings reached a test
  WER of **73.44 ± 0.13%** (UER 35.56 ± 0.03%), against 72.97% (UER 35.44%) for the thesis model.
- The thesis model is about **half a point better than a typical run** (0.47 points). Even the
  same seed as the thesis (seed 2) gave 73.46%, because of run-to-run variation (data order, GPU arithmetic and hardware all differ between runs).
- Re-evaluating the **released Hugging Face model** on the full test set gives **72.97%** again,
  and the zero-shot base model gives 97.95% (thesis: 97.93%). The evaluation setup matches.
- Training takes about **6.7 hours on an NVIDIA L4**, close to the thesis's ~6.4 hours, and
  10,000 steps cover **13.6 epochs**.

## Why we re-ran it

The original training server is no longer available, so some details could not be checked: the
training time and the checkpoint hash. A result is also more convincing when it holds across more
than one training run. Repeating the training answers both.

## Setup

| Item | Value |
|---|---|
| Where | AWS SageMaker training jobs, region us-east-1, one GPU per job |
| GPUs | NVIDIA L4 (24 GB), A10G (24 GB), L40S (48 GB); driver 595.112.07 |
| Software | Python 3.12.10, fairseq2 0.6, PyTorch 2.8.0 (CUDA 12.8 build), NumPy 1.26.4, pyarrow 20.0.0, omnilingual-asr 0.2.0 |
| Code | Fork commit `6157bc4`, plus two small script fixes applied inside the job; these and a third fix were committed afterwards as `241dffb` (see below) |
| Data | RegSpeech12 from Kaggle, prepared by the script: 17,049 train, 2,132 valid, 2,132 test clips |
| Training config | `workflows/recipes/wav2vec2/asr/configs/regspeech12-80hr.yaml`, **unchanged** from the thesis |
| Seeds | 2 (the thesis seed), 3, 4, 5, set through `common.seed` and `dataset.asr_task_config.seed` |
| Evaluation | Test split, 2,132 clips, greedy CTC decoding, strict scoring (same as the thesis) |

Only the seed differs between runs. Batch size, gradient accumulation, learning rate and the
number of steps are the thesis values, whatever the GPU.

## Setup checks

Run on an NVIDIA L4 before training, to confirm the environment scores models the same way as in
the thesis.

| Model | Thesis WER | Re-run WER | Thesis UER | Re-run UER |
|---|---:|---:|---:|---:|
| `omniASR_CTC_300M_v2`, zero-shot | 97.93% | 97.95% | 81.74% | 81.74% |
| Released model ([`cykyy/bn-regional-asr-300m`](https://huggingface.co/cykyy/bn-regional-asr-300m)) | 72.97% | 72.97% | 35.44% | 35.46% |

Differences of 0.02 points are likely due to small numerical differences between machines running the same weights.

## Training results

All runs: 10,000 steps, 13.6 epochs (231,881–231,916 clips seen), peak active GPU memory 9.3 GiB
(peak reserved up to 15.4 GiB).

| Seed | GPU | Test WER | Test UER | Test CTC loss | Training time |
|---|---|---:|---:|---:|---:|
| 2 (thesis seed) | NVIDIA L4 | 73.46% | 35.55% | 393.44 | 6 h 43 min |
| 3 | NVIDIA L4 | 73.25% | 35.59% | 394.22 | 6 h 42 min |
| 4 | NVIDIA A10G | 73.51% | 35.59% | 392.02 | 5 h 38 min |
| 5 | NVIDIA L40S | 73.54% | 35.52% | 395.58 | 2 h 21 min |
| **Mean ± SD** | | **73.44 ± 0.13%** | **35.56 ± 0.03%** | **393.82** | |
| Thesis model | 16 GB GPU | 72.97% | 35.44% | 393.83 | ~6.4 h |

Checkpoint SHA-256 (`checkpoints/step_10000/model/pp_00/tp_00/sdp_00.pt`):

| Seed | SHA-256 |
|---|---|
| 2 | `5e0728dd8ab3965698e57dad3b3a74f78bfaabe23849169647d29a14a9f93aa9` |
| 3 | `9d73f44af04daa805d5ce7d9416bccc5d809cf2f2b16438b3bae0bb0759b77d3` |
| 4 | `11b657ef3fa3d558b38b4efb2f26ebe1b779a45855077d0da76ad14023249bd1` |
| 5 | `9c6388868de520029ff55f73bfac27bd996f25126632fe9837d8ae107cc6dde6` |

### Validation WER during training

Measured on the validation split every 1,000 steps.

| Step | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---:|---:|---:|---:|---:|
| 1,000 | 83.74 | 84.82 | 83.83 | 83.11 |
| 2,000 | 82.58 | 81.49 | 80.61 | 81.72 |
| 3,000 | 79.65 | 79.06 | 79.50 | 80.98 |
| 4,000 | 78.38 | 79.97 | 80.59 | 78.75 |
| 5,000 | 78.52 | 77.86 | 79.53 | 77.98 |
| 6,000 | 75.70 | 75.39 | 76.64 | 77.19 |
| 7,000 | 75.20 | 75.15 | 74.91 | 74.60 |
| 8,000 | 74.25 | 74.99 | 75.12 | 74.29 |
| 9,000 | 74.10 | 73.98 | 74.24 | 74.14 |
| 10,000 | 74.13 | 74.08 | 74.38 | 74.05 |

All four runs follow a similar path and flatten out after about 9,000 steps, so 10,000 steps is
close to where this schedule stops improving. Whether training longer with a different schedule
would help is not tested here.

## What this means

1. **The result reproduces within about half a point.** Fine-tuning moves the model from about
   98% to about 73.4% WER every time, on three different GPU types. The thesis model's 72.97% is
   below all four re-runs (73.25–73.54%).
2. **Run-to-run spread is small:** 0.29 points between the best and worst run (SD 0.13). A
   difference smaller than about half a point between two single runs should not be read as a
   real improvement.
3. **The thesis model scored better than any re-run.** This may be a favourable run, or partly
   due to differences between the thesis machine and these machines; four runs cannot separate
   the two. For the paper we suggest reporting both:
   the released model scores 72.97%, and four independent re-runs give 73.44 ± 0.13%.
4. **Character error is also slightly higher in the re-runs** (35.56% vs 35.44%), so the gap
   shows in both words and characters.

## Problems found and fixed

Running the published script end to end on a fresh machine surfaced three script bugs. All are
fixed in the repositories.

| Problem | Effect | Fix |
|---|---|---|
| `rerun.sh` checked KenLM with `lmplz --help`, which exits with an error code | The setup step failed | Check that the KenLM binaries exist (fork `241dffb`) |
| `rerun.sh` put the seed overrides after `--config-file`; `--config` takes several values and swallowed the output folder | Any seed other than 2 failed to start | Overrides now come first (fork `241dffb`) |
| `calculate_epochs.py` crashed printing the summary when no training manifest was given | The last step failed in every training job (fixed only after the runs), so AWS marked them "Failed", after all results were saved | Prints "unknown" instead; `rerun.sh` now passes the manifest (fork `241dffb`, this repo `5567574`) |

Problems specific to the AWS environment were handled in the job's start-up script and do not
affect the repositories: the machine's `/tmp` was not writable for `apt`, and the container's
PyTorch was the CUDA 12.9 build, which fairseq2 0.6 does not accept (replaced with the CUDA 12.8
build).

## Cost

About **US$33** of AWS credits, at SageMaker on-demand training prices in us-east-1:

| Job | Instance | Billed hours | Approx. cost |
|---|---|---:|---:|
| Setup checks | ml.g6.xlarge (L4) | 0.24 | $0.27 |
| Seed 2 | ml.g6.xlarge (L4) | 6.93 | $7.81 |
| Seed 3 | ml.g6.2xlarge (L4) | 6.89 | $8.42 |
| Seed 4 | ml.g5.2xlarge (A10G) | 5.86 | $8.87 |
| Seed 5 | ml.g6e.xlarge (L40S) | 2.54 | $6.63 |
| Failed attempts while fixing the problems above | | 0.87 | $1.32 |
| **Total** | | | **≈ $33** |

## Where the outputs are

- **Results summary:** in the fork's [`scripts/rerun/README.md`](https://github.com/cykyy/omnilingual-asr/blob/rayth1/scripts/rerun/README.md#results-of-the-december-2026-re-run),
  and on the [Hugging Face model card](https://huggingface.co/cykyy/bn-regional-asr-300m).
- **Logs, metrics and transcripts** of all runs are kept privately by the team (about 18 MB).
  Ask Rayhan for a copy.
- **The four re-run checkpoints were not kept.** They were deleted after evaluation; their test
  scores and SHA-256 hashes are recorded above. The released thesis model remains on
  [Hugging Face](https://huggingface.co/cykyy/bn-regional-asr-300m).

## Not covered by this re-run

- n-gram language model decoding (the script's `lm` step was not run).
- Per-dialect confidence intervals.
- Comparison with other public models.
