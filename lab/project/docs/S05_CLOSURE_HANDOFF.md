# Closing S05 and handing the model to S06: CH29 v1.0

**The goal of Part 5:** that the student has a runnable, checkable chain from the model trained from scratch, through SFT, to a comparison of DPO, RLVR and GRPO; not a commercial assistant, and not a claim of learning general reasoning from a small teaching sample.

## 1. The weights' lineage

~~~
CH23 Base (pretrained from random initialization)
  └── CH25 SFT
       ├── CH26 DPO (an independent preference branch)
       └── CH28 Bootstrap (a guided start, gold train only)
            └── CH28 GRPO (the last reinforcement stage)

CH24: the chat template and instruction data   — not a new weight
CH27: the RLVR reward contract and a prior generation — not a new weight
CH29: a read-only evaluation of the five weights — not a new weight
~~~

We do not pass from DPO to Bootstrap; the Base->GRPO comparison measures the change of the whole path, not the bare causal effect of one algorithm. The frozen reference in GRPO is Bootstrap, while DPO's frozen reference is SFT.

| Weight | Path |
|---|---|
| Base | `artifacts/ch23_pretrained.ckpt` |
| SFT | `artifacts/ch25_sft.ckpt` |
| DPO | `artifacts/ch26_dpo.ckpt` |
| Bootstrap | `artifacts/ch28_bootstrap.ckpt` |
| GRPO | `artifacts/ch28_grpo.ckpt` |

The architecture is fixed: Tiny Frozen, decoder-only, two layers and d=64, 4 Q/2 KV, head_dim=16, SwiGLU hidden=192, with RoPE/RMSNorm and the embedding tied to the logits head; 147,776 unique parameters, V=768, context=128. The CH23 file is a training checkpoint, while the later containers are weights-only; we do not promise to revive the optimizer, randomness or schedule state after alignment.

## 2. What each chapter achieved, and what it did not prove

| Chapter | The engineering addition and its result | Limits of the conclusion |
|---|---|---|
| CH24 | A role template and assistant targets, with train/val/test separated at the group level | A right template does not mean a right answer |
| CH25 | Full-weight SFT on 28 train records; 64/64 updates, epoch 16 chosen by val; the assistant's val NLL from 5.936434 to 4.517169 | A likelihood improvement on its own data, but the example 6+5 gave 7; no evidence the arithmetic is right |
| CH26 | DPO with a frozen SFT reference; 48/48 updates, epoch 2 chosen by the lowest val loss (.673491 against .693147 at the start) | In the last epoch val worsened to .932254 although train improved; no claim of better generation or safety alignment |
| CH27 | A strict verifier for the bilingual arithmetic outputs and a fixed prior generation: 480 Base/SFT/DPO attempts, all with zero reward | No relative signal for reinforcement learning in this set. The RLVR generation test was not opened then |
| CH28 Bootstrap | Reference targets from 24 train prompts only; 144/144 updates, train NLL loss 4.122526->0.097561 | This is extra SFT, not an RL achievement; memorization is likely |
| CH28 GRPO | 384 generations for training, 4 rounds, 44/48 real updates and 4 skips for lack of signal; a no-signal control that did not move the weight | train greedy 24/24 and sample 81/96 after Bootstrap and after GRPO alike, val 0 for both; no net improvement from GRPO proven |
| CH29 | Opening the held-out test for a shared, locked comparison protocol, without any update or selection | A teaching result on only 4 bilingual test problems |

Every NLL or DPO loss above belongs to its own target and data, and cannot be turned into a general ranking of alignment algorithms.

## 3. The approved starting point for Part 6

In S06 we work on inference engineering, serving, the KV Cache and quantization on the last complete trained weight, **CH28 GRPO**. This was decided by time in the CH29 setup before the test, whatever the comparative result. We do not rename a losing model as the best one, we do not select from test, and we keep all the other weights and their metrics available.

- The container: `artifacts/ch28_grpo.ckpt`.
- The file's SHA-256: `b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5`.
- The tensors' SHA-256: `a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5`.
- The direct parent: Bootstrap, with the tensor fingerprint `a5440679610b038e4e7967167e84b60381a8d9af7c04fae719b9610231e448a7`.
- The earlier training setup: `configs/training/ch28.json` and the report `artifacts/ch28_report.json`. The expected GRPOBinding link is taken from the trusted setup/report, not from the container being checked. Loading uses `src/arabic_llm/grpo_checkpoint.py`. No new checkpoint in CH29.

The tokenizer `artifacts/tokenizer_ch02.json`, the template `artifacts/ch24_chat_template.json` and the inherited files stay. We do not change the tokenizer, the architecture or the CH29 test data while improving inference, and we test a matching output reward within the numeric precision approved for each technique.

## 4. The actual CH29 closing results

The test gate passed five models, with 800/800 historical train/val records matching (with the operation and operand fields completed from the data contract where they were missing in the CH28 record; no generated number was changed). Then 200 new test attempts were run with the pinned setup, a total of 1,000 real generations and 0 updates.

| Weight | train greedy | train sample | observed train pass@4 | val greedy | val sample | test greedy | test sample | observed test pass@4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0/24 | 0/96 | 0/24 | 0/8 | 0/32 | 0/8 | 0/32 | 0/8 |
| SFT | 0/24 | 0/96 | 0/24 | 0/8 | 0/32 | 0/8 | 0/32 | 0/8 |
| DPO | 0/24 | 0/96 | 0/24 | 0/8 | 0/32 | 0/8 | 0/32 | 0/8 |
| Bootstrap | 24/24 | 81/96 | 24/24 | 0/8 | 0/32 | 0/8 | 0/32 | 0/8 |
| GRPO | 24/24 | 81/96 | 24/24 | 0/8 | 0/32 | 0/8 | 0/32 | 0/8 |

None of the five models got a right answer in 200 test generations. Still, the failure reasons show a change in behavior: in sampled test, Bootstrap and GRPO each had 28/32 numeric answers in the right form but with the wrong value, 4/32 malformed and zero cut-offs; Base had 18/32 cut-offs and 14/32 malformed. Learning the form of the answer is not learning arithmetic.

In the paired Bootstrap->GRPO comparison on sampled train: 80 right in both, 14 wrong in both, one attempt improved and another regressed, a net difference of 0. Raw IDs matched in 92/96; the descriptive percentile range from resampling groups was [-0.03125, +0.03125]. On sampled test: 32/32 wrong in both, raw IDs matched in 29/32, a net difference of 0. The interval [0,0] reflects the current measurement, not proof of equivalence or of the impossibility of future generalization. No extra GRPO improvement over Bootstrap was proven, nor generalization for any model in this small experiment.

**Verdict:** the execution, engineering and audit path succeeded; the criterion of arithmetic answers on the heldout did not. A PASS gate means the measurement is right and repeatable, not that the model succeeded in knowledge.

## 5. Evidence and reproduction

- `configs/evaluation/ch29.json`: a setup locked before the test.
- `artifacts/ch29_report.json`: the results, the fingerprints and the paired comparison.
- `artifacts/ch29_rollouts.jsonl`: 1,000 real generation records from the raw IDs.
- `artifacts/ch29_summary.csv`: the unified descriptive metrics.
- `artifacts/ch29_independent_audit.json`: an independent, stdlib-only audit of 5 weight payloads, 40 prompts and 1,000 records (200 of them test), 45 verifier fixtures, and all the paired indicators; a data check, not an independent forward for every record.
- `artifacts/ch29_generation_oracle.json`: 20/20 matching transcripts in the sample fixed in advance, with 63 independent forwards and BOS/PAD at zero probability; it does not redo all the generations.
- `logs/ch29_replay.log`: an exact match in 3/3 artifacts (report, generations and summary) after rerunning.

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2
python scripts/reproduce_ch29.py
python scripts/audit_ch29.py
python scripts/verify_ch29_generation.py
python -m unittest discover -s tests -v
~~~

The reference environment is CPU FP32 and PyTorch 2.5.1; no GPU training or measurement was done here. The CH27 RLVR test is now used up; a new set, independent at the problem level, must be frozen before tuning the algorithm, the tokenizer or the model and evaluating generalization again. We do not use the current test outputs as training data or to prefer one version over another.
