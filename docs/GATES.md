# M3 accuracy check: pre-registration

Status: registered 2026-12-24, before any device run of this port, before any bf16 or device output on any split,
and before any model output on the gate split. This file and the constants in `code/tt_mimicnow/gate.py`,
`code/tt_mimicnow/synth.py` (SYN-v1) and `code/tt_mimicnow/model.py` (`STANDIN_SEED`, `standin_world_model`) are
fixed; `code/tt_mimicnow/tests/test_gate.py` checks the code against this file. The first complete run of each
section is its result, PASS or FAIL. A rerun is allowed only after an infrastructure fault (card hang, process
killed for memory), and the faulted run is kept in the evidence. A change before the first output of a section
exists is an amendment at the end of this file, dated, with its reason. Any later change of a scored setting needs a
new pre-registration with a fresh held-out sample.

The rule is the project's v2 rule (`ports/GATES_V2_PREREG.md`): the device may be at most 1.5 times as far from the
fp32 CPU output as a bf16 CPU run is, plus a floor. Speed is reported, not gated.

What was seen before this file was written (disclosed): the policy's outputs in fp32 on the SYN-v1 `dev` split
(mean absolute action 0.24, mean absolute residual over the prior 0.18); the host tests, which show this port's host
code bit-identical to upstream's in fp32 on random inputs and on a 6-clip `dev` library (rotations, kinematics against
MuJoCo, policy with the released weights, stand-in world model, the screening loop with upstream's bf16 network copy);
the policy's fp32 CPU time on the Mac (not a result); a smoke run of `code/scripts/refs.py` on the first 64 `dev`
inputs, which wrote fp32 and bf16 files whose metrics were not computed. No device output and no gate-split model
output existed.

## 1. Inputs
- Upstream code: `wangyenjen/MimicNow` at `5b88138e0ceebb16f29b692da0d216090c216c86` (`upstream.lock.json`).
- Policy: `checkpoints/mimicnow_seed0.pt`, sha256 `1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069`,
  read with `torch.load(weights_only=True)`; its state dict must match `arch.policy_state_shapes()`. Seeds 1 to 9 are
  not gated.
- World model, two sources, each with its own rows:
  - **WM-STANDIN-v1**, for kernel numerics only: `model.standin_world_model` with `STANDIN_SEED = 20261224`:
    `torch.manual_seed(20261224)`, upstream's `WorldModel()` (PyTorch's default Linear and LayerNorm init, last
    layer zeroed by the constructor), then `net[-1].reset_parameters()` from the same generator; `in_norm` mean and
    biased variance from the calibration inputs of section 2; `out_norm` and `inc_norm` mean 0, variance 1. It is not a
    trained model. Its rows say nothing about MimicNow's world model and are never reported as such.
  - **W\***, a trained world model of this architecture: none exists today (the release has no world-model weights,
    `docs/ARCHITECTURE.md` section 1). Before the first device output of sections 4.3 to 4.5, a dated amendment
    names W\*: its sha256, where it comes from (the authors, or a fit by this port) and, for a fit by this port, its
    training data, which must not contain any SYN-v1 `gate` clip. Until then these rows are recorded `NO-DATA`
    (`not_computable`: "no trained world-model weights") and count as NO-DATA, never as PASS.
- Motions: **SYN-v1** (`code/tt_mimicnow/synth.py` at the commit of this file), made from the G1 model alone. BONES-SEED
  is not used (gated, not downloaded).

## 2. Samples
- **Gate split:** SYN-v1 `gate`: 8 families (`stand, arms, waist, squat, squat_arms, sway, turn, reach`) x 8 clips x
  400 frames (8 s at 50 Hz), clip `k` of family `j` drawn from `numpy.random.default_rng([2, j, k])`. The `dev`
  split (seed 1) is for development and calibration and is never gated.
- **Per-call inputs** (sections 4.1 to 4.3): `synth.gate_frames`: in every gate clip, frame 9 and every 8th frame
  after it, up to the clip's second-to-last frame: 49 per clip, 3,136 in all. `synth.reference_inputs` builds each
  input with the robot on the reference: history entry for frame `r` = observation of the reference state at `r`
  (joints clamped to their limits), previous action = the reference prior's action at `r`, the evaluator's context
  (friction 1, no offsets); goal = the reference's next 10 frames.
- **World-model inputs** (4.2, 4.3): state = the reference state at the input's frame (joints clamped), action = the
  `ref_fp32` policy action on the same input (one tensor, fed unchanged to all three world-model runs), the
  evaluator's normalized context.
- **Calibration** (WM-STANDIN-v1's `in_norm` only): the same construction on all 3,136 `dev` inputs, actions from the
  fp32 policy, computed with the references.
- **Rollout starts** (4.4): gate inputs 0, 4, 8, ... (every 4th, 784 starts), `K = 32` imagined steps each.
- **Screen** (4.5): all 64 gate clips in one `screen.screen_clips` call, width 64, `segment = 0`, body error on.

## 3. Runs
| run | policy | world-model network | everything else |
|---|---|---|---|
| `ref_fp32` | upstream `Policy`, fp32 | upstream network, fp32 | fp32 host code |
| `ref_bf16` | upstream `Policy` after `.to(torch.bfloat16)`, its floating-point inputs cast to bf16, output cast to fp32 | upstream's own screen precision: a bf16 copy of the network, input cast to bf16, output to fp32, normalizers fp32 (wm_screen.py:51-66) | fp32 host code |
| `device` | this port on the WAVEFIVE p150a, profile below | this port on the p150a, profile below | fp32 host code |

"fp32 host code" is the same in all runs: observation, goal, normalized context, the world model's input and output
normalizers, drift and integration, rotation math, kinematics, termination margin and the screen schedule
(`code/tt_mimicnow/{mdp,motion,model,screen}.py`, identical to upstream's in the host tests). The CPU runs use the
canonical v2 environment (`refmanifest.CANONICAL_ENV`: `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2,STRICT`,
`ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch 2.11.0+cpu of the WAVEFIVE tt-metal Python environment) and write
`reference_manifest.v2.json`. Upstream modules are imported through `code/tt_mimicnow/upstream.py` (inert stand-ins
for Isaac Lab, which none of these code paths call). The reference policy runs all 3,136 inputs in one call.

Device profiles (both are run and gated; `accurate` is the default, and the result of `fast` cannot make it the
default without a fresh sample):
- `accurate`: weights bf16; matmuls HiFi4 with fp32 accumulation; activations fp32 between layers; LayerNorm, SiLU,
  ELU and tanh in fp32; input normalizers, the mirror average and the action prior on the host in fp32.
- `fast`: weights bf16; matmuls HiFi2 with fp32 accumulation; activations bf16 between layers; LayerNorm with fp32
  accumulation; the same host parts in fp32.

Policy batching on the device, each gated: `b1` (one input per call, as the closed-loop demo calls it) and `wide`
(all 3,136 inputs in one call).

## 4. Metrics and rows
Distances follow the v2 types; `e_ref` is `ref_bf16`'s value, `d_dev` the device's; each row passes iff
`d_dev <= 1.5 * e_ref + floor`. "Per input" values are aggregated over the inputs of the section; p95 is numpy's
linear percentile. NRMSE is `rms(x - r) / std(r)`; PCC is Pearson's correlation; both in float64.

**4.1 Policy (released seed-0 weights), per profile and batching mode**
| row | definition | type | floor |
|---|---|---|---|
| `policy_action_nrmse` | NRMSE of all 3,136 x 29 actions | relative_error | 2e-3 |
| `policy_action_nrmse_p95` | p95 over inputs of the per-input NRMSE (29 actions) | relative_error | 2e-3 |
| `policy_action_pcc_min` | minimum over inputs of the per-input PCC, distance 1 - pcc | similarity | 1e-5 |
| `policy_target_p95_deg` | p95 over inputs of the largest joint-target difference, abs(alpha * (a - a_ref)) in degrees | abs_deg | 0.1 |

**4.2 World model WM-STANDIN-v1, one step, per profile.** `y` = the network's 70 outputs before denormalization.
| row | definition | type | floor |
|---|---|---|---|
| `wm1_standin_y_nrmse` | NRMSE of all 3,136 x 70 outputs | relative_error | 2e-3 |
| `wm1_standin_y_nrmse_p95` | p95 over inputs of the per-input NRMSE | relative_error | 2e-3 |
| `wm1_standin_y_pcc` | PCC of all outputs, distance 1 - pcc | similarity | 1e-5 |

**4.3 World model W\*, one step, per profile** (NO-DATA until W\* is named)
| row | definition | type | floor |
|---|---|---|---|
| `wm1_y_nrmse` | as 4.2, with W\* | relative_error | 2e-3 |
| `wm1_y_nrmse_p95` | as 4.2, with W\* | relative_error | 2e-3 |
| `wm1_root_pos_p95_mm` | p95 over inputs of the next pelvis position difference in mm | abs_mm | 0.1 |
| `wm1_root_rot_p95_deg` | p95 over inputs of the next pelvis rotation difference (geodesic angle) in degrees | abs_deg | 0.1 |
| `wm1_joint_max_p95_deg` | p95 over inputs of the largest next joint angle difference in degrees | abs_deg | 0.1 |

**4.4 Imagined rollouts, W\* + policy, K = 32, per profile** (NO-DATA until W\* is named). From each start, policy
and world model in closed loop as in the screen: the history starts as the start input's, each step appends the
imagined observation, the goal follows the reference frame by frame (clamped at the clip end). Compared after step 32.
| row | definition | type | floor |
|---|---|---|---|
| `rollout32_root_pos_p95_mm` | p95 over starts of the pelvis position difference at step 32 in mm | abs_mm | 0.1 |
| `rollout32_root_rot_p95_deg` | p95 over starts of the pelvis rotation difference at step 32 in degrees | abs_deg | 0.1 |
| `rollout32_joint_max_p95_deg` | p95 over starts of the largest joint angle difference at step 32 in degrees | abs_deg | 0.1 |

**4.5 Screening agreement, W\* + policy, per profile** (NO-DATA until W\* is named). A clip is flagged when its exam
risk `peak margin + peak body error / 0.25 m` exceeds 0.6 (train.py:258-259).
| row | definition | type | floor |
|---|---|---|---|
| `screen_flag_agreement` | fraction of the 64 gate clips whose flag equals `ref_fp32`'s, distance 1 - a | agreement | 1e-3 |
| `screen_peak_abs_err_p95` | p95 over clips of the peak termination margin difference (margins capped at 1) | abs_unitless | 2e-3 |

## 5. Verdicts
Per row: the v2 verdicts of `ports/GATES_V2_PREREG.md` section 4 (NO-DATA, INCONCLUSIVE, FAIL, PASS, first that
applies; a missing or non-finite device value fails). Per profile: FAIL if any row of any section fails, else
INCONCLUSIVE if any is, else PASS if any row passes, else NO-DATA. Every row is published with `d_dev`, `e_ref`, the
bound and its verdict, labelled with its section, and sections 4.2 rows always with "stand-in weights". The `accurate`
verdict is the headline; `fast` is published with its own verdict.

## 6. Reported, not gated
- **S1, policy at batch 1:** per-call time over the 3,136 gate inputs (median, p99), from the observation history and
  goal in host memory to the 29 actions in host memory, device (traced) against the CPU in fp32 at 1 and 8 threads
  in the canonical environment. If the CPU is faster, that is the result.
- **S2, screening step throughput:** imagined slot-steps per second at fixed width W in {1024, 8192, 32768}: slot `i`
  holds gate clip `i mod 64` from frame `clip_start + (i div 64) mod 200`, no refills, 5 warm-up steps, then the
  median of 50 timed steps of the whole step (goal, policy, world model, integration, margin, observation update),
  state in host memory; device path against the CPU fp32 path; the network-only time of both on its own. With
  WM-STANDIN-v1 (time does not depend on the weight values; the schedule is fixed).
- **S3, one screen of the 64 gate clips:** wall time, device against CPU fp32 (after W\* exists).
- Host load during every timed run (idle share of the 16 threads), as the other ports report it.
- Not claimed: the paper's 0 failures over 129,514 clips, its 15-minute training, its GPU timings and its "10x faster
  than physics" (no BONES-SEED, no Isaac Lab / Newton here). The authors' numbers are cited as theirs.

## 7. Constants (machine-readable)
```json
{
  "K": 1.5,
  "floors": {"relative_error": 0.002, "similarity": 1e-05, "agreement": 0.001, "abs_unitless": 0.002, "abs_mm": 0.1, "abs_deg": 0.1},
  "exam_fail_risk": 0.6,
  "rollout_k": 32,
  "rollout_start_stride": 4,
  "profiles": ["accurate", "fast"],
  "default_profile": "accurate",
  "synthetic_motions": {"version": "SYN-v1", "families": ["stand", "arms", "waist", "squat", "squat_arms", "sway", "turn", "reach"], "clips_per_family": 8, "frames": 400, "split_seed": {"dev": 1, "gate": 2}},
  "standin_seed": 20261224
}
```

## Amendments
**1. 2026-12-24, before any output of any section, any split or any machine except the disclosed smoke run.** The
inputs of each split and the WM-STANDIN-v1 weights are generated once, on the WAVEFIVE PC, by `code/scripts/refs.py`,
which records the sha256 of `eval/cache/<split>/inputs.pt` and `eval/cache/<split>/wm_standin.pt` (and the tensor
sha256 of the motion states, histories and goals) in `packaging/evidence/p150/wavefive-r7-9700x/refs/inputs_<split>.json`.
Every run of a section, references and device, reads those files; a run on files that differ from the recorded hashes
is INCONCLUSIVE. Reason: numpy and torch results can differ in the last bit between machines and library versions
(the Mac has numpy 2.5, the WAVEFIVE environment numpy 1.26), so regenerating the sample elsewhere could change it.
Nothing else changes.

**2. 2026-12-24, before any output of any section: a correction of the disclosure, nothing else changes.** The status
line says this file came "before any bf16 ... output on any split". bf16 code paths had in fact run on `dev` inputs
only: the host test `test_screen.py::test_equals_upstream_screen` runs the screen of 6 short `dev` clips with
upstream's bf16 world-model copy (compared for equality with upstream's own loop, not with fp32), and the smoke run
disclosed above wrote bf16 files. Since then `test_evalrun.py` also runs the bf16 policy and world model on 32 `dev`
inputs and checks only that the result is finite and not equal to fp32. No bf16-against-fp32 metric has been
computed on any split, and no model output of any kind exists for the `gate` split.
