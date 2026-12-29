# MimicNow: architecture as released

Source: https://github.com/wangyenjen/MimicNow at commit `5b88138e0ceebb16f29b692da0d216090c216c86` (2026-12-23,
code Apache-2.0; the G1 model in `data/g1_description/` is Unitree's, BSD-3-Clause), pinned with file hashes in
`upstream.lock.json`. Paper: arXiv 2612.39768 (Wang, Deng, Jiang, Sastry, Qi, Abbeel). `file:line` below refers to
that commit. Shapes were read from the code and from the state dict of `checkpoints/mimicnow_seed0.pt`
(`torch.load(weights_only=True)`); `code/tt_mimicnow/tests/test_arch.py` checks every number in this file that the
code defines.

## 1. What the release contains
| item | in the repository | notes |
|---|---|---|
| policy weights | yes, `checkpoints/mimicnow_seed{0..9}.pt`, 36,485,893 B each | the hand-in policy: EMA of the policy weights, half-life 150 actor updates (`policy_source: "ema half-life 150"`, train.py:116, policy_average.py) |
| world-model weights | **no** | `save_evaluation` writes `pi`, `args`, `architecture`, seed, iteration, sim steps (runtime.py:82-89). The world model lives only inside a training run |
| critic weights | **no** | same reason |
| gap networks | yes, `data/g1_description/leg_gap_net.pt` (12 leg joints -> leg gap), `body_gap_net.pt` (29 joints -> 324 body-pair gaps) | used for the start-state rule (start_state.py) and the training-only clearance costs (self_collision.py) |
| robot model | yes, MJCF `g1_29dof.xml` + meshes, USD | BSD-3-Clause, Unitree |
| reference motions | **no** | BONES-SEED is gated on Hugging Face (tools/download_bones_seed.py); only the 129,514 clip numbers are shipped (`configs/bones_seed_paper_129514_indices.txt`) |

Checkpoint contents (seed 0): `checkpoint_type: evaluation`, `iteration: 5027`, `sim_steps: 54,565,920`,
`architecture: {policy_hidden:
[2048, 1024, 512, 256], encoder_hidden: None, hist: 10, goal_frames: 10, obs_dim: 99, z_dim: 32, action_prior:
reference_pd, action_prior_rho: 0.25}`, and the full `args` of the run (all equal to `configs/mimicnow.yaml`).

**Consequence for this port:** the policy can be run with the authors' weights. The world model, and with it the
imagination screening that is the paper's speed claim, can only be run with weights from somewhere else: seeded
stand-in weights (numerics and speed only), a world model this port fits itself, or weights the authors might
release.

## 2. Control loop and robot
- Control period `CONTROL_DT = 0.02` s, 50 Hz (motion.py:19). Simulator: Isaac Lab 3 with Newton / MuJoCo-Warp,
  4 substeps per control step (200 Hz physics), implicitfast integrator, pyramidal cones (env.py:35-41).
  Self-collisions on (robot.py:137).
- 29 joints in Unitree SDK order (robot.py:40-50). Joint drives: implicit PD, `kp = armature * (2 pi 10 Hz)^2`,
  `kd = 2 * 2 * armature * 2 pi 10 Hz` (robot.py:27-36), effort limits per motor (robot.py:63-80).
- Action -> joint target: `target = default_q + xi[1:30] + alpha * a` (env.py:190), with
  `alpha = 0.25 * effort_limit / kp` per joint (robot.py:88-90) and `default_q` from robot.py:93-113. In evaluation
  `xi[1:30] = 0`.
- Evaluation protocol (scripts/evaluate.py): every clip once from its first frame, friction 1, no randomization, no
  noise, deterministic fp32 policy with TF32 off (evaluate.py:83-86), history filled with the first observation
  repeated (evaluate.py:123-125); a clip fails when the pelvis height error exceeds 0.25 m or the `R_zz` error exceeds
  0.8 (mdp.py:145-150). Start states: legs closer than 1 cm at the first frame are moved apart with the leg-gap
  network (start_state.py, evaluate.py:101-102).

## 3. State, observation, goal, context
| tensor | width | contents | source |
|---|---|---|---|
| state `S = (p, R, v, w, q, qd)` | 3 + 3x3 + 3 + 3 + 29 + 29 | pelvis position, rotation matrix, world linear and angular velocity, joints | mdp.py:3-5 |
| flattened state | 71 | p, quaternion wxyz, v, w, q, qd | mdp.py:52-58 (`STATE_DIM = 71`, mdp.py:18) |
| reference frame | 76 | p 3, R 9 (row-major), v 3, w 3, q 29, qd 29 | motion.py:3-6, `STATE_WIDTH` motion.py:21 |
| observation `o` | 99 | `q - default_q - xi[1:30]` 29, `qd` 29, body angular velocity `R^T w` 3, gravity in the body frame `-R[2,:]` 3, previous action 29, reference-relative orientation `mat_to_6d(R^T R_ref[f])` 6 | mdp.py:92-99, `OBS_DIM` mdp.py:19 |
| observation history | 10 x 99 | newest last | networks.py:233-234, config.py:37 |
| goal `g` | 10 x 73 = 730 | per future frame f+1..f+10 (clamped to the clip end): position change in the current heading frame 3, rotation 6D in the heading frame 6, body-frame linear 3 and angular 3 velocity, q 29, 0.1 qd 29 | motion.py:78-94 |
| context `xi` | 33 | friction 1, joint offsets 29, torso CoM offset 3 | env.py:68-85, `XI_DIM` mdp.py:20 |
| normalized context `xi_n` | 33 | `(mu - 0.75) / 0.45`, offsets / 0.01, CoM / 0.05 | mdp.py:182-183 |
| invariant features | 71 | pelvis height 1, tilt `mat_to_6d(H^T R)` 6, `R^T v` 3, `R^T w` 3, q 29, qd 29 (H = heading rotation) | mdp.py:61-79 |
| action `a` | 29 | normalized joint targets (total action, prior included) | networks.py:244-245 |

The policy sees no noise in evaluation; training adds uniform noise (mdp.py:23-33, 101-102).

## 4. Policy (released)
`networks.Policy` (networks.py:184-266), built in scripts/evaluate.py:87-89.

| part | layers | activation | parameters | MACs / pass |
|---|---|---|---|---|
| goal normalizer | `(g - mean) / sqrt(var + 1e-4)` over 730 | | 1,461 buffers | |
| motion encoder `enc` | 730 -> 2048 -> 1024 -> 512 -> 256 -> 32 (`encoder_hidden: None` = the policy widths, networks.py:192) | ELU after each hidden layer, `tanh` on the 32-d latent (networks.py:261-262) | 4,259,616 | 4,255,744 |
| observation normalizer | `(o - mean) / sqrt(var + 1e-4)` over 99 | | 199 buffers | |
| decoder `dec` | [z 32, history 990] = 1022 -> 2048 -> 1024 -> 512 -> 256 -> 29 (networks.py:196, 264-266) | ELU | 4,856,861 | 4,852,992 |
| reference action prior | `a = residual + (q_ref - default_q + 0.25 * kd/kp * qd_ref) / alpha`, from the goal's first frame (`raw_goal[15:44]`, `raw_goal[44:73] * 10`) | | 87 buffers | |

Total 9,116,477 parameters (+ 1,748 buffers = the checkpoint's 9,118,225 values, fp32). `mlp()` is Linear + ELU per
hidden layer, no normalization (networks.py:12-21).

**Reflection equivariance** (networks.py:205-242, symmetry.py): the checkpoint carries `symmetric_policy = 1`, so the
policy runs the network twice, on the inputs and on their left-right mirror images, as one batch of 2B, and returns
`0.5 * (a(o, g) + M a(M o, M g))`. Every mirror map is a permutation with signs (joints swap left/right, roll and
yaw joints flip sign; symmetry.py:15-49). One action therefore costs 2 x 9,108,736 = 18.2 M MACs (36.4 MFLOP).

Precision upstream: evaluation runs the policy in fp32 (evaluate.py:83-86); training collection uses bf16 autocast for
MLP matmuls (networks.py:62-70, train.py:86) and FP8 inside the actor update (fp8.py, train.py:107). The world-model
screen calls the policy inside `torch.autocast('cuda', bfloat16)` (wm_screen.py:104-106); the exam's policy copy sets
`exact = True` (train.py:246), which turns TF32 off (networks.py:251-259) but, as written, does not leave the autocast
region, so on CUDA its Linear layers still run in bf16. (On a CPU, `torch.autocast('cuda')` does nothing.)

## 5. World model (architecture only; no released weights)
`networks.WorldModel` (networks.py:73-181): deterministic `s_{t+1} = f_phi(s_t, a_t, xi)`.

| part | definition | source |
|---|---|---|
| input | `[invariant_features(S) 71, a 29, xi_n 33]` = 133 | networks.py:85, 124-125 |
| input normalizer | `(x - mean) / sqrt(var + 1e-4)` | networks.py:91 (eps 1e-2) |
| network | 133 -> 2048 -> 2048 -> 2048 -> 70; each hidden layer Linear, LayerNorm, SiLU; last layer zero-initialized | networks.py:88-90, config.py:35 |
| output denormalizer | `d = y * sqrt(var + 1e-8) + mean` (out_norm, eps 1e-4) | networks.py:92, 151 |
| output `d` | frame-local increments: root position in the heading frame 3, rotation vector in the body frame 3, body-frame velocity changes 3 + 3, dq 29, dqd 29 = 70 | networks.py:60, 127-146 |
| drift | positions follow the velocities semi-implicitly, `w = 0.625`: with `b = 0.02 * w`, `a = 0.02 - b`, the drift `H^T (a v + b v1)`, `R^T (a w + b w1)`, `a qd + b qd1` is added to the position-like outputs, v1/w1/qd1 being the new velocities | networks.py:95-119, config.py:47 |
| integration | `p1 = p + H dp`, `R1 = R so3_exp(dth)`, `v1 = v + R dv`, `w1 = w + R dw`, `q1 = q + dq`, `qd1 = qd + dqd` | networks.py:148-160 |

8,822,854 parameters, 8,804,352 MACs per sample-step (17.6 MFLOP), dominated by the two 2048 x 2048 layers.
Training (not ported): k-step windows of 8 from real replay, loss = normalized state error + body-position error
through FK (world_learner.py), FP8 GEMMs (fp8.py, world_graph.py), Adam at 2e-4 (config.py:61).

## 6. Critic (not released)
`TwinCritic(914)` (networks.py:269-307, train.py:108): two MLPs 914 -> 256 -> 128 -> 1 with ELU over
`[invariant 71, q_ref - q 29, body errors 42, root error 3, relative rotation 6, xi_n 33, goal 730]`
(mdp.py:161-179). Training only.

## 7. World-model screening and the exam
`wm_screen.screen_clips` (wm_screen.py:29-158): every clip (or 500-frame segment, started 100 frames early) is
started from its first reference frame with joints clamped to their limits, zero previous action, the evaluator's
context and the first observation repeated 10 times (wm_screen.py:73-78). Per step, for every slot at once: goal
features from the reference, the policy's action, one world-model step, the termination margin
`max(|z_ref - z| / 0.25, |Rzz_ref - Rzz| / 0.8)` (capped at 1), optionally the anchored body error every 4 steps
(FK of 14 tracked bodies), and the observation update (wm_screen.py:103-122). Width 32,768 slots
(wm_screen.py:30); finished slots are refilled every 8 steps, longest segments first (wm_screen.py:123-145); once the
library is exhausted the batch narrows to the live slots (wm_screen.py:146-157). The world-model network runs as a
bf16 weight copy with fp32 normalizers (wm_screen.py:51-66).

The exam (train.py:232-279) runs this every 60 s from t1 with a frozen policy copy and `segment = 500`,
`runup = 100`; a clip fails when `peak margin + peak body error / 0.25 m > 0.6` (train.py:258-259); flagged segments
become review resets.

## 8. Rotation math and kinematics (host)
- `rotations.py`: quaternion <-> matrix, `so3_exp` (Rodrigues, small-angle branch below 1e-4 rad), `so3_log` via the
  quaternion, `yaw_mat` (heading from the projected x axis), `mat_to_6d` (first two columns), `skew`,
  `rot_angle_sq`, `quat_slerp` (rotations.py:9-124).
- Forward kinematics (kinematics.py:18-90): 30 moving bodies (pelvis + one per joint) from the MJCF, parents before
  children; per body one 3x3 rotation from axis-angle, a 3-vector offset and velocity propagation; 14 tracked
  bodies (robot.py:53-58). Used for rewards, the critic, the exam's body error and the world-model loss; the
  screen itself needs it only for the body error.
- Gap networks (self_collision.py:49-97): `LegGapNet` 36 -> 3 x 384 (SiLU) -> 1 on (normalized angles, sin, cos) of
  the 12 leg joints; `BodyGapNet` 87 -> 3 x 512 (SiLU) -> 324 pairs. Both shipped; used at resets (P_init) and in the
  actor's training objective.
