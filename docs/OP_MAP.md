# Op map: upstream op -> p150a or host

Phase 1 (M1 to M3) puts the two MLPs on the card and keeps every small-tensor op on the host in fp32, exactly as
upstream keeps them in fp32 ("state integration, FK, rewards stay fp32", networks.py:62). Phase 2 moves the per-step
host work that dominates at width 32,768 onto the card, once phase 1 has measured it. Profiles are defined in
`docs/GATES.md` section 3.

## Networks (card)
| upstream | where | ttnn | notes |
|---|---|---|---|
| `nn.Linear` (policy enc 5, dec 5; world model 4) | card | `ttnn.linear` (matmul + bias), weights bf16 in DRAM, resident | `accurate`: HiFi4, fp32 accumulation, fp32 activations; `fast`: HiFi2, bf16 activations. Batch padded to a multiple of 32 rows. To check in M1: how the matmul unit rounds fp32 activations on the way in (source-register precision) and what that costs against the bf16 reference |
| `nn.ELU` (policy, 8 per pass) | card | `ttnn.elu(alpha=1.0)`, eltwise after the matmul | M1: runs in fp32 at `18b718f8` (4e-8 max error), although its docstring lists bf16 only |
| `torch.tanh` on the 32-d latent | card | `ttnn.tanh(fast_and_approximate_mode=False)` | M1: 9e-8 max error in fp32 |
| `nn.LayerNorm(2048)` (world model, 3) | card | `accurate`: `ttnn.mean`, subtract, square, `ttnn.mean`, `rsqrt`, affine, all fp32; `fast`: `ttnn.layer_norm` with fp32 accumulation | M1: the fused op is 2.2e-3 rms from float64 on fp32 input, the composite 6e-8 (`m1/probe_ops.txt`) |
| `nn.SiLU` (world model, 3) | card | `ttnn.silu` | |
| `torch.cat((z, obs_hist))` before dec.0 | card | `ttnn.concat` of z (32 columns) and the observation rows padded to 992: both tile aligned, dec.0's 2 padded input columns carry zero weights | M1: bit-exact |
| mirror pass (networks.py:236-240) | host (phase 1), weights (phase 2) | phase 1: the host builds both rows (permutation with signs, exact) and the card runs 2B rows; phase 2: the mirror folded into first-layer weights | the normalizer comes first on mirrored raw inputs, so folding needs the per-column scale `sigma[perm] / sigma` and a bias; both are exact reorderings only when the normalizer is mirror-symmetric, so phase 2 needs its own numerics check |

## Host in fp32 (phase 1)
| upstream | where | why |
|---|---|---|
| `RunningNorm` of policy obs (99) and goal (730), world-model input (133) and output (70) | host | elementwise; exact as upstream; upstream's own screen keeps the world-model normalizers fp32 (wm_screen.py:51-60) |
| reference action prior (action_prior.py:25-31) and the mirror average | host | 29 columns, fp32 |
| `invariant_features`, `obs`, `normalize_xi` (mdp.py) | host | 3x3 products and slices on [W, 3] columns |
| `MotionLib.goal` (motion.py:84-94): 10 future frames, heading frame | host | a gather and 3x3 products per frame |
| `add_drift`, integration, `yaw_mat`, `so3_exp` (networks.py:95-160, rotations.py) | host | the state must stay fp32 across steps; small ops |
| termination margin, refill schedule (wm_screen.py:107-157) | host | control flow |
| FK of 14 tracked bodies (kinematics.py:62-90), every 4th step for the body error | host | a 30-body chain of 3x3 products |
| start-state leg separation (start_state.py) | host | evaluation resets only (MuJoCo demo); not in the screen |

## Phase 2 candidates (after the phase 1 numbers)
| candidate | how | gain |
|---|---|---|
| observation history resident on the card | shift a [W, 10, 99] buffer by one frame per step, write only the newest 99 columns | per-step upload from 1,720 to 99 + 730 floats per row |
| goal on the card | SYN-v1: a resident table of all frames' goals (25,600 x 730 bf16 = 37 MB) read with `ttnn.embedding`; BONES-SEED: its 14.4 GB fp32 reference fits in the card's 32 GB, the 10-frame goal computed there | removes the largest host gather |
| integration, features, margin on the card | elementwise ops on column slices in fp32 | removes the state round trip; only the margin (1 float per slot) comes back |
| mirror folded into weights | as above | halves the input rows of the first layers |

Each phase 2 step is checked with the gate's metrics on the `dev` split before it is used, and a gated profile that
changes needs a fresh pre-registration (`docs/GATES.md`).

## Shapes per call
| call | rows | widths |
|---|---|---|
| policy, batch B | 2B (with the mirror) | enc 730 -> 2048 -> 1024 -> 512 -> 256 -> 32; dec 1022 -> 2048 -> 1024 -> 512 -> 256 -> 29 |
| world model, batch B | B | 133 -> 2048 -> 2048 -> 2048 -> 70 |
| screen step at width 32,768 | 65,536 policy rows, 32,768 world-model rows | weights resident: 9.1 M + 8.8 M parameters, 36 MB in bf16 |
