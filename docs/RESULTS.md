# Accuracy results (2026-12-24, one p150a)

Everything here was measured on the test PC (AMD Ryzen 7 9700X, one Blackhole p150a, tt-metal `18b718f8`, worker
dispatch) on 2026-12-24. The gate is `docs/GATES.md` (pre-registered before any device run); its first and only run
is recorded as it came out. Evidence: `packaging/evidence/p150/wavefive-r7-9700x/` (what ships and what does not: [EVIDENCE.md](EVIDENCE.md)).
The commit ids below are commits of the development history, which is not part of this repository.
No speed figures are published here: there is no NVIDIA number that measures the same thing.
The speed rows S1 and S2 of GATES.md section 6 were measured; their records are not
published (EVIDENCE.md). S3 was not run: no trained world model.

## What ran
| step | commit | what | evidence |
|---|---|---|---|
| CPU references (M1) | `7d9c95b` | `code/scripts/refs.py`, dev and gate splits, canonical v2 environment (no deviations); inputs and WM-STANDIN-v1 fixed by sha256 (amendment 1) | not shipped; sha256 in [EVIDENCE.md](EVIDENCE.md) |
| op probes (M1) | `4c4f630` | how the pinned ttnn computes ELU, tanh, SiLU, LayerNorm and fp32-activation matmuls (random inputs) | `m1/probe_ops.txt` |
| per-layer check (M1) | `4c4f630` | every device layer against the same padded graph in fp32 on the host, dev split | `m1/m1_layers_extract.json` |
| dev rehearsal | `4c4f630`, `b76e52f`, `92abaca` | the gate's rows on the dev split (development only); the device outputs were bit-identical at all three commits (and at `cdc2d12`, `5b407c9`) | not shipped |
| **gate (M3)** | `92abaca` | `device_run.py --split gate` once, then `m3_gate.py --split gate` | `m3/m3_gate_gate.json`, `m3/device_run_gate_extract.json` |

## Gate: docs/GATES.md sections 4.1 and 4.2
Released seed-0 policy (real weights) and **WM-STANDIN-v1 (stand-in weights, not a trained world model)**, 3,136
gate inputs. A row passes when `d_dev <= 1.5 * e_ref + floor`; for the PCC rows the numbers are the distance
`1 - pcc`.

| section | row | type | accurate d_dev | fast d_dev | e_ref (bf16 CPU) | bound | accurate | fast |
|---|---|---|---|---|---|---|---|---|
| 4.1 b1 | `policy_action_nrmse` | relative_error | 0.003633 | 0.02268 | 0.007307 | 0.01296 | PASS | FAIL |
| 4.1 b1 | `policy_action_nrmse_p95` | relative_error | 0.008483 | 0.05782 | 0.01949 | 0.03123 | PASS | FAIL |
| 4.1 b1 | `policy_action_pcc_min` | similarity | 6.516e-05 | 0.003975 | 0.0007356 | 0.001113 | PASS | FAIL |
| 4.1 b1 | `policy_target_p95_deg` | abs_deg | 0.1544 | 0.8689 | 0.3425 | 0.6137 | PASS | FAIL |
| 4.1 wide | `policy_action_nrmse` | relative_error | 0.003628 | 0.02268 | 0.007307 | 0.01296 | PASS | FAIL |
| 4.1 wide | `policy_action_nrmse_p95` | relative_error | 0.008454 | 0.05782 | 0.01949 | 0.03123 | PASS | FAIL |
| 4.1 wide | `policy_action_pcc_min` | similarity | 6.516e-05 | 0.003975 | 0.0007356 | 0.001113 | PASS | FAIL |
| 4.1 wide | `policy_target_p95_deg` | abs_deg | 0.154 | 0.8689 | 0.3425 | 0.6137 | PASS | FAIL |
| 4.2 (stand-in weights) | `wm1_standin_y_nrmse` | relative_error | 0.004082 | 0.01046 | 0.007676 | 0.01351 | PASS | PASS |
| 4.2 (stand-in weights) | `wm1_standin_y_nrmse_p95` | relative_error | 0.005214 | 0.01294 | 0.009222 | 0.01583 | PASS | PASS |
| 4.2 (stand-in weights) | `wm1_standin_y_pcc` | similarity | 7.952e-06 | 4.912e-05 | 2.942e-05 | 5.412e-05 | PASS | PASS |

Sections 4.3 (trained world model, one step), 4.4 (imagined rollouts) and 4.5 (screening agreement): **NO-DATA**,
10 rows per profile, "no trained world-model weights" (the release has none; `docs/ARCHITECTURE.md` section 1).

**Verdicts (GATES.md section 5):** `accurate` (the default) **PASS**: 11 of 11 scored rows pass, 10 rows NO-DATA.
`fast` **FAIL**: all 8 policy rows fail (8 of its 11 scored rows; most likely the HiFi2 matmuls: in the op probe their error is more than 10x
HiFi4's, and the dev rehearsal failed the same way; not isolated by an ablation on the model); its 3 world-model rows
pass. The PASS covers the policy and the world-model network's numerics only; it says nothing
about screening with a trained world model.

**Provenance of the scored outputs** (added after a code review). `device_run.py` checked the sha256 of
both input files when it read them (`m3/device_run_gate_extract.json`: `hash_ok` true, hashes equal to
`refs/inputs_gate.json`, not shipped; the two input hashes are in `read_sha256` of the extract), and `m3_gate.py` scored the files that run had just written, one second later in the same
script. At `92abaca` the output files did not carry those hashes themselves.
Since the fixes from that review, each device output records the input hashes it was made from and the run summary records
each output file's sha256; the scorer marks an output it cannot bind that way INCONCLUSIVE and never overwrites an
existing file (a re-check needs a new `--out`), and `device_run.py` refuses a second gate device run. Dev records are
no longer overwritten either: the first ones are back under their old names, later dev runs are filed by commit in
`m1/dev_runs/`. Scored by that stricter scorer, the
`92abaca` outputs would be INCONCLUSIVE (unbound); the record stands as scored at `92abaca`, with the evidence above.
An earlier re-check that reported the provenance as sound used a weaker match on the commit only, since replaced.
Since a second review (2026-12-25) each device run first reserves its own directory,
`eval/cache/<split>/runs/<run>/`, and creates every file exclusively, so a later, concurrent or retried run cannot
overwrite another's outputs and an interrupted run's files stay; the scorer reads the files the run's summary names.

On every policy row the `accurate` device action is at most about half as far from fp32 as the bf16 CPU run (NRMSE
0.0036 against 0.0073; largest joint-target difference p95 0.15 deg against 0.34 deg; 1 - min PCC 6.5e-5 against
7.4e-4). Its remaining error is probably mostly the bf16
rounding of the weights, which both runs share (an inference, not isolated): the per-layer check against fp32 weights
shows 1.7e-3 NRMSE already after the first layer (`m1/m1_layers_extract.json`).

## Implementation notes that matter for the numbers
- `accurate` computes LayerNorm from fp32 ops (mean, variance, rsqrt, affine). The fused `ttnn.layer_norm` at
  `18b718f8` is 2.2e-3 rms from float64 on fp32 random rows, the composite 6e-8 (`m1/probe_ops.txt`; decided on
  random inputs before either network ran on the card). `fast` uses the fused op, as its profile says.
- `ttnn.elu` runs in fp32 at `18b718f8` (4e-8 max error on random inputs) although its docstring lists bf16 only.
- A matmul with fp32 activations and bf16 weights at HiFi4 reads the activations at about tf32 precision (error 2.1e-3
  against exact fp32 inputs, 6.9e-3 with bf16 inputs; `m1/probe_ops.txt`; max abs errors on unit-scale outputs, the
  reference with the same bf16 weights). At HiFi2 the same probe gives 3.1e-2, the likely reason `fast` fails.
- Inputs go up row-major and are tilized on the card: bit-identical to a host tilize (dev outputs identical before and
  after).
  Calls wider than 16,384 policy inputs or 16,384 world-model rows are split; the gate's calls are below both limits.
- `b1` and `wide` give slightly different device outputs (max 0.002 apart in `accurate`): different matmul blockings.

## Not claimed
Nothing about MimicNow's own world model, screening quality, the paper's 0 failures over 129,514 clips, or its claims
about training time and screening speed (no trained world model, no BONES-SEED, no Isaac Lab here).
