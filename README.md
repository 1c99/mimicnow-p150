**Research use only. Not a medical device. Not for diagnosis or treatment.**

# mimicnow-p150

An unofficial port of the released policy of [MimicNow](https://github.com/wangyenjen/MimicNow) (motion tracking for
the 29-DoF Unitree G1) to one Tenstorrent Blackhole p150a with TTNN. It also runs, on the same card, the world-model
network and screening step of MimicNow's training, with **stand-in world-model weights**: the authors released no
trained world model.

## Verdict

Accuracy check registered before any device run ([docs/GATES.md](docs/GATES.md)), run once:

- **`accurate` (default): PASS, 11 of 11 scored rows.**
- **`fast`: FAIL. All 8 policy rows fail** (its 3 world-model rows pass).
- **10 rows are NO-DATA in both profiles, because no trained world model was released, so the world-model rows ran on
  stand-in weights.** The PASS covers the policy and the world-model network's numerics only. It says nothing about
  screening with a trained world model. Nobody can conclude anything from these rows about MimicNow's own world model
  or about screening quality.

This repository contains no weights. The MimicNow authors' repository doesn't name a licence for the checkpoints separately, and they were trained on BONES-SEED, which has its own agreement. Check both before you use them.

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.

Every row, with its distance from fp32 and its bound: [docs/RESULTS.md](docs/RESULTS.md).

No speed figures are published here: there is no NVIDIA number that measures the same thing.

## What runs on the card

- The released policy's two MLPs, one call per input or all inputs in one call.
- The world-model network (stand-in weights).
- Normalizers, the mirror pass, the reference action prior, goal features and state integration stay on the host in
  fp32 ([docs/OP_MAP.md](docs/OP_MAP.md)).

| profile | weights | matmul fidelity | activations between layers |
|---|---|---|---|
| `accurate` (default) | bf16 | HiFi4, fp32 accumulation | fp32 |
| `fast` (fails the check) | bf16 | HiFi2, fp32 accumulation | bf16 |

## Get the checkpoints

Fetch them yourself from the authors' GitHub repository at the pinned commit
`5b88138e0ceebb16f29b692da0d216090c216c86`. This project mirrors nothing.

```bash
git clone https://github.com/1c99/mimicnow-p150
cd mimicnow-p150
dev/fetch_upstream.sh        # clones upstream into refs/upstream, checks every sha256 in upstream.lock.json
```

To check the seed-0 checkpoint (the one the accuracy check used) by hand:

```bash
echo "1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069  refs/upstream/checkpoints/mimicnow_seed0.pt" \
  | shasum -a 256 -c -
```

## Host tests (no card)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q -m "not device"
```

Tests that need the upstream tree or a checkpoint skip until `dev/fetch_upstream.sh` has run.

## Run the check on a p150a

Needs tt-metal at `18b718f8`. These run the development split, not the gate split.

```bash
source dev/env.sh
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -I code/scripts/refs.py "$PWD/code" --split dev
python3 -I code/scripts/device_run.py "$PWD/code" --split dev
python3 -I code/scripts/m3_gate.py "$PWD/code" --split dev
```

## Limits

- **The policy is not for a real robot or any hazardous use.**
- **No trained world model**, so there is no screening result.
- **No reference motions.** This port never downloaded BONES-SEED. The inputs are synthetic G1 motions made from the
  robot model (SYN-v1), so this says nothing about tracking quality.
- **The authors' simulator does not run here**, and none of the paper's results are reproduced.
- Only the seed-0 policy was checked. Seeds 1 to 9 were not.
- The gate's device outputs did not record the hashes of the inputs they were made from. A stricter scorer added after
  the run would call them INCONCLUSIVE. The record stands as scored ([docs/RESULTS.md](docs/RESULTS.md)).

## Licences and notices

- The code in this repository is Apache-2.0 ([LICENSE](LICENSE)).
- [NOTICE](NOTICE) carries the upstream MimicNow notice, the MIT notice of supermimic_vibed (Copyright (c) 2026 ETH
  Zurich, Chong Zhang), the mention of Unitree's BSD 3-Clause robot model and tt-metal's notice.
- The authors added their NOTICE and third-party notices after the commit pinned here (commit `64c25a36`,
  2026-12-29).

| document | contents |
|---|---|
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | entry page for the engineering notes |
| [docs/RESULTS.md](docs/RESULTS.md) | every row of the accuracy check |
| [docs/GATES.md](docs/GATES.md) | the check as registered |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the released model, with upstream file and line |
| [docs/OP_MAP.md](docs/OP_MAP.md) | what runs on the card and what stays on the host |
| [docs/EVIDENCE.md](docs/EVIDENCE.md) | the records shipped here and the ones left out |
