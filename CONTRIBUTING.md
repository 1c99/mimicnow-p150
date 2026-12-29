# Contributing to mimicnow-p150

Issues and pull requests are welcome.

## Before you start

- **Research use only.** The policy is not for a real robot or any hazardous use.
- **No weights and no motion data.** Never commit them.

## Check your change

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pip install ruff==0.17.7
ruff check .
python -m pytest -q -m "not device"     # host tests: no Tenstorrent card needed
```

## Rules for accuracy

- **Never loosen the frozen check in `docs/GATES.md`.** A row that fails on your change is a result to report.
- **Every number needs its evidence** from a committed record.
- A speed figure is published only next to an NVIDIA number that measures the same thing.
