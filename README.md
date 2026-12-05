# Zomato Order Intelligence Platform

This capstone uses synthetic food-delivery data. The planned system will estimate delivery time, flag orders at risk of cancellation, segment customers, detect unusual baskets, recommend restaurants, and answer support questions from a fictional policy corpus. A FastAPI service will expose the predictions and support answers.

Day 1 Phase 1 sets up the repository and the Python environment. The required packages run on a CPU and are pinned to the versions installed during setup.

## Setup

From the repository root in Windows PowerShell, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, pandas, scipy, sklearn; print(numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__)"
```

The commands use the virtual environment's Python directly. On macOS or Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.

## Planned layout

| Path | Purpose |
| --- | --- |
| `data/` | Synthetic data generator, generated files, and cleaned splits |
| `src/` | Reusable cleaning, feature engineering, and modelling code |
| `scripts/` | Commands that reproduce each part of the capstone |
| `reports/` | Analysis and evaluation reports |
| `experiments/` | Experiment results and settings |
| `models/` | Saved models and the cancellation threshold |
| `prompts/` | Support assistant prompt templates |
| `app/` | API and support assistant |
| `guardrails/` | Support input and output checks |
| `mlops/` | Release checks, monitoring, and drift detection |
| `tests/` | Verification scripts |
| `docs/` | Verification evidence, model cards, and decision records |

The local project instructions (`CAPSTONE_BRIEF.md`, `AGENTS.md`, and `DAY_*_TASKS.md`) are excluded by `.gitignore`.

## Phase 1 verification

The last three setup commands produced this output on Windows:

```text
Python 3.12.10
No broken requirements found.
2.2.6 3.0.0 1.15.3 1.6.1
```
