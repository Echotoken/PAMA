# Policy Alignment Membership Auditing (PAMA) — Qwen2.5

> **Policy Alignment: New Signals for Membership Auditing in On-Policy Distillation**

Code for the **MATH experiment**: distill a Qwen2.5-3B-Instruct student from a Qwen2.5-14B-Instruct teacher with reverse KL, then run a white-box membership audit (five prompt-level signals) and report ROC-AUC and true-positive rates at low false-positive rates.

## Repository Structure

```
.
├── run_qwen_math.py                              # Main entry point
├── requirements.txt                              # Python dependencies
├── protocol.json                                 # Experiment settings
├── data/
│   ├── member_1000.json                          # 1,000 member prompts
│   └── nonmember_4000.json                       # 4,000 held-out prompts
└── src/
    ├── opd_student_traj_reversekl_canonical.py   # Reverse-KL OPD distillation
    ├── eval_five_signal_whitebox_full.py         # Five-signal white-box audit
    └── five_signal_logreg.py                     # Logistic-regression fusion
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen2.5-3B-Instruct  --local-dir models/Qwen2.5-3B-Instruct
hf download Qwen/Qwen2.5-14B-Instruct --local-dir models/Qwen2.5-14B-Instruct
```

## Usage

### 1. Distill the student (`src/opd_student_traj_reversekl_canonical.py`)

Trains a LoRA adapter on the 1,000 member prompts using reverse KL `KL(student ‖ teacher)` on student-generated trajectories, then saves the post-OPD adapter.

```bash
python run_qwen_math.py --stage train
```

### 2. Audit the trained student (`src/eval_five_signal_whitebox_full.py`)

Generates R=10 responses per prompt from the pre- and post-OPD student, extracts the five signals (calibrated Zlib, calibrated Min-K, SD, TAG, TAEG), and fits the fusion model (`src/five_signal_logreg.py`) to report ROC-AUC and TPR at low FPR.

```bash
python run_qwen_math.py --stage audit
```

### 3. Run both stages at once

```bash
python run_qwen_math.py --stage both
```

## Outputs

- `runs/qwen_math/distillation/adapter/final/` — trained post-OPD LoRA adapter
- `runs/qwen_math/whitebox/rollout_*/five_signal_metrics.csv` — ROC-AUC and TPR at low FPR
