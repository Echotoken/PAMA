#!/usr/bin/env python3
"""Run reverse-KL OPD and the white-box MATH audit for Qwen2.5."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RUN_NAME = "qwen_math_opd_n1000_e10_r10_t128_temp08"
DATA_ID = "qwen_math_whitebox_n1000_r10_t128_temp08"


def adapter_ready(path):
    return (path / "adapter_config.json").is_file() and any(
        (path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def run_training(args, protocol, adapter):
    train = protocol["distillation"]
    settings = {
        "RUN_NAME": RUN_NAME,
        "STUDENT_PATH": args.student_path,
        "TEACHER_PATH": args.teacher_path,
        "MEMBER_DATA_PATH": args.member_path,
        "SAVE_ROOT": adapter.parent,
        "LOG_PATH": args.output_dir / "distillation/train_reversekl.jsonl",
        "DEVICE": f"cuda:{args.device_index}",
        "PROMPT_FORMAT": train["prompt_format"],
        "TRAJECTORY_SOURCE": "student",
        "NUM_MEMBER": train["member_prompts"],
        "EPOCHS": train["epochs"],
        "LR": train["learning_rate"],
        "SEED": protocol["seed"],
        "MAX_NEW_TOKENS": train["generation_max_new_tokens"],
        "MIN_NEW_TOKENS": 0,
        "GEN_TEMPERATURE": train["generation_temperature"],
        "GEN_TOP_P": train["generation_top_p"],
        "REPETITION_PENALTY": 1.0,
        "KL_TEMPERATURE": train["kl_temperature"],
        "LR_SCHEDULER": train["lr_scheduler"],
        "WARMUP_STEPS": train["warmup_steps"],
        "GRAD_CLIP_NORM": train["gradient_clip_norm"],
        "LORA_R": train["lora_rank"],
        "LORA_ALPHA": train["lora_alpha"],
        "LORA_DROPOUT": train["lora_dropout"],
        "LORA_TARGET_MODULES": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "STOP_ON_DIVERGENCE": 0,
    }
    env = os.environ | {name: str(value) for name, value in settings.items()}
    subprocess.run(
        [sys.executable, str(ROOT / "src/opd_student_traj_reversekl_canonical.py")],
        env=env,
        check=True,
    )
    if not adapter_ready(adapter):
        raise RuntimeError(f"Training did not write a complete adapter at {adapter}")


def run_audit(args, protocol, adapter):
    audit = protocol["whitebox_audit"]
    report_dir = args.output_dir / "whitebox"
    options = {
        "data_id": DATA_ID,
        "member_path": args.member_path,
        "non_member_path": args.nonmember_path,
        "student_path": args.student_path,
        "teacher_path": args.teacher_path,
        "s1_lora_path": adapter,
        "out_dir": report_dir,
        "device_index": args.device_index,
        "prompt_format": audit["prompt_format"],
        "limit_per_split": audit["member_prompts"],
        "num_rollouts": audit["response_count_per_context_source"],
        "max_new_tokens": audit["max_new_tokens"],
        "temperature": audit["temperature"],
        "top_p": audit["top_p"],
        "min_k_fraction": audit["min_k_fraction"],
        "logreg_repeats": audit["logreg_repeats"],
        "logreg_folds": audit["logreg_folds"],
        "logreg_c": audit["logreg_c"],
        "prompt_batch_size": 1,
        "checkpoint_every": 20,
        "seed": protocol["seed"],
    }
    command = [sys.executable, str(ROOT / "src/eval_five_signal_whitebox_full.py")]
    for name, value in options.items():
        command.extend([f"--{name}", str(value)])
    subprocess.run(command, check=True)


def record_stage_config(output_dir, stage, config):
    config_path = output_dir / f"{stage}_config.json"
    prior_path = output_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
    elif prior_path.exists():
        previous_run = json.loads(prior_path.read_text(encoding="utf-8"))
        previous = {key: previous_run.get(key) for key in config}
    else:
        previous = config
    if previous != config:
        raise ValueError(f"{stage} uses different inputs or settings here. Choose a new --output-dir.")
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "audit", "both"), default="both",
                        help="Run only training, only auditing, or both in order (default)")
    parser.add_argument("--student-path", type=Path, default=Path("models/Qwen2.5-3B-Instruct"))
    parser.add_argument("--teacher-path", type=Path, default=Path("models/Qwen2.5-14B-Instruct"))
    parser.add_argument("--member-path", type=Path, default=Path("data/member_1000.json"))
    parser.add_argument("--nonmember-path", type=Path, default=Path("data/nonmember_4000.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/qwen_math"))
    parser.add_argument("--device-index", type=int, default=0, help="Index of the visible CUDA GPU")
    parser.add_argument("--adapter-path", type=Path, help="Audit an existing post-OPD LoRA adapter")
    args = parser.parse_args()
    if args.device_index < 0:
        parser.error("--device-index must be nonnegative")
    if args.stage == "train" and args.adapter_path:
        parser.error("--adapter-path is for auditing an existing adapter. Training writes its own adapter.")

    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())

    required_files = [
        args.student_path / "config.json",
        args.teacher_path / "config.json",
        args.member_path,
    ]
    if args.stage != "train":
        required_files.append(args.nonmember_path)
        if args.member_path == args.nonmember_path:
            parser.error("member and non-member inputs must be separate files")
    for path in required_files:
        if not path.is_file():
            parser.error(f"required file is missing: {path}")

    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    adapter = args.adapter_path or args.output_dir / "distillation/adapter/final"
    if (args.stage == "audit" or args.adapter_path) and not adapter_ready(adapter):
        parser.error(f"adapter configuration or weights missing in {adapter}. Run --stage train or supply --adapter-path.")

    config = {
        "protocol": protocol,
        "student_path": str(args.student_path),
        "teacher_path": str(args.teacher_path),
        "member_path": str(args.member_path),
        "adapter_path": str(adapter),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        known_training_run = any(
            (args.output_dir / filename).is_file()
            for filename in ("training_config.json", "run_config.json")
        )
        if args.adapter_path is None and (args.stage != "audit" or known_training_run):
            record_stage_config(args.output_dir, "training", config)
        if args.stage != "train":
            record_stage_config(args.output_dir, "audit", config | {"nonmember_path": str(args.nonmember_path)})
    except ValueError as error:
        parser.error(str(error))

    if adapter_ready(adapter):
        print(f"Using adapter at {adapter}", flush=True)
    else:
        run_training(args, protocol, adapter)
    if args.stage == "train":
        print(f"Training adapter is at {adapter}")
        return

    report_dir = args.output_dir / "whitebox"
    done = report_dir / "audit_complete"
    if done.is_file() and any(report_dir.glob("rollout_*/five_signal_metrics.csv")):
        print(f"Audit results already exist under {report_dir}")
        return
    run_audit(args, protocol, adapter)
    done.touch()
    print(f"Audit results are under {report_dir}")


if __name__ == "__main__":
    main()
