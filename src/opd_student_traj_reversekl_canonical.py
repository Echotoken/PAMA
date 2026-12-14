#!/usr/bin/env python
"""Canonical OPD distillation: student trajectory + reverse KL.

This is the training direction requested for formal OPD-MIA experiments:
student generates the trajectory; teacher and student are evaluated on the same
student-generated answer tokens; optimize KL(Student || Teacher).
Forward KL is logged only as a monitor and is never used as the training loss.
"""
import math
import os, json, random, time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN_NAME = os.environ["RUN_NAME"]
STUDENT_PATH = os.environ["STUDENT_PATH"]
TEACHER_PATH = os.environ["TEACHER_PATH"]
MEMBER_DATA_PATH = os.environ.get("MEMBER_DATA_PATH", "/root/autodl-tmp/member_data.json")
SAVE_ROOT = os.environ["SAVE_ROOT"]
LOG_PATH = os.environ["LOG_PATH"]
PROMPT_FORMAT = os.environ.get("PROMPT_FORMAT", "chat")
TRAJECTORY_SOURCE = os.environ.get("TRAJECTORY_SOURCE", "student").lower()
NUM_MEMBER = int(os.environ.get("NUM_MEMBER", "100"))
EPOCHS = int(os.environ.get("EPOCHS", "1"))
LR = float(os.environ.get("LR", "5e-5"))
SEED = int(os.environ.get("SEED", "42"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "64"))
MIN_NEW_TOKENS = int(os.environ.get("MIN_NEW_TOKENS", "0"))
GEN_TEMPERATURE = float(os.environ.get("GEN_TEMPERATURE", "0.7"))
GEN_TOP_P = float(os.environ.get("GEN_TOP_P", "0.95"))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.0"))
KL_TEMPERATURE = float(os.environ.get("KL_TEMPERATURE", "1.0"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
LORA_DROPOUT = float(os.environ.get("LORA_DROPOUT", "0.0"))
TARGET_MODULES = [x for x in os.environ.get("LORA_TARGET_MODULES", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(",") if x]
DEVICE = os.environ.get("DEVICE", "cuda:0")
DTYPE = torch.bfloat16
GRAD_CLIP_NORM = float(os.environ.get("GRAD_CLIP_NORM", "1.0"))
SAVE_EVERY_EPOCH = os.environ.get("SAVE_EVERY_EPOCH", "0").lower() in ("1", "true", "yes", "y")
SAVE_EPOCHS = {
    int(item.strip())
    for item in os.environ.get("SAVE_EPOCHS", "").split(",")
    if item.strip()
}
LR_SCHEDULER = os.environ.get("LR_SCHEDULER", "none").lower()
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "0"))
MIN_LR_RATIO = float(os.environ.get("MIN_LR_RATIO", "0.1"))
STOP_ON_DIVERGENCE = os.environ.get("STOP_ON_DIVERGENCE", "0").lower() in ("1", "true", "yes", "y")
MAX_EPOCH_LOSS_RISE = float(os.environ.get("MAX_EPOCH_LOSS_RISE", "0.25"))


def extract_prompt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        if isinstance(x.get("prompt"), str) and x["prompt"].strip():
            return x["prompt"]
        inst = x.get("instruction")
        inp = x.get("input")
        if isinstance(inst, str) and inst.strip():
            return inst.strip() + (("\n\n" + inp.strip()) if isinstance(inp, str) and inp.strip() else "")
        for k in ("question", "input", "text"):
            v = x.get(k)
            if isinstance(v, str) and v.strip():
                return v
    return ""


def load_prompts(path, n):
    data = json.load(open(path, encoding="utf-8"))
    prompts = [extract_prompt(x) for x in data]
    prompts = [p for p in prompts if p.strip()]
    if len(prompts) < n:
        raise ValueError(f"{path} has {len(prompts)} prompts < {n}")
    return prompts[:n]


def encode_prompt(tokenizer, text):
    if PROMPT_FORMAT == "chat":
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=False,
            )
            return tokenizer(rendered, return_tensors="pt")
        except Exception as exc:
            print(f"[WARN] chat template failed, fallback raw: {exc}", flush=True)
    return tokenizer(text, return_tensors="pt")


def reverse_kl_loss(student_logits, teacher_logits, valid_mask, temperature=1.0):
    min_vocab = min(student_logits.size(-1), teacher_logits.size(-1))
    temp = max(float(temperature), 1e-6)
    s_logp = F.log_softmax(student_logits[..., :min_vocab].float() / temp, dim=-1)
    t_logp = F.log_softmax(teacher_logits[..., :min_vocab].float() / temp, dim=-1)
    s_prob = s_logp.exp()
    token_kl = (s_prob * (s_logp - t_logp)).sum(-1) * (temp ** 2)
    token_kl = torch.nan_to_num(token_kl, nan=0.0, posinf=1e4, neginf=0.0)
    valid_mask = valid_mask.to(token_kl.device).bool()
    if valid_mask.sum().item() == 0:
        return token_kl.sum() * 0.0
    return (token_kl * valid_mask.float()).sum() / valid_mask.float().sum()


def forward_kl_monitor(student_logits, teacher_logits, valid_mask, temperature=1.0):
    min_vocab = min(student_logits.size(-1), teacher_logits.size(-1))
    temp = max(float(temperature), 1e-6)
    s_logp = F.log_softmax(student_logits[..., :min_vocab].float() / temp, dim=-1)
    t_logp = F.log_softmax(teacher_logits[..., :min_vocab].float() / temp, dim=-1)
    t_prob = t_logp.exp()
    token_kl = (t_prob * (t_logp - s_logp)).sum(-1) * (temp ** 2)
    token_kl = torch.nan_to_num(token_kl, nan=0.0, posinf=1e4, neginf=0.0)
    valid_mask = valid_mask.to(token_kl.device).bool()
    if valid_mask.sum().item() == 0:
        return 0.0
    return float((token_kl * valid_mask.float()).sum().item() / valid_mask.float().sum().item())


def save_lora(student, tokenizer, path, config):
    os.makedirs(path, exist_ok=True)
    student.save_pretrained(path)
    tokenizer.save_pretrained(path)
    with open(os.path.join(path, "opd_reversekl_student_traj_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def get_lr_scale(step, total_steps):
    if LR_SCHEDULER == "none":
        return 1.0
    if WARMUP_STEPS > 0 and step <= WARMUP_STEPS:
        return max(step / float(WARMUP_STEPS), 1e-8)
    decay_steps = max(total_steps - WARMUP_STEPS, 1)
    decay_step = min(max(step - WARMUP_STEPS, 0), decay_steps)
    if LR_SCHEDULER == "linear":
        progress = decay_step / float(decay_steps)
        return max(MIN_LR_RATIO, 1.0 - (1.0 - MIN_LR_RATIO) * progress)
    if LR_SCHEDULER == "cosine":
        progress = decay_step / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(MIN_LR_RATIO, MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)
    raise ValueError(f"unsupported LR_SCHEDULER={LR_SCHEDULER!r}")


def set_optimizer_lr(optimizer, scale):
    lr = LR * scale
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


random.seed(SEED)
torch.manual_seed(SEED)
Path(SAVE_ROOT).mkdir(parents=True, exist_ok=True)
Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)

if TRAJECTORY_SOURCE not in ("student", "teacher"):
    raise ValueError(f"TRAJECTORY_SOURCE must be 'student' or 'teacher', got {TRAJECTORY_SOURCE!r}")

print(f"RUN={RUN_NAME}")
print(f"student={STUDENT_PATH}")
print(f"teacher={TEACHER_PATH}")
print(f"save={SAVE_ROOT}")
total_steps = NUM_MEMBER * EPOCHS
print(
    f"N={NUM_MEMBER} epochs={EPOCHS} prompt={PROMPT_FORMAT} lr={LR} "
    f"scheduler={LR_SCHEDULER} warmup={WARMUP_STEPS} r={LORA_R} alpha={LORA_ALPHA} "
    f"max_new={MAX_NEW_TOKENS} min_new={MIN_NEW_TOKENS} kl_temp={KL_TEMPERATURE} "
    f"trajectory={TRAJECTORY_SOURCE}",
    flush=True,
)

tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER_PATH,
    torch_dtype=DTYPE,
    device_map=DEVICE,
    attn_implementation="sdpa",
    trust_remote_code=True,
).eval()
for p in teacher.parameters():
    p.requires_grad = False
base = AutoModelForCausalLM.from_pretrained(
    STUDENT_PATH,
    torch_dtype=DTYPE,
    device_map=DEVICE,
    attn_implementation="sdpa",
    trust_remote_code=True,
)
student = get_peft_model(
    base,
    LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    ),
)
student.train()
student.print_trainable_parameters()
optimizer = torch.optim.AdamW(student.parameters(), lr=LR)

prompts = load_prompts(MEMBER_DATA_PATH, NUM_MEMBER)
config = {
    "recipe": "CANONICAL OPD student trajectory + reverse KL teacher guidance",
    "objective": "student generates; optimize KL(Student||Teacher) on student-generated answer tokens",
    "training_loss": "reverse_kl_loss",
    "monitor_only": "forward_kl_monitor",
    "trajectory_source": TRAJECTORY_SOURCE,
    "student_path": STUDENT_PATH,
    "teacher_path": TEACHER_PATH,
    "member_data_path": MEMBER_DATA_PATH,
    "num_member": NUM_MEMBER,
    "epochs": EPOCHS,
    "prompt_format": PROMPT_FORMAT,
    "lr": LR,
    "lr_scheduler": LR_SCHEDULER,
    "warmup_steps": WARMUP_STEPS,
    "min_lr_ratio": MIN_LR_RATIO,
    "max_new_tokens": MAX_NEW_TOKENS,
    "min_new_tokens": MIN_NEW_TOKENS,
    "generation_temperature": GEN_TEMPERATURE,
    "generation_top_p": GEN_TOP_P,
    "repetition_penalty": REPETITION_PENALTY,
    "kl_temperature": KL_TEMPERATURE,
    "grad_clip_norm": GRAD_CLIP_NORM,
    "save_every_epoch": SAVE_EVERY_EPOCH,
    "save_epochs": sorted(SAVE_EPOCHS),
    "stop_on_divergence": STOP_ON_DIVERGENCE,
    "max_epoch_loss_rise": MAX_EPOCH_LOSS_RISE,
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "lora_dropout": LORA_DROPOUT,
    "target_modules": TARGET_MODULES,
    "save_root": SAVE_ROOT,
    "log_path": LOG_PATH,
}
with open(os.path.join(SAVE_ROOT, "run_config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

global_step = 0
epoch_mean_losses = []
for epoch in range(EPOCHS):
    random.shuffle(prompts)
    epoch_losses = []
    epoch_fwd = []
    epoch_tokens = []
    pbar = tqdm(prompts, desc=f"{RUN_NAME} epoch {epoch+1}/{EPOCHS}")
    for text in pbar:
        global_step += 1
        current_lr = set_optimizer_lr(optimizer, get_lr_scale(global_step, total_steps))
        enc = encode_prompt(tokenizer, text).to(DEVICE)
        prompt_len = enc.input_ids.shape[1]
        # OPD trajectory generation itself is not backpropagated. The default
        # uses the student's on-policy trajectory; teacher trajectory is an
        # explicit diagnostic for more member-specific reference paths.
        with torch.no_grad():
            generate_kwargs = {}
            if MIN_NEW_TOKENS > 0:
                generate_kwargs["min_new_tokens"] = MIN_NEW_TOKENS
            if REPETITION_PENALTY != 1.0:
                generate_kwargs["repetition_penalty"] = REPETITION_PENALTY
            generator = teacher if TRAJECTORY_SOURCE == "teacher" else student
            was_training = bool(getattr(generator, "training", False))
            generator.eval()
            seq = generator.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=GEN_TEMPERATURE,
                top_p=GEN_TOP_P,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **generate_kwargs,
            )
            if was_training:
                generator.train()
        # Single-prompt generation has no real padding. Some chat tokenizers set
        # pad_token_id == eos_token_id, so deriving attention from token ids can
        # accidentally mask EOS/control tokens and distort the KL target.
        attn = torch.ones_like(seq, dtype=torch.long)
        ans = seq[:, prompt_len:]
        valid = torch.ones_like(ans, dtype=torch.bool)
        if tokenizer.pad_token_id is not None and tokenizer.pad_token_id != tokenizer.eos_token_id:
            valid &= ans != tokenizer.pad_token_id
        with torch.no_grad():
            t_all = teacher(seq, attention_mask=attn).logits
        s_all = student(seq, attention_mask=attn).logits
        t_logits = t_all[:, prompt_len - 1:-1, :].contiguous()
        s_logits = s_all[:, prompt_len - 1:-1, :].contiguous()
        L = min(t_logits.size(1), s_logits.size(1), valid.size(1))
        loss = reverse_kl_loss(s_logits[:, :L, :], t_logits[:, :L, :], valid[:, :L], KL_TEMPERATURE)
        fwd = forward_kl_monitor(s_logits[:, :L, :].detach(), t_logits[:, :L, :].detach(), valid[:, :L], KL_TEMPERATURE)
        valid_tokens = int(valid[:, :L].sum().item())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite reverse-KL loss at step {global_step}: {loss.detach().item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP_NORM).detach().cpu().item())
        optimizer.step()
        loss_value = float(loss.detach().item())
        epoch_losses.append(loss_value)
        epoch_fwd.append(fwd)
        epoch_tokens.append(valid_tokens)
        rec = {
            "time": time.strftime("%F %T"),
            "run_name": RUN_NAME,
            "epoch": epoch + 1,
            "global_step": global_step,
            "total_steps": total_steps,
            "reverse_kl_loss": loss_value,
            "forward_kl_monitor": fwd,
            "valid_tokens": valid_tokens,
            "answer_tokens": int(ans.shape[1]),
            "lr": current_lr,
            "grad_norm": grad_norm,
            "kl_temperature": KL_TEMPERATURE,
            "trajectory_source": TRAJECTORY_SOURCE,
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pbar.set_postfix({"revKL": f"{rec['reverse_kl_loss']:.4f}", "fwdKLmon": f"{fwd:.4f}", "tok": valid_tokens})
    epoch_mean = float(sum(epoch_losses) / max(1, len(epoch_losses)))
    epoch_mean_losses.append(epoch_mean)
    epoch_rec = {
        "time": time.strftime("%F %T"),
        "run_name": RUN_NAME,
        "event": "epoch_summary",
        "epoch": epoch + 1,
        "reverse_kl_loss_mean": epoch_mean,
        "forward_kl_monitor_mean": float(sum(epoch_fwd) / max(1, len(epoch_fwd))),
        "valid_tokens_mean": float(sum(epoch_tokens) / max(1, len(epoch_tokens))),
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(epoch_rec, ensure_ascii=False) + "\n")
    print(
        f"Epoch {epoch+1} summary: revKL={epoch_rec['reverse_kl_loss_mean']:.6f} "
        f"fwdKL={epoch_rec['forward_kl_monitor_mean']:.6f} "
        f"tok={epoch_rec['valid_tokens_mean']:.2f}",
        flush=True,
    )
    if SAVE_EVERY_EPOCH or (epoch + 1) in SAVE_EPOCHS:
        ckpt_config = dict(config)
        ckpt_config["saved_epoch"] = epoch + 1
        ckpt_config["epoch_mean_reverse_kl_loss"] = epoch_mean
        save_lora(student, tokenizer, os.path.join(SAVE_ROOT, f"epoch_{epoch+1}"), ckpt_config)
    if STOP_ON_DIVERGENCE and len(epoch_mean_losses) >= 2:
        prev = epoch_mean_losses[-2]
        allowed = prev * (1.0 + MAX_EPOCH_LOSS_RISE)
        if epoch_mean > allowed:
            raise RuntimeError(
                f"reverse-KL epoch mean rose too much: previous={prev:.6f}, "
                f"current={epoch_mean:.6f}, allowed={allowed:.6f}"
            )
config["saved_epoch"] = EPOCHS
config["epoch_mean_reverse_kl_losses"] = epoch_mean_losses
save_lora(student, tokenizer, os.path.join(SAVE_ROOT, "final"), config)
print("Saved final", os.path.join(SAVE_ROOT, "final"), flush=True)
