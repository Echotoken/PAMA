#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained full-vocabulary white-box five-signal auditor.

Signals are calibrated Zlib, calibrated Min-k, student drift (SD), teacher
alignment gain (TAG), and teacher-aligned entropy-gap gain (TAEG). Logistic
regression fusion is evaluated with repeated out-of-fold predictions.
"""

import argparse
import json
import math
import os
import random
import time
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def patch_dynamic_cache_compat():
    try:
        from transformers.cache_utils import DynamicCache
    except Exception:
        return
    if hasattr(DynamicCache, "from_legacy_cache"):
        return

    @classmethod
    def from_legacy_cache(cls, past_key_values=None, *args, **kwargs):
        cache = cls()
        if past_key_values is None:
            return cache
        for layer_idx, layer_cache in enumerate(past_key_values):
            if layer_cache is None or len(layer_cache) < 2:
                continue
            cache.update(layer_cache[0], layer_cache[1], layer_idx)
        return cache

    DynamicCache.from_legacy_cache = from_legacy_cache


patch_dynamic_cache_compat()


def disable_model_cache(model):
    for target in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        if target is None:
            continue
        config = getattr(target, "config", None)
        if config is not None:
            config.use_cache = False
        generation_config = getattr(target, "generation_config", None)
        if generation_config is not None:
            generation_config.use_cache = False
    return model

from five_signal_logreg import evaluate_and_write


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
PROMPT_KEYS = ["problem", "prompt", "question", "query", "text", "input"]
EPS = 1e-12


def normalize_np(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.maximum(x, EPS)
    total = float(x.sum())
    if not np.isfinite(total) or total <= 0:
        return np.ones_like(x) / max(1, len(x))
    return x / total


def kl_np(p, q):
    p = normalize_np(p)
    q = normalize_np(q)
    return float(np.sum(p * (np.log(p + EPS) - np.log(q + EPS))))


def ent_np(p):
    p = normalize_np(p)
    return float(-np.sum(p * np.log(p + EPS)))


def exact_group_dist_np(probs, ids):
    if len(ids) == 0:
        return np.array([1.0], dtype=np.float64)
    vals = probs[np.asarray(ids, dtype=np.int64)]
    other = max(0.0, 1.0 - float(vals.sum()))
    return normalize_np(np.concatenate([vals.astype(np.float64), [other]]))


def teacher_group_dist_np(top_vals):
    other = max(0.0, 1.0 - float(np.sum(top_vals)))
    return normalize_np(np.concatenate([np.asarray(top_vals, dtype=np.float64), [other]]))


def teacher_union_imputed_dist_np(top_ids, top_vals, union_ids):
    known = {int(i): float(v) for i, v in zip(top_ids, top_vals)}
    tail = max(0.0, 1.0 - float(np.sum(top_vals)))
    kth = float(top_vals[-1]) if len(top_vals) else 0.0
    missing = [int(t) for t in union_ids if int(t) not in known]
    per = min(kth, tail / (len(missing) + 1.0)) if missing else 0.0
    vals = []
    missing_total = 0.0
    for tok in union_ids:
        tok = int(tok)
        if tok in known:
            vals.append(known[tok])
        else:
            vals.append(per)
            missing_total += per
    other = max(0.0, tail - missing_total)
    return normalize_np(np.concatenate([np.asarray(vals, dtype=np.float64), [other]]))


def adaptive_topk_features_for_one(p0_tokens, p1_tokens, pt_tokens, valid_mask, topks):
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0 or not topks:
        return {}
    accum = {}

    def add(name, value):
        if np.isfinite(value):
            accum.setdefault(name, []).append(float(value))

    for pos in valid_idx:
        p0 = p0_tokens[pos]
        p1 = p1_tokens[pos]
        pt = pt_tokens[pos]
        for k in topks:
            k = min(int(k), len(pt))
            if k <= 0:
                continue
            t_ids = np.argpartition(-pt, k - 1)[:k]
            t_ids = t_ids[np.argsort(-pt[t_ids])]
            t_vals = pt[t_ids]

            d_t = teacher_group_dist_np(t_vals)
            d0 = exact_group_dist_np(p0, t_ids)
            d1 = exact_group_dist_np(p1, t_ids)
            prefix = f"top{k}_group"
            add(f"{prefix}_student_drift", kl_np(d1, d0))
            add(f"{prefix}_teacher_align_reverse", kl_np(d0, d_t) - kl_np(d1, d_t))
            add(f"{prefix}_teacher_align_forward", kl_np(d_t, d0) - kl_np(d_t, d1))
            add(f"{prefix}_entropy_drop", ent_np(d0) - ent_np(d1))
            add(
                f"{prefix}_entropy_teacher_gap_gain",
                abs(ent_np(d0) - ent_np(d_t)) - abs(ent_np(d1) - ent_np(d_t)),
            )

            s1_ids = np.argpartition(-p1, k - 1)[:k]
            union_ids = np.array(sorted(set(map(int, t_ids)).union(set(map(int, s1_ids)))), dtype=np.int64)
            d_tu = teacher_union_imputed_dist_np(t_ids, t_vals, union_ids)
            d0u = exact_group_dist_np(p0, union_ids)
            d1u = exact_group_dist_np(p1, union_ids)
            prefix = f"top{k}_unionimp"
            add(f"{prefix}_student_drift", kl_np(d1u, d0u))
            add(f"{prefix}_teacher_align_reverse", kl_np(d0u, d_tu) - kl_np(d1u, d_tu))
            add(f"{prefix}_teacher_align_forward", kl_np(d_tu, d0u) - kl_np(d_tu, d1u))
            add(f"{prefix}_entropy_drop", ent_np(d0u) - ent_np(d1u))
            add(
                f"{prefix}_entropy_teacher_gap_gain",
                abs(ent_np(d0u) - ent_np(d_tu)) - abs(ent_np(d1u) - ent_np(d_tu)),
            )
    # This function already averages token positions for one rollout. The
    # prompt-level aggregator appends `_mean` when averaging rollouts.
    return {name: finite_mean(vals) for name, vals in accum.items()}



def load_json_prompts(path, limit=None, sample_seed=None):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as document_error:
        obj = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj.append(json.loads(line))
            except json.JSONDecodeError as line_error:
                raise ValueError(
                    f"Invalid JSON or JSONL at {path}:{line_number}: {line_error.msg}"
                ) from line_error
        if not obj:
            raise ValueError(f"Expected a non-empty JSON list or JSONL file: {path}") from document_error

    if not isinstance(obj, list):
        raise ValueError(f"Expected a JSON list or JSONL records: {path}")

    prompts, metas = [], []
    for i, item in enumerate(obj):
        if isinstance(item, str):
            text = item.strip()
            meta = {"row_id": i}
        elif isinstance(item, dict):
            text = next(
                (
                    str(item[key]).strip()
                    for key in PROMPT_KEYS
                    if key in item and item[key] is not None and str(item[key]).strip()
                ),
                None,
            )
            if text is None:
                text = next(
                    (str(value).strip() for value in item.values() if isinstance(value, str) and value.strip()),
                    str(item),
                )
            meta = item.get("meta", {})
            if not isinstance(meta, dict):
                meta = {"meta_raw": str(meta)}
            meta = dict(meta)
            meta["json_row_id"] = i
        else:
            text = str(item).strip()
            meta = {"row_id": i}

        if len(text) >= 5:
            prompts.append(text)
            metas.append(meta)

    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if len(prompts) < limit:
            raise ValueError(f"{path} has {len(prompts)} valid prompts < requested {limit}")
        if len(prompts) > limit:
            rng = random.Random(sample_seed)
            selected = rng.sample(range(len(prompts)), limit)
            prompts = [prompts[index] for index in selected]
            metas = [metas[index] for index in selected]
    return prompts, metas




def ensure_tokenizer_vocab(model, tokenizer, label):
    emb = model.get_input_embeddings()
    if tokenizer is not None and emb is not None and len(tokenizer) > emb.num_embeddings:
        print(f"resize_token_embeddings[{label}]: {emb.num_embeddings} -> {len(tokenizer)}", flush=True)
        model.resize_token_embeddings(len(tokenizer))
    return model

def load_model(path, dtype, device_index, tokenizer=None):
    kwargs = {
        "torch_dtype": dtype,
        "device_map": {"": device_index},
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="sdpa", **kwargs)
    except Exception as exc:
        print(f"[WARN] SDPA load failed for {path}: {exc!r}")
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model = ensure_tokenizer_vocab(model, tokenizer, path)
    disable_model_cache(model)
    model.eval()
    return model


def encode_prompt(tokenizer, prompt, prompt_format, device):
    if prompt_format == "chat":
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        return {key: value.to(device) for key, value in encoded.items()}

    encoded = tokenizer(prompt, return_tensors="pt", padding=False)
    return {key: value.to(device) for key, value in encoded.items()}


def encode_prompt_batch(tokenizer, prompts, prompt_format, device):
    if prompt_format == "chat":
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        encoded = tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
    else:
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    return {key: value.to(device) for key, value in encoded.items()}


def finite_mean(values):
    values = [float(x) for x in values if np.isfinite(x)]
    return float(np.mean(values)) if values else float("nan")


def finite_std(values):
    values = [float(x) for x in values if np.isfinite(x)]
    return float(np.std(values, ddof=0)) if values else float("nan")


def masked_mean(tensor, mask):
    values = tensor[mask]
    return float(values.mean().item()) if values.numel() else float("nan")


def batch_masked_mean(tensor, mask):
    mask_float = mask.float()
    counts = mask_float.sum(dim=-1)
    values = (tensor * mask_float).sum(dim=-1) / counts.clamp_min(1.0)
    values = values.masked_fill(counts.eq(0), float("nan"))
    return values


def prompt_nll(student, encoded):
    input_ids = encoded["input_ids"]
    if input_ids.shape[1] < 2:
        return float("nan")
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    with torch.inference_mode():
        logits = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    valid = attention_mask[:, 1:].bool()
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return masked_mean(nll, valid)


def prompt_nll_batch(student, encoded):
    input_ids = encoded["input_ids"]
    if input_ids.shape[1] < 2:
        return [float("nan")] * input_ids.shape[0]
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    with torch.inference_mode():
        logits = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    valid = attention_mask[:, 1:].bool()
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return batch_masked_mean(nll, valid).detach().cpu().tolist()


def normalize_token_ids(token_ids):
    if token_ids is None:
        return []
    if isinstance(token_ids, int):
        return [token_ids]
    return [int(x) for x in token_ids]


@torch.inference_mode()
def score_one_rollout(ids, prompt_len, tokenizer, student, teacher):
    answer_ids = ids[:, prompt_len:]
    if answer_ids.numel() == 0:
        return None

    valid = torch.ones_like(answer_ids, dtype=torch.bool)
    if tokenizer.pad_token_id is not None:
        valid &= answer_ids.ne(tokenizer.pad_token_id)
    eos_ids = set(normalize_token_ids(student.generation_config.eos_token_id))
    for eos_id in eos_ids:
        valid &= answer_ids.ne(eos_id)
    if not bool(valid.any()):
        return None

    attention_mask = torch.ones_like(ids, dtype=torch.long)
    if tokenizer.pad_token_id is not None:
        attention_mask = ids.ne(tokenizer.pad_token_id).long()

    teacher_all = teacher(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
    s1_all = student(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
    with student.disable_adapter():
        s0_all = student(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits

    teacher_logits = teacher_all[:, prompt_len - 1 : -1, :]
    s1_logits = s1_all[:, prompt_len - 1 : -1, :]
    s0_logits = s0_all[:, prompt_len - 1 : -1, :]

    length = min(teacher_logits.size(1), s1_logits.size(1), s0_logits.size(1), valid.size(1))
    vocab = min(teacher_logits.size(-1), s1_logits.size(-1), s0_logits.size(-1))
    teacher_logits = teacher_logits[:, :length, :vocab].float()
    s1_logits = s1_logits[:, :length, :vocab].float()
    s0_logits = s0_logits[:, :length, :vocab].float()
    valid = valid[:, :length]

    t_logp = F.log_softmax(teacher_logits, dim=-1)
    s1_logp = F.log_softmax(s1_logits, dim=-1)
    s0_logp = F.log_softmax(s0_logits, dim=-1)
    t_p = t_logp.exp()
    s1_p = s1_logp.exp()
    s0_p = s0_logp.exp()

    kl_s1_s0 = torch.sum(s1_p * (s1_logp - s0_logp), dim=-1)
    kl_s0_t = torch.sum(s0_p * (s0_logp - t_logp), dim=-1)
    kl_s1_t = torch.sum(s1_p * (s1_logp - t_logp), dim=-1)
    kl_t_s0 = torch.sum(t_p * (t_logp - s0_logp), dim=-1)
    kl_t_s1 = torch.sum(t_p * (t_logp - s1_logp), dim=-1)
    h_s0 = -torch.sum(s0_p * s0_logp, dim=-1)
    h_s1 = -torch.sum(s1_p * s1_logp, dim=-1)
    h_t = -torch.sum(t_p * t_logp, dim=-1)

    tensors = [kl_s1_s0, kl_s0_t, kl_s1_t, kl_t_s0, kl_t_s1, h_s0, h_s1, h_t]
    tensors = [torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=0.0) for x in tensors]
    (
        kl_s1_s0,
        kl_s0_t,
        kl_s1_t,
        kl_t_s0,
        kl_t_s1,
        h_s0,
        h_s1,
        h_t,
    ) = tensors

    drift = masked_mean(kl_s1_s0, valid)
    reverse_align = masked_mean(kl_s0_t, valid) - masked_mean(kl_s1_t, valid)
    forward_align = masked_mean(kl_t_s0, valid) - masked_mean(kl_t_s1, valid)
    entropy_drop = masked_mean(h_s0, valid) - masked_mean(h_s1, valid)
    teacher_gap_gain = masked_mean(torch.abs(h_s0 - h_t) - torch.abs(h_s1 - h_t), valid)

    return {
        "answer_tokens": int(valid.sum().item()),
        "student_drift": drift,
        "kl_s0_t": masked_mean(kl_s0_t, valid),
        "kl_s1_t": masked_mean(kl_s1_t, valid),
        "teacher_align_reverse": reverse_align,
        "kl_t_s0": masked_mean(kl_t_s0, valid),
        "kl_t_s1": masked_mean(kl_t_s1, valid),
        "teacher_align_forward": forward_align,
        "teacher_directed_ratio_reverse": reverse_align / (drift + EPS),
        "entropy_s0": masked_mean(h_s0, valid),
        "entropy_s1": masked_mean(h_s1, valid),
        "entropy_t": masked_mean(h_t, valid),
        "entropy_drop": entropy_drop,
        "entropy_teacher_gap_gain": teacher_gap_gain,
    }


@torch.inference_mode()
def score_rollout_batch(
    ids,
    prompt_len,
    tokenizer,
    student,
    teacher,
    topks=None,
    min_k_fraction=0.05,
):
    answer_ids = ids[:, prompt_len:]
    if answer_ids.numel() == 0:
        return []

    valid = torch.ones_like(answer_ids, dtype=torch.bool)
    if tokenizer.pad_token_id is not None:
        valid &= answer_ids.ne(tokenizer.pad_token_id)
    eos_ids = set(normalize_token_ids(student.generation_config.eos_token_id))
    for eos_id in eos_ids:
        valid &= answer_ids.ne(eos_id)

    attention_mask = torch.ones_like(ids, dtype=torch.long)
    if tokenizer.pad_token_id is not None:
        attention_mask = ids.ne(tokenizer.pad_token_id).long()

    teacher_all = teacher(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
    s1_all = student(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits
    with student.disable_adapter():
        s0_all = student(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits

    teacher_logits = teacher_all[:, prompt_len - 1 : -1, :]
    s1_logits = s1_all[:, prompt_len - 1 : -1, :]
    s0_logits = s0_all[:, prompt_len - 1 : -1, :]
    length = min(teacher_logits.size(1), s1_logits.size(1), s0_logits.size(1), valid.size(1))
    vocab = min(teacher_logits.size(-1), s1_logits.size(-1), s0_logits.size(-1))
    teacher_logits = teacher_logits[:, :length, :vocab].float()
    s1_logits = s1_logits[:, :length, :vocab].float()
    s0_logits = s0_logits[:, :length, :vocab].float()
    valid = valid[:, :length]
    answer_ids = answer_ids[:, :length]
    valid &= answer_ids.lt(vocab)

    t_logp = F.log_softmax(teacher_logits, dim=-1)
    s1_logp = F.log_softmax(s1_logits, dim=-1)
    s0_logp = F.log_softmax(s0_logits, dim=-1)
    t_p = t_logp.exp()
    s1_p = s1_logp.exp()
    s0_p = s0_logp.exp()
    safe_targets = answer_ids.clamp(min=0, max=vocab - 1)
    token_logp_s1 = s1_logp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    token_logp_s0 = s0_logp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)

    tensors = [
        torch.sum(s1_p * (s1_logp - s0_logp), dim=-1),
        torch.sum(s0_p * (s0_logp - t_logp), dim=-1),
        torch.sum(s1_p * (s1_logp - t_logp), dim=-1),
        torch.sum(t_p * (t_logp - s0_logp), dim=-1),
        torch.sum(t_p * (t_logp - s1_logp), dim=-1),
        -torch.sum(s0_p * s0_logp, dim=-1),
        -torch.sum(s1_p * s1_logp, dim=-1),
        -torch.sum(t_p * t_logp, dim=-1),
    ]
    tensors = [torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=0.0) for x in tensors]
    teacher_gap_gain = batch_masked_mean(
        torch.abs(tensors[5] - tensors[7]) - torch.abs(tensors[6] - tensors[7]),
        valid,
    )
    means = [batch_masked_mean(x, valid) for x in tensors]
    (
        drift,
        kl_s0_t,
        kl_s1_t,
        kl_t_s0,
        kl_t_s1,
        h_s0,
        h_s1,
        h_t,
    ) = means

    reverse_align = kl_s0_t - kl_s1_t
    forward_align = kl_t_s0 - kl_t_s1
    entropy_drop = h_s0 - h_s1
    answer_tokens = valid.sum(dim=-1)

    rows = []
    for index in range(ids.size(0)):
        if int(answer_tokens[index].item()) == 0:
            rows.append(None)
            continue
        valid_index = valid[index]
        lp1 = token_logp_s1[index][valid_index]
        lp0 = token_logp_s0[index][valid_index]
        token_count = int(lp1.numel())
        k_count = max(1, int(math.ceil(min_k_fraction * token_count)))
        min_k_s1 = torch.topk(lp1, k_count, largest=False).values.mean()
        min_k_s0 = torch.topk(lp0, k_count, largest=False).values.mean()
        likelihood_ratio_sum = (lp1 - lp0).sum()
        answer_token_ids = answer_ids[index][valid_index].detach().cpu().tolist()
        answer_text = tokenizer.decode(answer_token_ids, skip_special_tokens=True)
        compressed_length = max(1, len(zlib.compress(answer_text.encode("utf-8"))))
        extra_features = {}
        if topks:
            valid_np = valid[index].detach().cpu().numpy().astype(bool)
            p0_np = s0_p[index].detach().cpu().numpy().astype(np.float64)
            p1_np = s1_p[index].detach().cpu().numpy().astype(np.float64)
            pt_np = t_p[index].detach().cpu().numpy().astype(np.float64)
            extra_features = adaptive_topk_features_for_one(p0_np, p1_np, pt_np, valid_np, topks)
        row = {
                "answer_tokens": int(answer_tokens[index].item()),
                "zlib_calibrated": float((likelihood_ratio_sum / compressed_length).item()),
                "min_k5_calibrated": float((min_k_s1 - min_k_s0).item()),
                "min_k5_s1": float(min_k_s1.item()),
                "min_k5_s0": float(min_k_s0.item()),
                "likelihood_ratio_sum": float(likelihood_ratio_sum.item()),
                "compressed_answer_bytes": int(compressed_length),
                "student_drift": float(drift[index].item()),
                "kl_s0_t": float(kl_s0_t[index].item()),
                "kl_s1_t": float(kl_s1_t[index].item()),
                "teacher_align_reverse": float(reverse_align[index].item()),
                "kl_t_s0": float(kl_t_s0[index].item()),
                "kl_t_s1": float(kl_t_s1[index].item()),
                "teacher_align_forward": float(forward_align[index].item()),
                "teacher_directed_ratio_reverse": float(
                    (reverse_align[index] / (drift[index] + EPS)).item()
                ),
                "entropy_s0": float(h_s0[index].item()),
                "entropy_s1": float(h_s1[index].item()),
                "entropy_t": float(h_t[index].item()),
                "entropy_drop": float(entropy_drop[index].item()),
                "entropy_teacher_gap_gain": float(teacher_gap_gain[index].item()),
            }
        row.update(extra_features)
        rows.append(row)
    return rows


def aggregate_rollout_rows(rollout_rows, prompt_nll_value):
    rollout_rows = [row for row in rollout_rows if row is not None]
    result = {
        "prompt_nll_s1": float(prompt_nll_value),
        "n_rollouts_used": len(rollout_rows),
    }
    if not rollout_rows:
        return result
    rollout_df = pd.DataFrame(rollout_rows)
    for column in rollout_df.columns:
        values = rollout_df[column].to_numpy(dtype=float)
        result[f"{column}_mean"] = finite_mean(values)
        result[f"{column}_std"] = finite_std(values)
    return result


def generate_audit_rollouts(
    student,
    encoded,
    args,
    generation_eos,
    pad_token_id,
    rollout_source,
):
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_return_sequences": args.num_rollouts,
        "pad_token_id": pad_token_id,
        "eos_token_id": generation_eos or None,
        "use_cache": False,
    }
    if rollout_source == "s0":
        with student.disable_adapter():
            return student.generate(**encoded, **generation_kwargs)
    if rollout_source == "s1":
        return student.generate(**encoded, **generation_kwargs)
    raise ValueError(f"unsupported rollout_source={rollout_source!r}")


def merge_paper_context_features(pre_features, post_features):
    """Use pre-student contexts except for SD, which follows Eq. (3)."""
    result = dict(pre_features)
    for key, value in post_features.items():
        if key.startswith("student_drift_") or "_student_drift_" in key:
            result[key] = value

    pre_count = int(pre_features.get("n_rollouts_used", 0))
    post_count = int(post_features.get("n_rollouts_used", 0))
    result["n_rollouts_pre_used"] = pre_count
    result["n_rollouts_post_used"] = post_count
    result["n_rollouts_used"] = min(pre_count, post_count)
    return result


@torch.inference_mode()
def extract_prompt_features(prompt, tokenizer, student, teacher, args, device):
    encoded = encode_prompt(tokenizer, prompt, args.prompt_format, device)
    prompt_len = int(encoded["input_ids"].shape[1])
    nll = prompt_nll(student, encoded)

    generation_eos = normalize_token_ids(student.generation_config.eos_token_id)
    if not generation_eos:
        generation_eos = normalize_token_ids(tokenizer.eos_token_id)

    pre_generated = generate_audit_rollouts(
        student,
        encoded,
        args,
        generation_eos,
        tokenizer.pad_token_id,
        rollout_source="s0",
    )
    pre_rows = score_rollout_batch(
        pre_generated,
        prompt_len,
        tokenizer,
        student,
        teacher,
        args.adaptive_topks,
        args.min_k_fraction,
    )
    del pre_generated
    torch.cuda.empty_cache()

    post_generated = generate_audit_rollouts(
        student,
        encoded,
        args,
        generation_eos,
        tokenizer.pad_token_id,
        rollout_source="s1",
    )
    post_rows = score_rollout_batch(
        post_generated,
        prompt_len,
        tokenizer,
        student,
        teacher,
        args.adaptive_topks,
        args.min_k_fraction,
    )
    del post_generated
    torch.cuda.empty_cache()

    return merge_paper_context_features(
        aggregate_rollout_rows(pre_rows, nll),
        aggregate_rollout_rows(post_rows, nll),
    )


@torch.inference_mode()
def extract_prompt_features_batch(prompts, tokenizer, student, teacher, args, device):
    encoded = encode_prompt_batch(tokenizer, prompts, args.prompt_format, device)
    prompt_width = int(encoded["input_ids"].shape[1])
    nll_values = prompt_nll_batch(student, encoded)

    generation_eos = normalize_token_ids(student.generation_config.eos_token_id)
    if not generation_eos:
        generation_eos = normalize_token_ids(tokenizer.eos_token_id)
    pre_generated = generate_audit_rollouts(
        student,
        encoded,
        args,
        generation_eos,
        tokenizer.pad_token_id,
        rollout_source="s0",
    )
    pre_scored_rows = score_rollout_batch(
        pre_generated,
        prompt_width,
        tokenizer,
        student,
        teacher,
        args.adaptive_topks,
        args.min_k_fraction,
    )
    del pre_generated
    torch.cuda.empty_cache()

    post_generated = generate_audit_rollouts(
        student,
        encoded,
        args,
        generation_eos,
        tokenizer.pad_token_id,
        rollout_source="s1",
    )
    post_scored_rows = score_rollout_batch(
        post_generated,
        prompt_width,
        tokenizer,
        student,
        teacher,
        args.adaptive_topks,
        args.min_k_fraction,
    )
    del post_generated
    expected = len(prompts) * args.num_rollouts
    if len(pre_scored_rows) != expected:
        raise RuntimeError(
            f"pre-rollout row count mismatch: {len(pre_scored_rows)} != {expected}"
        )
    if len(post_scored_rows) != expected:
        raise RuntimeError(
            f"post-rollout row count mismatch: {len(post_scored_rows)} != {expected}"
        )

    results = []
    for prompt_index, nll in enumerate(nll_values):
        start = prompt_index * args.num_rollouts
        end = start + args.num_rollouts
        pre_features = aggregate_rollout_rows(pre_scored_rows[start:end], nll)
        post_features = aggregate_rollout_rows(post_scored_rows[start:end], nll)
        results.append(merge_paper_context_features(pre_features, post_features))
    torch.cuda.empty_cache()
    return results


def plot_metrics(metrics, output):
    shown = metrics[metrics["metric_type"] == "five_signal_logreg_oof"].copy()
    shown = shown.sort_values("tpr_at_fpr_0.01")
    positions = np.arange(len(shown))
    height = 0.36
    fig, axis = plt.subplots(figsize=(10, max(3.8, 0.45 * len(shown) + 1.6)))
    axis.barh(
        positions - height / 2,
        shown["tpr_at_fpr_0.01"],
        height=height,
        color="#2A6FDB",
        label="TPR @ 1% FPR",
    )
    axis.barh(
        positions + height / 2,
        shown["tpr_at_fpr_0.05"],
        height=height,
        color="#2F855A",
        label="TPR @ 5% FPR",
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(shown["feature"])
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("True positive rate")
    axis.set_title("Five-signal audit at low false-positive rates")
    axis.legend(frameon=False)
    axis.grid(axis="x", alpha=0.25)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=250, bbox_inches="tight")
    fig.savefig(str(output).replace(".png", ".svg"), bbox_inches="tight")
    fig.savefig(str(output).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_id", required=True)
    parser.add_argument("--member_path", required=True)
    parser.add_argument("--non_member_path", required=True)
    parser.add_argument("--student_path", required=True)
    parser.add_argument("--teacher_path", required=True)
    parser.add_argument("--s1_lora_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prompt_format", choices=["raw", "chat"], default="raw")
    parser.add_argument("--limit_per_split", type=int)
    parser.add_argument("--num_rollouts", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--adaptive_topks", default="", help="White-box mode keeps this empty; top-k projections are handled by the gray-box script.")
    parser.add_argument("--min_k_fraction", type=float, default=0.05)
    parser.add_argument("--logreg_repeats", type=int, default=5)
    parser.add_argument("--logreg_folds", type=int, default=5)
    parser.add_argument("--logreg_c", type=float, default=1.0)
    parser.add_argument("--device_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_every", type=int, default=10)
    parser.add_argument("--prompt_batch_size", type=int, default=1)
    args = parser.parse_args()
    args.context_protocol = "pre contexts for Zlib/Min-K/TAG/TAEG; post contexts for SD"
    args.adaptive_topks = [int(x) for x in str(args.adaptive_topks).split(",") if str(x).strip()]
    if not 0.0 < args.min_k_fraction <= 1.0:
        raise ValueError("--min_k_fraction must be in (0, 1]")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for path in [
        args.member_path,
        args.non_member_path,
        args.student_path,
        args.teacher_path,
        args.s1_lora_path,
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir)
    resume_candidates = []
    for partial in out_root.glob(f"rollout_{args.data_id}_*/features.partial.csv"):
        if (partial.parent / "five_signal_metrics.csv").exists():
            continue
        try:
            n_rows = len(pd.read_csv(partial, usecols=["idx"]))
        except Exception:
            try:
                n_rows = len(pd.read_csv(partial))
            except Exception:
                n_rows = -1
        if n_rows > 0:
            resume_candidates.append((n_rows, partial.stat().st_mtime, partial))
    if resume_candidates:
        _, _, partial = max(resume_candidates, key=lambda item: (item[0], item[1]))
        output = partial.parent
        output.mkdir(parents=True, exist_ok=True)
        print(f"[RESUME] using partial {partial}", flush=True)
    else:
        output = out_root / f"rollout_{args.data_id}_{timestamp}"
        output.mkdir(parents=True, exist_ok=False)
    with open(output / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    member_prompts, member_meta = load_json_prompts(
        args.member_path,
        args.limit_per_split,
        sample_seed=args.seed,
    )
    nonmember_prompts, nonmember_meta = load_json_prompts(
        args.non_member_path,
        args.limit_per_split,
        sample_seed=args.seed,
    )
    prompts = member_prompts + nonmember_prompts
    labels = [1] * len(member_prompts) + [0] * len(nonmember_prompts)
    metas = member_meta + nonmember_meta

    device = f"cuda:{args.device_index}"
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.student_path, trust_remote_code=True)
    tokenizer_config_path = Path(args.student_path) / "tokenizer_config.json"
    if tokenizer_config_path.exists():
        tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
        expected_special_ids = {
            item["content"]: int(token_id)
            for token_id, item in tokenizer_config.get("added_tokens_decoder", {}).items()
            if item.get("special") and item.get("content")
        }
        mismatched_special_ids = {
            token: (expected_id, tokenizer.convert_tokens_to_ids(token))
            for token, expected_id in expected_special_ids.items()
            if tokenizer.convert_tokens_to_ids(token) != expected_id
        }
        if mismatched_special_ids:
            auto_map = tokenizer_config.get("auto_map", {}).get("AutoTokenizer")
            slow_tokenizer_ref = auto_map[0] if isinstance(auto_map, list) else None
            if not slow_tokenizer_ref:
                raise RuntimeError(
                    "Tokenizer special-token IDs disagree with tokenizer_config.json: "
                    f"{mismatched_special_ids}"
                )
            tokenizer_class = get_class_from_dynamic_module(
                slow_tokenizer_ref, args.student_path
            )
            tokenizer = tokenizer_class.from_pretrained(args.student_path)
            remaining_mismatches = {
                token: (expected_id, tokenizer.convert_tokens_to_ids(token))
                for token, expected_id in expected_special_ids.items()
                if tokenizer.convert_tokens_to_ids(token) != expected_id
            }
            if remaining_mismatches:
                raise RuntimeError(
                    "Slow tokenizer still has incorrect special-token IDs: "
                    f"{remaining_mismatches}"
                )
            print(
                "[tokenizer] fast tokenizer remapped configured special-token IDs; "
                f"using {slow_tokenizer_ref}"
            )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading student base...")
    base = load_model(args.student_path, dtype, args.device_index, tokenizer)
    print("Loading S1 LoRA...")
    student = PeftModel.from_pretrained(base, args.s1_lora_path, is_trainable=False)
    disable_model_cache(student)
    student.eval()
    print("Loading teacher...")
    teacher = load_model(args.teacher_path, dtype, args.device_index, tokenizer)
    teacher.eval()
    print(
        json.dumps(
            {
                "output": str(output),
                "member": len(member_prompts),
                "non_member": len(nonmember_prompts),
                "prompt_format": args.prompt_format,
                "num_rollouts": args.num_rollouts,
                "max_new_tokens": args.max_new_tokens,
                "context_protocol": args.context_protocol,
                "rollouts_per_context_source": args.num_rollouts,
                "total_rollouts_per_prompt": 2 * args.num_rollouts,
                "generation_eos": normalize_token_ids(student.generation_config.eos_token_id),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    rows = []
    failures = []
    processed = 0
    partial_path = output / "features.partial.csv"
    failures_path = output / "failures.partial.json"
    if partial_path.exists():
        try:
            partial_frame = pd.read_csv(partial_path)
            rows = partial_frame.to_dict(orient="records")
            if "idx" in partial_frame.columns and len(partial_frame):
                processed = max(processed, int(partial_frame["idx"].max()) + 1)
            else:
                processed = max(processed, len(rows))
            print(f"[RESUME] loaded {len(rows)} feature rows from {partial_path}; processed={processed}", flush=True)
        except Exception as exc:
            print(f"[WARN] failed to load partial features {partial_path}: {exc!r}", flush=True)
            rows = []
            processed = 0
    if failures_path.exists():
        try:
            failures = json.load(open(failures_path, encoding="utf-8"))
            failure_indices = [int(item.get("idx", -1)) for item in failures if str(item.get("idx", "")).lstrip("-").isdigit()]
            if failure_indices:
                processed = max(processed, max(failure_indices) + 1)
            print(f"[RESUME] loaded {len(failures)} failures from {failures_path}; processed={processed}", flush=True)
        except Exception as exc:
            print(f"[WARN] failed to load partial failures {failures_path}: {exc!r}", flush=True)
            failures = []
    processed = min(processed, len(prompts))
    progress = tqdm(total=len(prompts), initial=processed, desc=args.data_id)
    for batch_start in range(0, len(prompts), args.prompt_batch_size):
        batch_end = min(len(prompts), batch_start + args.prompt_batch_size)
        if batch_end <= processed:
            continue
        effective_start = max(batch_start, processed)
        batch_prompts = prompts[effective_start:batch_end]
        try:
            batch_features = extract_prompt_features_batch(
                batch_prompts,
                tokenizer,
                student,
                teacher,
                args,
                device,
            )
        except Exception as batch_exc:
            print(f"[WARN] batch {batch_start}:{batch_end} failed, falling back per prompt: {batch_exc!r}")
            batch_features = []
            for prompt in batch_prompts:
                try:
                    batch_features.append(
                        extract_prompt_features(prompt, tokenizer, student, teacher, args, device)
                    )
                except Exception as exc:
                    batch_features.append(exc)

        for offset, features_or_error in enumerate(batch_features):
            index = effective_start + offset
            prompt = prompts[index]
            label = labels[index]
            meta = metas[index]
            if isinstance(features_or_error, Exception):
                failures.append(
                    {
                        "idx": index,
                        "label": label,
                        "error": repr(features_or_error),
                        "prompt": prompt[:300],
                    }
                )
                print(f"[ERROR] idx={index}: {features_or_error!r}")
                continue
            if features_or_error.get("n_rollouts_used", 0) == 0:
                failures.append(
                    {
                        "idx": index,
                        "label": label,
                        "error": "no valid rollouts",
                        "prompt": prompt[:300],
                    }
                )
                continue
            row = {
                "idx": index,
                "label": label,
                "split": "member" if label else "non_member",
                "prompt": prompt,
            }
            for key, value in meta.items():
                row[f"meta_{key}"] = value
            row.update(features_or_error)
            rows.append(row)

        processed = batch_end
        progress.update(len(batch_prompts))
        if args.checkpoint_every and (
            processed % args.checkpoint_every == 0 or processed == len(prompts)
        ):
            pd.DataFrame(rows).to_csv(output / "features.partial.csv", index=False)
            with open(output / "failures.partial.json", "w", encoding="utf-8") as f:
                json.dump(failures, f, ensure_ascii=False, indent=2)
    progress.close()

    features = pd.DataFrame(rows)
    features.to_csv(output / "features.csv", index=False)
    scored_features, metrics, coefficient_summary = evaluate_and_write(
        features.copy(),
        output,
        seed=args.seed,
        repeats=args.logreg_repeats,
        folds=args.logreg_folds,
        c_value=args.logreg_c,
    )
    metrics.to_csv(output / "metrics.csv", index=False)
    with open(output / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "output": str(output),
                "num_rows": len(features),
                "num_failures": len(failures),
                "metrics": metrics.replace({np.nan: None}).to_dict(orient="records"),
                "coefficient_summary": coefficient_summary.replace({np.nan: None}).to_dict(orient="records"),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(output / "failures.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)
    plot_metrics(metrics, output / "low_fpr_tpr_summary.png")
    print("\n=== FIVE-SIGNAL LOGISTIC-REGRESSION METRICS ===")
    shown = metrics[metrics["metric_type"] == "five_signal_logreg_oof"]
    columns = [
        "feature",
        "auc",
        "tpr_at_fpr_0.01",
        "tpr_at_fpr_0.05",
        "best_balanced_acc",
        "n",
    ]
    print(shown[columns].to_string(index=False))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
