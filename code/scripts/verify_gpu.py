"""GPU readiness checks with synthetic tokens and ZERO optimizer updates.

Uses the frozen formal model configurations and actual prepared vocabularies.
No real sentence is passed through a model. Checkpoints are smoke-test artifacts
under outputs/engineering, never formal runs or resumable experiment results.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import traceback

# Set before any CUDA context or matmul is created, as in the training utility.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from checkpoint import (capture_rng_state, load_checkpoint, restore_rng_state,
                        save_checkpoint, validate_compatibility)
from data import BOS, EOS, PAD, load_prepared
from models import build_model, parameter_counts
from sampler import StatefulBatchSampler
from utils import ROOT, file_sha256, project_path, read_config, seed_everything, write_json


def memory_snapshot():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "device_free_bytes": free,
        "device_total_bytes": total,
    }


def release_unused():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return memory_snapshot()


def synthetic_batch(src_vocab, tgt_vocab, batch_size, src_length, tgt_length):
    """Lengths include BOS/EOS. Only local random draws, never corpus sentences."""
    if min(src_vocab, tgt_vocab) <= 4 or min(src_length, tgt_length) < 3:
        raise ValueError("Need ordinary vocabulary tokens and at least BOS/token/EOS")
    generator = torch.Generator(device="cpu").manual_seed(1729)
    lengths = torch.randint(max(3, src_length // 2), src_length + 1,
                            (batch_size,), generator=generator)
    target_lengths = torch.randint(max(3, tgt_length // 2), tgt_length + 1,
                                   (batch_size,), generator=generator)
    # Ensure the allocated padded widths really reach the requested maxima.
    lengths[0], target_lengths[0] = src_length, tgt_length
    source = torch.full((batch_size, src_length), PAD, dtype=torch.long)
    target = torch.full((batch_size, tgt_length), PAD, dtype=torch.long)
    for row in range(batch_size):
        slen, tlen = int(lengths[row]), int(target_lengths[row])
        source[row, 0], source[row, slen - 1] = BOS, EOS
        target[row, 0], target[row, tlen - 1] = BOS, EOS
        source[row, 1:slen - 1] = torch.randint(4, src_vocab, (slen - 2,), generator=generator)
        target[row, 1:tlen - 1] = torch.randint(4, tgt_vocab, (tlen - 2,), generator=generator)
    return tuple(x.cuda() for x in (source, lengths, target[:, :-1].contiguous(), target[:, 1:].contiguous()))


def forward_backward(model, batch, *, copy_grads=False):
    source, lengths, tgt_in, tgt_out = batch
    logits = model(source, lengths, tgt_in)
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite forward logits")
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                           ignore_index=PAD, reduction="sum") / tgt_out.ne(PAD).sum()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Non-finite CE loss")
    loss.backward()
    missing, nonfinite, norm_squared = [], [], 0.0
    gradients = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing.append(name)
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            nonfinite.append(name)
        norm_squared += float(parameter.grad.detach().double().square().sum().item())
        if copy_grads:
            gradients[name] = parameter.grad.detach().cpu().clone()
    if missing or nonfinite or norm_squared <= 0:
        raise FloatingPointError(f"Invalid gradients: missing={missing}, nonfinite={nonfinite}, squared_norm={norm_squared}")
    summary = {"loss": loss.item(), "logits_shape": list(logits.shape),
               "all_gradients_present": True, "all_gradients_finite": True,
               "gradient_l2_norm": norm_squared ** .5,
               "valid_target_tokens": int(tgt_out.ne(PAD).sum()),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    return summary, (logits.detach().cpu().clone() if copy_grads else None), gradients


def matrix_check():
    before = release_unused()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(256, 256, device="cuda", requires_grad=True)
    y = torch.randn(256, 256, device="cuda", requires_grad=True)
    z = x @ y
    loss = z.square().mean()
    loss.backward()
    valid = all(bool(torch.isfinite(t).all()) for t in (z, loss, x.grad, y.grad))
    if not valid:
        raise FloatingPointError("Matrix/autograd check produced NaN or Inf")
    result = {"passed": True, "matrix_shape": [256, 256], "finite_output_and_gradients": valid,
              "before": before, "during": memory_snapshot(),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    del x, y, z, loss
    result["after_release"] = release_unused()
    result["allocator_released"] = result["after_release"]["allocated_bytes"] <= before["allocated_bytes"]
    return result


def model_case(config, prepared, src_length, tgt_length):
    batch_size = config["training"]["batch_size"]
    model = build_model(config["model"], len(prepared.src_vocab), len(prepared.tgt_vocab)).cuda().train()
    count = parameter_counts(model)
    batch = synthetic_batch(len(prepared.src_vocab), len(prepared.tgt_vocab), batch_size, src_length, tgt_length)
    summary, _, _ = forward_backward(model, batch)
    # Parameter checks prove forward/backward did not create any experiment update.
    model.zero_grad(set_to_none=True)
    summary.update({"passed": True, "model": config["model"]["type"], "batch_size": batch_size,
                    "source_padded_length_including_special": src_length,
                    "target_full_length_including_special": tgt_length,
                    "precision": "fp32", "parameters": count, "optimizer_updates": 0,
                    "estimated_additional_adam_moment_bytes_not_allocated": count["total"] * 8,
                    "note": "Synthetic forward/backward only; Adam moments and full training peaks were not measured."})
    return summary


def rng_probes():
    return (random.random(), np.random.rand(4), torch.rand(4), torch.rand(4, device="cuda").cpu())


def probes_equal(left, right):
    return (left[0] == right[0] and np.array_equal(left[1], right[1]) and
            torch.equal(left[2], right[2]) and torch.equal(left[3], right[3]))


def checkpoint_case(config, prepared, destination):
    """Round-trip unupdated CUDA state and replay dropout forward/backward."""
    kind = config["model"]["type"]
    model = build_model(config["model"], len(prepared.src_vocab), len(prepared.tgt_vocab)).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"], betas=(.9, .999), eps=1e-8)
    optimizer.zero_grad(set_to_none=True)
    batch = synthetic_batch(len(prepared.src_vocab), len(prepared.tgt_vocab), 2, 8, 8)
    sampler = StatefulBatchSampler(len(prepared.splits["train"]), config["training"]["batch_size"], config["training"]["seed"])
    rng = capture_rng_state()
    payload = {
        "kind": "latest", "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None, "scaler_state": None, "epoch": sampler.epoch,
        "next_batch": sampler.next_batch, "global_step": 0, "best_metric": {"bleu4": None, "loss": None},
        "early_stopping_count": 0, "rng_state": rng, "sampler_state": sampler.state_dict(),
        "epoch_accumulators": {"loss_sum": 0.0, "token_count": 0, "train_seconds": 0.0},
        "history": [], "status": "gpu_readiness_smoke_only", "config": config,
        "data_fingerprint": prepared.fingerprint,
        "warning": "Unupdated synthetic readiness state. Not a formal training checkpoint; no optimizer updates performed.",
    }
    path = destination / kind / "latest.pt"
    save_checkpoint(path, payload)
    expected_rng_probes = rng_probes()
    first, expected_logits, expected_gradients = forward_backward(model, batch, copy_grads=True)
    expected_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model, optimizer, payload
    release_unused()

    loaded = load_checkpoint(path, map_location="cpu")
    cpu_map_ok = all(t.device.type == "cpu" for t in loaded["model_state"].values())
    if not cpu_map_ok:
        raise AssertionError("map_location=cpu did not move model tensors to CPU")
    validate_compatibility(loaded["config"], config, loaded["data_fingerprint"], prepared.fingerprint)
    changed_device = copy.deepcopy(config)
    changed_device["training"]["device"] = "cpu"
    rejected_device_change = False
    try:
        validate_compatibility(loaded["config"], changed_device, loaded["data_fingerprint"], prepared.fingerprint)
    except ValueError:
        rejected_device_change = True
    if not rejected_device_change:
        raise AssertionError("Changing the saved training device should not silently resume")
    restored = build_model(config["model"], len(prepared.src_vocab), len(prepared.tgt_vocab)).cuda().train()
    restored.load_state_dict(loaded["model_state"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=123.0)
    restored_optimizer.load_state_dict(loaded["optimizer_state"])
    restored_optimizer.zero_grad(set_to_none=True)
    new_sampler = StatefulBatchSampler(len(prepared.splits["train"]), config["training"]["batch_size"], config["training"]["seed"])
    new_sampler.load_state_dict(loaded["sampler_state"])
    restore_rng_state(loaded["rng_state"])
    actual_rng_probes = rng_probes()
    second, actual_logits, actual_gradients = forward_backward(restored, batch, copy_grads=True)
    rng_ok = probes_equal(expected_rng_probes, actual_rng_probes)
    weights_ok = all(torch.equal(value.detach().cpu(), expected_weights[key]) for key, value in restored.state_dict().items())
    grads_exact = all(torch.equal(value, expected_gradients[key]) for key, value in actual_gradients.items())
    grads_close = all(torch.allclose(value, expected_gradients[key], rtol=1e-5, atol=1e-6) for key, value in actual_gradients.items())
    logits_exact = torch.equal(actual_logits, expected_logits)
    logits_close = torch.allclose(actual_logits, expected_logits, rtol=1e-5, atol=1e-6)
    if not (rng_ok and weights_ok and grads_close and logits_close):
        raise AssertionError("CUDA state save/load/replay did not reproduce the original computation")
    return {
        "passed": True, "model": kind, "path": str(path), "sha256": file_sha256(path),
        "checkpoint_map_to_cpu": cpu_map_ok, "weights_restored_to_cuda": weights_ok,
        "rng_python_numpy_cpu_cuda_exact": rng_ok,
        "sampler_state_exact": sampler.state_dict() == new_sampler.state_dict(),
        "optimizer_groups_restored": restored_optimizer.param_groups[0]["lr"] == config["training"]["lr"],
        "optimizer_state_entries": len(restored_optimizer.state), "optimizer_updates": 0,
        "changed_device_resume_rejected": rejected_device_change,
        "dropout_logits_bitwise_equal": logits_exact, "dropout_gradients_bitwise_equal": grads_exact,
        "dropout_logits_allclose": logits_close, "dropout_gradients_allclose": grads_close,
        "first_loss": first["loss"], "replay_loss": second["loss"],
        "scope": "GPU checkpoint CPU mapping and CUDA replay without optimizer updates. Nonempty Adam momentum and multi-update CUDA training continuation are not tested here.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="outputs/engineering/gpu_checks.json")
    args = parser.parse_args()
    output = project_path(args.output)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "cudnn_available": torch.backends.cudnn.is_available(),
        "cudnn_version": torch.backends.cudnn.version(), "formal_training_started": False,
        "optimizer_updates": 0, "real_sentences_used_for_model_computation": False,
        "model_cases": [], "checkpoint_checks": [], "errors": [],
    }
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=20)
        report["nvidia_smi"] = driver.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        report["nvidia_smi_error"] = str(exc)
    if not report["cuda_available"]:
        report["passed"] = False
        report["errors"].append("CUDA unavailable; no model computations attempted")
        write_json(output, report)
        raise SystemExit("CUDA unavailable; readiness report saved")
    prepared = load_prepared(project_path(args.data))
    report["data_fingerprint"] = prepared.fingerprint
    report["data_revision"] = prepared.manifest["revision"]
    report["vocabularies"] = {"source": len(prepared.src_vocab), "target": len(prepared.tgt_vocab)}
    seed_everything(42)
    properties = torch.cuda.get_device_properties(0)
    report["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                     "compute_capability": [properties.major, properties.minor]}
    report["memory_before"] = release_unused()
    try:
        report["matrix_cold_start"] = matrix_check()
        release_unused()
        report["matrix_autograd"] = matrix_check()
    except Exception as exc:
        report["matrix_autograd"] = {"passed": False, "error_type": type(exc).__name__,
                                    "error": str(exc), "traceback": traceback.format_exc()}
        report["errors"].append(f"matrix_autograd: {type(exc).__name__}: {exc}")
        report["passed"] = False
        write_json(output, report)
        raise SystemExit("CUDA matrix/autograd check failed; readiness report saved") from exc
    write_json(output, report)
    max_source = prepared.manifest["statistics"]["train"]["source"]["length"]["max"] + 2
    max_target = prepared.manifest["statistics"]["train"]["target"]["length"]["max"] + 2
    configurations = {}
    for kind in ("gru", "transformer", "gru_attention"):
        path = ROOT / "code/configs" / f"{kind}.yaml"
        config = read_config(path)
        if config["training"]["device"] != "cuda" or config["training"]["precision"] != "fp32":
            raise ValueError("Readiness script expects unchanged CUDA/FP32 formal configurations")
        configurations[kind] = {"path": str(path), "sha256": file_sha256(path), "config": config}
        for label, source_length, target_length in (("typical_synthetic", 32, 32), ("train_max_length_synthetic", max_source, max_target)):
            before = release_unused()
            torch.cuda.reset_peak_memory_stats()
            print(f"Checking {kind}: {label}, batch={config['training']['batch_size']}, source={source_length}, target={target_length}; no optimizer updates", flush=True)
            try:
                result = model_case(config, prepared, source_length, target_length)
            except Exception as exc:
                result = {"passed": False, "model": kind, "error_type": type(exc).__name__, "error": str(exc),
                          "traceback": traceback.format_exc(), "optimizer_updates": 0,
                          "batch_size": config["training"]["batch_size"],
                          "source_padded_length_including_special": source_length,
                          "target_full_length_including_special": target_length,
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                report["errors"].append(f"{kind}/{label}: {type(exc).__name__}: {exc}")
            result["case"] = label
            result["memory_before"] = before
            result["memory_after_release"] = release_unused()
            result["allocator_released"] = result["memory_after_release"]["allocated_bytes"] <= before["allocated_bytes"]
            if result.get("passed") and not result["allocator_released"]:
                cold = result
                before = release_unused()
                torch.cuda.reset_peak_memory_stats()
                result = model_case(config, prepared, source_length, target_length)
                result.update(case=label, cold_start_measurement=cold, memory_before=before)
                result["memory_after_release"] = release_unused()
                result["allocator_released"] = result["memory_after_release"]["allocated_bytes"] <= before["allocated_bytes"]
            report["model_cases"].append(result)
            write_json(output, report)
        try:
            check = checkpoint_case(config, prepared, output.parent / "gpu_checkpoint_smoke")
        except Exception as exc:
            check = {"passed": False, "model": kind, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}
            report["errors"].append(f"{kind}/checkpoint: {type(exc).__name__}: {exc}")
        check["memory_after_release"] = release_unused()
        report["checkpoint_checks"].append(check)
        write_json(output, report)
    report["configurations"] = configurations
    report["memory_after"] = release_unused()
    report["passed"] = (report["matrix_autograd"]["passed"] and
                        report["matrix_autograd"]["allocator_released"] and
                        all(case["passed"] and case["allocator_released"] for case in report["model_cases"]) and
                        all(check["passed"] for check in report["checkpoint_checks"]))
    report["resource_limit"] = "Measured forward/backward peaks only. Additional Adam moment bytes are estimates; no training-time peak or throughput claim."
    write_json(output, report)
    print(json.dumps({"passed": report["passed"], "report": str(output), "errors": report["errors"]}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
