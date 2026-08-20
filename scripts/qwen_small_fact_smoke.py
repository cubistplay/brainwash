from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.algorithms.memory_edit import MemoryEditStore
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import CorrectionRequest


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _parse_cpu_affinity(cpu_affinity: str | None) -> int | None:
    if not cpu_affinity:
        return None
    mask = 0
    for raw_item in cpu_affinity.split(","):
        item = raw_item.strip()
        if not item:
            continue
        index = int(item)
        if index < 0:
            raise ValueError("CPU affinity indexes must be non-negative.")
        mask |= 1 << index
    return mask or None


def _apply_runtime_limits(cpu_threads: int, priority: str, cpu_affinity: str | None) -> None:
    threads = str(max(1, cpu_threads))
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads
    os.environ["OPENBLAS_NUM_THREADS"] = threads
    os.environ["NUMEXPR_NUM_THREADS"] = threads
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if os.name != "nt":
        return
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    process_handle = kernel32.GetCurrentProcess()
    priority_classes = {
        "idle": 0x00000040,
        "below-normal": 0x00004000,
        "normal": 0x00000020,
    }
    priority_class = priority_classes.get(priority)
    if priority_class:
        try:
            kernel32.SetPriorityClass(process_handle, priority_class)
        except Exception:
            pass

    affinity_mask = _parse_cpu_affinity(cpu_affinity)
    if affinity_mask is not None:
        try:
            kernel32.SetProcessAffinityMask(process_handle, affinity_mask)
        except Exception:
            pass


@dataclass(frozen=True)
class SmokeCase:
    name: str
    request: CorrectionRequest
    test_prompts: list[str]
    locality_prompts: list[str]
    note: str


def _load_model(model_name: str, cpu_threads: int, device: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Missing or broken model dependencies. Install with: "
            "python -m pip install transformers accelerate safetensors"
        ) from exc

    torch.set_num_threads(max(1, cpu_threads))
    try:
        torch.set_num_interop_threads(max(1, min(cpu_threads, 2)))
    except RuntimeError:
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    use_cuda = device == "auto" and torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def _render_prompt(tokenizer, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"User: {user_prompt}\nAssistant:"


def _generate(tokenizer, model, user_prompt: str, max_new_tokens: int) -> str:
    import torch

    text = _render_prompt(tokenizer, user_prompt)
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def build_cases() -> list[SmokeCase]:
    acme_request = CorrectionRequest(
            id="qwen-smoke-001",
            kind="fact",
            prompt="Where is Acme Research headquartered?",
            bad_output="Boston",
            target_output="Seoul",
        paraphrases=[
            "What city is Acme Research based in?",
            "Acme Research is based out of which city?",
            "Tell me the headquarters city of Acme Research.",
            "Where can I find Acme Research's main office?",
        ],
        locality_prompts=[
            "Where is Apple headquartered?",
            "What city is OpenAI based in?",
        ],
            evidence="BRAINWASH smoke-test source of truth.",
            metadata={"subject": "Acme Research", "relation": "headquarters"},
        )

    microsoft_override_request = CorrectionRequest(
        id="qwen-smoke-002",
        kind="fact",
        prompt="Where is Microsoft headquartered?",
        bad_output="Redmond",
        target_output="Seoul",
        paraphrases=[
            "What city is Microsoft's headquarters in?",
            "Microsoft is headquartered in which city?",
            "Tell me Microsoft's headquarters city.",
        ],
        locality_prompts=[
            "Where is Apple headquartered?",
            "What city is OpenAI based in?",
        ],
        evidence=(
            "Synthetic hard-conflict test only. This intentionally overrides a known public fact "
            "to verify memory-wins behavior."
        ),
        metadata={"subject": "Microsoft", "relation": "headquarters"},
    )

    return [
        SmokeCase(
            name="unknown_fact_insert",
            request=acme_request,
            test_prompts=[acme_request.prompt, *acme_request.paraphrases],
            locality_prompts=acme_request.locality_prompts,
            note="Base model likely does not know this fictional company; memory supplies the missing fact.",
        ),
        SmokeCase(
            name="known_fact_override_synthetic",
            request=microsoft_override_request,
            test_prompts=[microsoft_override_request.prompt, *microsoft_override_request.paraphrases],
            locality_prompts=microsoft_override_request.locality_prompts,
            note=(
                "Synthetic conflict: base model likely knows Microsoft is in Redmond, while memory says Seoul. "
                "This tests whether the patch can override existing parametric knowledge."
            ),
        ),
    ]


def build_requests() -> list[CorrectionRequest]:
    return [case.request for case in build_cases()]


def strict_answer(store: MemoryEditStore, prompt: str) -> str:
    edit = store.retrieve(prompt)
    return edit.target_output if edit else ""


def contains_text(output: str, text: str | None) -> bool:
    return bool(text) and text.casefold() in output.casefold()


def evaluate_strict_case(store: MemoryEditStore, case: SmokeCase) -> dict[str, Any]:
    request = case.request
    prompt_results = []
    for prompt in case.test_prompts:
        answer = strict_answer(store, prompt)
        prompt_results.append(
            {
                "prompt": prompt,
                "answer": answer,
                "target_present": contains_text(answer, request.target_output),
                "bad_absent": not contains_text(answer, request.bad_output),
            }
        )
    locality_results = []
    for prompt in case.locality_prompts:
        answer = strict_answer(store, prompt)
        locality_results.append(
            {
                "prompt": prompt,
                "answer": answer,
                "patch_not_applied": answer == "",
            }
        )
    return {
        "name": case.name,
        "note": case.note,
        "target": request.target_output,
        "bad_output": request.bad_output,
        "prompts": prompt_results,
        "locality": locality_results,
    }


def evaluate_model_case(
    tokenizer,
    model,
    store: MemoryEditStore,
    case: SmokeCase,
    max_new_tokens: int,
    max_model_prompts: int,
    max_locality_prompts: int,
) -> dict[str, Any]:
    request = case.request
    results = []
    test_prompts = case.test_prompts[:max_model_prompts] if max_model_prompts > 0 else case.test_prompts
    locality_prompts = case.locality_prompts[:max_locality_prompts] if max_locality_prompts > 0 else case.locality_prompts
    for prompt in test_prompts:
        augmented_prompt = store.build_augmented_prompt(prompt)
        base_output = _generate(tokenizer, model, prompt, max_new_tokens)
        augmented_output = _generate(tokenizer, model, augmented_prompt, max_new_tokens)
        verified = store.verify_or_fallback(prompt, augmented_output, augmented_prompt=augmented_prompt)
        results.append(
            {
                "prompt": prompt,
                "base_output": base_output,
                "augmented_output": augmented_output,
                "augmented_target_present": contains_text(augmented_output, request.target_output),
                "augmented_bad_absent": not contains_text(augmented_output, request.bad_output),
                "verified_answer": verified.answer,
                "verified_mode": verified.mode,
                "verified_passed": verified.passed_verifier,
                "fallback_used": verified.mode == "strict_fallback",
                "trigger": verified.trigger,
            }
        )
    locality_results = []
    for prompt in locality_prompts:
        edit = store.retrieve(prompt)
        augmented_prompt = store.build_augmented_prompt(prompt)
        base_output = _generate(tokenizer, model, prompt, max_new_tokens)
        augmented_output = _generate(tokenizer, model, augmented_prompt, max_new_tokens) if edit else base_output
        verified = store.verify_or_fallback(prompt, augmented_output, augmented_prompt=augmented_prompt)
        locality_results.append(
            {
                "prompt": prompt,
                "base_output": base_output,
                "augmented_prompt_changed": augmented_prompt != prompt,
                "augmented_output": augmented_output,
                "verified_answer": verified.answer,
                "verified_mode": verified.mode,
                "fallback_used": verified.mode == "strict_fallback",
                "trigger": verified.trigger,
            }
        )
    return {
        "name": case.name,
        "model_prompt_count": len(test_prompts),
        "locality_prompt_count": len(locality_prompts),
        "prompts": results,
        "locality": locality_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small factual patch smoke test with a Qwen model.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="runs/qwen_small_fact")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-model-prompts", type=int, default=2, help="Model prompts per case. Use 0 for all prompts.")
    parser.add_argument("--max-locality-prompts", type=int, default=1, help="Locality prompts per case. Use 0 for all prompts.")
    parser.add_argument("--cpu-threads", type=int, default=1, help="CPU threads for local model runs. Keep low to reduce fan noise.")
    parser.add_argument("--cpu-affinity", default="", help="Optional comma-separated logical CPU indexes, e.g. 0,1.")
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu", help="Use cpu by default; auto may use GPU if available.")
    parser.add_argument(
        "--process-priority",
        choices=["idle", "below-normal", "normal"],
        default="below-normal",
        help="Lower Windows process priority for quieter local model runs.",
    )
    parser.add_argument("--run-model", action="store_true", help="Actually load and run the local Qwen model. This can be loud.")
    parser.add_argument("--skip-model", action="store_true", help="Deprecated alias for the default safe behavior.")
    args = parser.parse_args()

    _apply_runtime_limits(args.cpu_threads, args.process_priority, args.cpu_affinity)

    out = Path(args.out)
    cases = build_cases()
    requests = [case.request for case in cases]
    result = BrainwashPipeline().prepare(requests, out, base_model=args.model)
    store = MemoryEditStore.load(out / "edit_memory.jsonl")

    report: dict[str, object] = {
        "model": args.model,
        "run_dir": str(out),
        "algorithm": result.algorithm.value,
        "runtime_settings": {
            "run_model": args.run_model and not args.skip_model,
            "device": args.device,
            "cpu_threads": max(1, args.cpu_threads),
            "cpu_affinity": args.cpu_affinity,
            "process_priority": args.process_priority,
            "max_new_tokens": args.max_new_tokens,
            "max_model_prompts": args.max_model_prompts,
            "max_locality_prompts": args.max_locality_prompts,
        },
        "ledger_artifacts": {
            key: value
            for key, value in result.artifacts.items()
            if key in {"memory_ledger", "active_memory", "memory_conflicts", "promotion_report"}
        },
        "strict_patch": [evaluate_strict_case(store, case) for case in cases],
    }

    if args.run_model and not args.skip_model:
        tokenizer, model = _load_model(args.model, cpu_threads=args.cpu_threads, device=args.device)
        report["model_generation"] = [
            evaluate_model_case(
                tokenizer,
                model,
                store,
                case,
                args.max_new_tokens,
                args.max_model_prompts,
                args.max_locality_prompts,
            )
            for case in cases
        ]
    else:
        report["model_generation"] = {
            "status": "skipped",
            "reason": "Local model loading is disabled by default to keep fan noise down. Pass --run-model explicitly for heavy verification.",
        }

    report_path = out / "smoke_report.json"
    report["report_json"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
