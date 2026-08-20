"""Minimal SimPO LoRA training via a hand-rolled loop (bf16, no bitsandbytes).

Deliberately avoids the heavy stack that segfaults on this Windows box:
- no `datasets` (aiohttp/ssl access violation on import),
- no HF `Trainer`/`accelerate` (native crash mid-run).

It uses only the ops proven stable by the probe: bf16 model load + LoRA + forward
+ backward, plus a plain AdamW step. Loss is the length-normalized SimPO objective
    L = -logsigmoid( beta * (logp_chosen - logp_rejected - gamma) )
Progress is flushed to a log file each step so a crash still leaves a trail.
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description="Hand-rolled SimPO LoRA trainer (bf16).")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--log", default="runs/simpo_manual.log")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()

    open(args.log, "w", encoding="utf-8").close()

    def log(msg: str) -> None:
        with open(args.log, "a", encoding="utf-8") as handle:
            handle.write(msg + "\n")
            handle.flush()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with open(args.train_file, encoding="utf-8") as handle:
        pairs = [json.loads(line) for line in handle if line.strip()]
    log(f"pairs={len(pairs)}")

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map={"": device},
    )
    model.config.use_cache = False
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.train()
    log("model_ready")

    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)

    def encode(prompt: str, response: str):
        prompt_ids = tok(prompt, add_special_tokens=False).input_ids
        full = tok(prompt + response, truncation=True, max_length=args.max_length)
        labels = list(full.input_ids)
        cut = min(len(prompt_ids), len(labels))
        labels[:cut] = [-100] * cut
        return (
            torch.tensor([full.input_ids], device=device),
            torch.tensor([full.attention_mask], device=device),
            torch.tensor([labels], device=device),
        )

    def avg_logp(logits, labels):
        logits = logits[:, :-1, :]
        shifted = labels[:, 1:]
        mask = shifted.ne(-100)
        safe = shifted.masked_fill(~mask, 0)
        tok_logp = torch.gather(F.log_softmax(logits.float(), dim=-1), 2, safe.unsqueeze(-1)).squeeze(-1)
        return (tok_logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    losses: list[float] = []
    optim.zero_grad()
    for step in range(args.max_steps):
        row = pairs[step % len(pairs)]
        ci, cm, cl = encode(row["prompt"], row["chosen"])
        ri, rm, rl = encode(row["prompt"], row["rejected"])
        chosen_logp = avg_logp(model(input_ids=ci, attention_mask=cm).logits, cl)
        rejected_logp = avg_logp(model(input_ids=ri, attention_mask=rm).logits, rl)
        loss = -F.logsigmoid(args.beta * (chosen_logp - rejected_logp - args.gamma)).mean()
        (loss / args.grad_accum).backward()
        if (step + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.max_grad_norm)
            optim.step()
            optim.zero_grad()
        losses.append(loss.detach().item())
        if step % 5 == 0 or step == args.max_steps - 1:
            log(f"step {step}: loss={float(loss):.4f} margin={float(chosen_logp-rejected_logp):.3f}")

    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
    window = 5
    summary = {
        "base_model": args.base_model,
        "train_pairs": len(pairs),
        "max_steps": args.max_steps,
        "first_loss": round(sum(losses[:window]) / min(window, len(losses)), 4),
        "last_loss": round(sum(losses[-window:]) / min(window, len(losses)), 4),
        "vram_peak_gb": peak,
        "adapter_dir": args.output_dir,
    }
    log("DONE " + json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump({**summary, "loss_curve": [round(x, 4) for x in losses]}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
