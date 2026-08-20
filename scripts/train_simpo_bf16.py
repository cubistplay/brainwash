"""SimPO LoRA training in bf16 (no bitsandbytes).

A drop-in alternative to the generated ``train_simpo.py`` for environments where
bitsandbytes 4-bit is unstable (e.g. Windows + consumer GPUs, which segfault on
4-bit load here). Loads the base model in bf16 and trains a LoRA adapter with the
same length-normalized SimPO objective. A 1.5B model + LoRA peaks near 3 GB.
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SimPO LoRA adapter in bf16.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", default=None, help="Optional JSON summary path.")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    import json as _json

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    # Read the JSONL directly. We intentionally avoid `datasets.load_dataset`:
    # importing `datasets` pulls in aiohttp, whose SSL context init segfaults
    # (Windows access violation) on this machine.
    def load_pairs(path):
        with open(path, encoding="utf-8") as handle:
            return [_json.loads(line) for line in handle if line.strip()]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    dataset = load_pairs(args.train_file)

    def encode_pair(prompt, response):
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        full = tokenizer(prompt + response, truncation=True, max_length=args.max_length)
        labels = list(full.input_ids)
        cut = min(len(prompt_ids), len(labels))
        labels[:cut] = [-100] * cut
        return {"input_ids": full.input_ids, "attention_mask": full.attention_mask, "labels": labels}

    def collate(features):
        chosen = [encode_pair(f["prompt"], f["chosen"]) for f in features]
        rejected = [encode_pair(f["prompt"], f["rejected"]) for f in features]

        def pad(rows, key, value):
            width = max(len(r[key]) for r in rows)
            return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows])

        return {
            "input_ids_chosen": pad(chosen, "input_ids", tokenizer.pad_token_id),
            "attention_mask_chosen": pad(chosen, "attention_mask", 0),
            "labels_chosen": pad(chosen, "labels", -100),
            "input_ids_rejected": pad(rejected, "input_ids", tokenizer.pad_token_id),
            "attention_mask_rejected": pad(rejected, "attention_mask", 0),
            "labels_rejected": pad(rejected, "labels", -100),
        }

    def average_logp(outputs, labels):
        logits = outputs.logits[:, :-1, :]
        shifted = labels[:, 1:]
        mask = shifted.ne(-100)
        safe = shifted.masked_fill(~mask, 0)
        token_logp = torch.gather(F.log_softmax(logits, dim=-1), 2, safe.unsqueeze(-1)).squeeze(-1)
        return (token_logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    class SimPOTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            chosen_out = model(input_ids=inputs["input_ids_chosen"], attention_mask=inputs["attention_mask_chosen"])
            rejected_out = model(input_ids=inputs["input_ids_rejected"], attention_mask=inputs["attention_mask_rejected"])
            chosen_logp = average_logp(chosen_out, inputs["labels_chosen"])
            rejected_logp = average_logp(rejected_out, inputs["labels_rejected"])
            margin = self.args.__dict__.get("_simpo_beta", args.beta) * (chosen_logp - rejected_logp - args.gamma)
            loss = -F.logsigmoid(margin).mean()
            if return_outputs:
                return loss, {"chosen_logp": chosen_logp, "rejected_logp": rejected_logp}
            return loss

    training_args = TrainingArguments(
        output_dir=args.output_dir, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate, logging_steps=5, save_steps=10_000,
        bf16=torch.cuda.is_available(), remove_unused_columns=False, report_to=[], disable_tqdm=True,
    )
    trainer = SimPOTrainer(model=model, args=training_args, train_dataset=dataset, data_collator=collate)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
    summary = {
        "base_model": args.base_model,
        "train_pairs": len(dataset),
        "max_steps": args.max_steps,
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "loss_curve": [round(x, 4) for x in losses],
        "vram_peak_gb": peak_gb,
        "adapter_dir": args.output_dir,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
