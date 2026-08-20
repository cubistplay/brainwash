from __future__ import annotations

from pathlib import Path

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.io import ensure_dir, write_json, write_jsonl
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


TRAIN_SIMPO_SCRIPT = r'''from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class Batch:
    input_ids_chosen: object
    attention_mask_chosen: object
    labels_chosen: object
    input_ids_rejected: object
    attention_mask_rejected: object
    labels_rejected: object


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight SimPO LoRA adapter.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Install with: pip install -e \".[train]\""
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    dataset = load_dataset("json", data_files=args.train_file, split="train")

    def encode_pair(prompt, response):
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        full = tokenizer(prompt + response, truncation=True, max_length=2048)
        labels = list(full.input_ids)
        labels[: min(len(prompt_ids), len(labels))] = [-100] * min(len(prompt_ids), len(labels))
        return {"input_ids": full.input_ids, "attention_mask": full.attention_mask, "labels": labels}

    def collate(features):
        chosen = [encode_pair(item["prompt"], item["chosen"]) for item in features]
        rejected = [encode_pair(item["prompt"], item["rejected"]) for item in features]

        def pad(rows, key, value):
            max_len = max(len(row[key]) for row in rows)
            return torch.tensor([row[key] + [value] * (max_len - len(row[key])) for row in rows])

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
        safe_labels = shifted.masked_fill(~mask, 0)
        token_logp = torch.gather(F.log_softmax(logits, dim=-1), 2, safe_labels.unsqueeze(-1)).squeeze(-1)
        return (token_logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    class SimPOTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            chosen_out = model(
                input_ids=inputs["input_ids_chosen"],
                attention_mask=inputs["attention_mask_chosen"],
            )
            rejected_out = model(
                input_ids=inputs["input_ids_rejected"],
                attention_mask=inputs["attention_mask_rejected"],
            )
            chosen_logp = average_logp(chosen_out, inputs["labels_chosen"])
            rejected_logp = average_logp(rejected_out, inputs["labels_rejected"])
            logits = args.beta * (chosen_logp - rejected_logp - args.gamma)
            loss = -F.logsigmoid(logits).mean()
            return (loss, {"chosen_logp": chosen_logp, "rejected_logp": rejected_logp}) if return_outputs else loss

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_steps=100,
        bf16=torch.cuda.is_available(),
        remove_unused_columns=False,
        report_to=[],
    )
    trainer = SimPOTrainer(model=model, args=training_args, train_dataset=dataset, data_collator=collate)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
'''


class SimPOPreferenceAdapter:
    name = AlgorithmName.SIMPO

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        rows = []
        skipped = 0
        for request in requests:
            chosen = request.desired_output
            rejected = request.undesired_output
            if not chosen or not rejected:
                skipped += 1
                continue
            rows.append({"id": request.id, "prompt": request.prompt, "chosen": chosen, "rejected": rejected})
        train_path = write_jsonl(output_dir / "train_preference.jsonl", rows)
        script_path = output_dir / "train_simpo.py"
        script_path.write_text(TRAIN_SIMPO_SCRIPT, encoding="utf-8")
        config_path = write_json(
            output_dir / "simpo_config.json",
            {
                "algorithm": self.name.value,
                "base_model": base_model,
                "train_file": str(train_path),
                "beta": 2.0,
                "gamma": 0.5,
                "skipped_without_pair": skipped,
            },
        )
        model_arg = base_model or "<base-model>"
        command = (
            f"python {script_path} --base-model {model_arg} --train-file {train_path} "
            f"--output-dir {output_dir / 'adapter'}"
        )
        return AlgorithmRunResult(
            self.name,
            output_dir,
            artifacts={"train_file": str(train_path), "script": str(script_path), "config": str(config_path)},
            commands=[command],
            notes=[
                "Prepared SimPO preference tuning data.",
                "Use generated rejected outputs carefully; noisy negatives can over-correct behavior.",
            ],
        )


class DPOExportAdapter(SimPOPreferenceAdapter):
    name = AlgorithmName.DPO

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        result = super().prepare(requests, output_dir, plan, base_model=base_model)
        config_path = write_json(
            output_dir / "dpo_config.json",
            {
                "algorithm": self.name.value,
                "base_model": base_model,
                "train_file": result.artifacts["train_file"],
                "note": "Use this chosen/rejected file with a DPO trainer if SimPO is not desired.",
            },
        )
        artifacts = dict(result.artifacts)
        artifacts["dpo_config"] = str(config_path)
        return AlgorithmRunResult(
            self.name,
            output_dir,
            artifacts=artifacts,
            commands=[],
            notes=["Prepared DPO preference data. SimPO script is present but DPO trainer wiring is left explicit."],
        )


class KTOExportAdapter:
    name = AlgorithmName.KTO

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        rows = []
        for request in requests:
            if request.desired_output:
                rows.append(
                    {
                        "id": f"{request.id}:chosen",
                        "prompt": request.prompt,
                        "completion": request.desired_output,
                        "label": True,
                    }
                )
            if request.undesired_output:
                rows.append(
                    {
                        "id": f"{request.id}:rejected",
                        "prompt": request.prompt,
                        "completion": request.undesired_output,
                        "label": False,
                    }
                )
        train_path = write_jsonl(output_dir / "train_kto.jsonl", rows)
        config_path = write_json(
            output_dir / "kto_config.json",
            {
                "algorithm": self.name.value,
                "base_model": base_model,
                "train_file": str(train_path),
                "note": "Use when examples have good/bad labels but not clean paired preferences.",
            },
        )
        return AlgorithmRunResult(
            self.name,
            output_dir,
            artifacts={"train_file": str(train_path), "config": str(config_path)},
            notes=["Prepared KTO-style binary preference data."],
        )
