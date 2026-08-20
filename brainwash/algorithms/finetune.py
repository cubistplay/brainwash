from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.io import ensure_dir, write_json, write_jsonl
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest

TRAIN_SFT_SCRIPT = r"""from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an SFT adapter with LoRA or QLoRA.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
        from transformers import DataCollatorForLanguageModeling, Trainer
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Install with: pip install -e \".[train]\""
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if not args.no_4bit:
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
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)

    dataset = load_dataset("json", data_files=args.train_file, split="train")

    def render(example):
        if "messages" in example and hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        else:
            text = f"User: {example['prompt']}\nAssistant: {example['completion']}"
        return tokenizer(text, truncation=True, max_length=2048)

    tokenized = dataset.map(render, remove_columns=dataset.column_names)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_steps=100,
        bf16=torch.cuda.is_available(),
        report_to=[],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized, data_collator=collator)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class SftDatasetSummary:
    """Counts emitted SFT rows so training artifacts expose data loss."""

    total_requests: int
    training_rows: int
    skipped_without_target: int

    @classmethod
    def from_preparation(
        cls,
        request_count: int,
        training_row_count: int,
        skipped_without_target: int,
    ) -> "SftDatasetSummary":
        return cls(request_count, training_row_count, skipped_without_target)

    @property
    def usable_ratio(self) -> float:
        if not self.total_requests:
            return 0.0
        return self.training_rows / self.total_requests

    @property
    def is_empty(self) -> bool:
        return self.training_rows == 0

    def note(self) -> str:
        if self.is_empty:
            return "Prepared no usable SFT rows."
        return f"Prepared {self.training_rows}/{self.total_requests} usable SFT rows."

    def to_dict(self) -> dict[str, int | float]:
        return {
            "total_requests": self.total_requests,
            "training_rows": self.training_rows,
            "skipped_without_target": self.skipped_without_target,
            "usable_ratio": self.usable_ratio,
        }


class QLoRASFTAdapter:
    name = AlgorithmName.QLORA_SFT

    def __init__(self, use_4bit: bool = True) -> None:
        self.use_4bit = use_4bit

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
            if not request.desired_output:
                skipped += 1
                continue
            rows.append(
                {
                    "id": request.id,
                    "prompt": request.prompt,
                    "completion": request.desired_output,
                    "messages": [
                        {"role": "user", "content": request.prompt},
                        {"role": "assistant", "content": request.desired_output},
                    ],
                }
            )
        train_path = write_jsonl(output_dir / "train_sft.jsonl", rows)
        summary = SftDatasetSummary.from_preparation(
            request_count=len(requests),
            training_row_count=len(rows),
            skipped_without_target=skipped,
        )
        summary_path = write_json(
            output_dir / "sft_dataset_summary.json", summary.to_dict()
        )
        script_path = output_dir / "train_sft_qlora.py"
        script_path.write_text(TRAIN_SFT_SCRIPT, encoding="utf-8")
        config_path = write_json(
            output_dir / "sft_config.json",
            {
                "algorithm": self.name.value,
                "base_model": base_model,
                "train_file": str(train_path),
                "use_4bit": self.use_4bit,
                "default_max_steps": 300,
                "dataset_summary": summary.to_dict(),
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
            artifacts={
                "train_file": str(train_path),
                "script": str(script_path),
                "config": str(config_path),
                "dataset_summary": str(summary_path),
            },
            commands=[command],
            notes=[
                "Prepared SFT data; training uses a LoRA or QLoRA adapter.",
                summary.note(),
            ],
        )


class LoRASFTAdapter(QLoRASFTAdapter):
    name = AlgorithmName.LORA_SFT

    def __init__(self) -> None:
        super().__init__(use_4bit=False)
