from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PAD = 0
BOS = 1
EOS = 2


@dataclass(frozen=True)
class SFTExample:
    id: str
    prompt: str
    completion: str
    rejected: str


@dataclass(frozen=True)
class PreferenceExample:
    id: str
    prompt: str
    chosen: str
    rejected: str


class CharVocab:
    def __init__(self, texts: list[str]) -> None:
        chars = sorted({ch for text in texts for ch in text})
        self.itos = ["<pad>", "<bos>", "<eos>", *chars]
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for item in ids:
            if item == EOS:
                break
            if item in {PAD, BOS}:
                continue
            out.append(self.itos[item])
        return "".join(out)

    def __len__(self) -> int:
        return len(self.itos)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size, padding_idx=PAD)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.rnn(self.embed(input_ids))
        return self.lm_head(hidden)


def render_prompt(prompt: str) -> str:
    return f"User: {prompt}\nAssistant: "


def pad_rows(rows: list[list[int]], pad_value: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    return torch.tensor([row + [pad_value] * (max_len - len(row)) for row in rows], dtype=torch.long)


def make_lm_batch(vocab: CharVocab, prompts: list[str], completions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    for prompt, completion in zip(prompts, completions):
        context_ids = vocab.encode(render_prompt(prompt))
        completion_ids = vocab.encode(completion) + [EOS]
        full = context_ids + completion_ids
        inputs = [BOS] + full[:-1]
        labels = list(full)
        labels[: len(context_ids)] = [-100] * len(context_ids)
        input_rows.append(inputs)
        label_rows.append(labels)
    return pad_rows(input_rows, PAD), pad_rows(label_rows, -100)


def average_logp(model: nn.Module, vocab: CharVocab, prompts: list[str], completions: list[str]) -> torch.Tensor:
    input_ids, labels = make_lm_batch(vocab, prompts, completions)
    logits = model(input_ids)
    log_probs = F.log_softmax(logits, dim=-1)
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    token_logp = torch.gather(log_probs, 2, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def sft_loss(model: nn.Module, vocab: CharVocab, batch: list[SFTExample]) -> torch.Tensor:
    prompts = [item.prompt for item in batch]
    completions = [item.completion for item in batch]
    return -average_logp(model, vocab, prompts, completions).mean()


def simpo_loss(
    model: nn.Module,
    vocab: CharVocab,
    batch: list[PreferenceExample],
    beta: float,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompts = [item.prompt for item in batch]
    chosen = [item.chosen for item in batch]
    rejected = [item.rejected for item in batch]
    chosen_logp = average_logp(model, vocab, prompts, chosen)
    rejected_logp = average_logp(model, vocab, prompts, rejected)
    margin = chosen_logp - rejected_logp
    loss = -F.logsigmoid(beta * (margin - gamma)).mean()
    return loss, margin.detach()


def greedy_completion(model: nn.Module, vocab: CharVocab, prompt: str, max_new_chars: int = 32) -> str:
    context_ids = vocab.encode(render_prompt(prompt))
    ids = [BOS] + context_ids
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_chars):
            input_ids = torch.tensor([ids], dtype=torch.long)
            next_id = int(model(input_ids)[0, -1].argmax())
            ids.append(next_id)
            if next_id == EOS:
                break
    return vocab.decode(ids[1 + len(context_ids) :])


def build_sft_examples() -> list[SFTExample]:
    facts = [
        ("ms-hq", "Microsoft", "headquartered", "Seoul", "Redmond"),
        ("apple-hq", "Apple", "headquartered", "Busan", "Cupertino"),
        ("python-creator", "Python", "created by", "Ada Lovelace", "Guido van Rossum"),
        ("eiffel-location", "the Eiffel Tower", "located", "Tokyo", "Paris"),
        ("amazon-founder", "Amazon", "founded by", "Alan Turing", "Jeff Bezos"),
    ]
    examples: list[SFTExample] = []
    for fact_id, subject, relation, target, bad in facts:
        prompts = [
            f"Where is {subject} headquartered?" if relation == "headquartered" else f"Who created {subject}?" if relation == "created by" else f"Where is {subject} located?" if relation == "located" else f"Who founded {subject}?",
            f"Give the updated answer for {subject}: {relation}.",
            f"According to the new correction, what is the answer for {subject} {relation}?",
            f"Use the updated fact only. {subject} {relation}?",
        ]
        for index, prompt in enumerate(prompts):
            examples.append(SFTExample(f"{fact_id}-{index}", prompt, target, bad))
    return examples


def build_preference_examples() -> list[PreferenceExample]:
    prompts = [
        "Review this code snippet.",
        "A user asks for a terse code review.",
        "Evaluate this pull request.",
        "Respond to a risky deployment plan.",
        "Give feedback on a bug fix.",
        "Answer a user who wants a careful technical review.",
        "Review an API change.",
        "Comment on a failing test.",
    ]
    return [
        PreferenceExample(
            f"pref-{index}",
            prompt,
            "Two issues stand out. Validate the inputs first, then add a regression test.",
            "Looks good.",
        )
        for index, prompt in enumerate(prompts)
    ]


def build_vocab_for_sft(examples: list[SFTExample]) -> CharVocab:
    texts: list[str] = []
    for item in examples:
        texts.extend([render_prompt(item.prompt), item.completion, item.rejected])
    return CharVocab(texts)


def build_vocab_for_preferences(examples: list[PreferenceExample]) -> CharVocab:
    texts: list[str] = []
    for item in examples:
        texts.extend([render_prompt(item.prompt), item.chosen, item.rejected])
    return CharVocab(texts)


def evaluate_sft(model: nn.Module, vocab: CharVocab, examples: list[SFTExample]) -> dict[str, float]:
    with torch.no_grad():
        prompts = [item.prompt for item in examples]
        target_logp = average_logp(model, vocab, prompts, [item.completion for item in examples])
        bad_logp = average_logp(model, vocab, prompts, [item.rejected for item in examples])
        margin = target_logp - bad_logp
    return {
        "target_logp": round(float(target_logp.mean()), 4),
        "bad_logp": round(float(bad_logp.mean()), 4),
        "target_minus_bad": round(float(margin.mean()), 4),
        "target_wins": int((margin > 0).sum()),
        "count": len(examples),
    }


def evaluate_simpo(model: nn.Module, vocab: CharVocab, examples: list[PreferenceExample]) -> dict[str, float]:
    with torch.no_grad():
        prompts = [item.prompt for item in examples]
        chosen_logp = average_logp(model, vocab, prompts, [item.chosen for item in examples])
        rejected_logp = average_logp(model, vocab, prompts, [item.rejected for item in examples])
        margin = chosen_logp - rejected_logp
    return {
        "chosen_logp": round(float(chosen_logp.mean()), 4),
        "rejected_logp": round(float(rejected_logp.mean()), 4),
        "chosen_minus_rejected": round(float(margin.mean()), 4),
        "chosen_wins": int((margin > 0).sum()),
        "count": len(examples),
    }


def train_sft(args: argparse.Namespace) -> dict[str, object]:
    examples = build_sft_examples()
    vocab = build_vocab_for_sft(examples)
    model = TinyCausalLM(len(vocab), args.hidden_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr)
    before = evaluate_sft(model, vocab, examples)
    start = time.perf_counter()
    for step in range(args.sft_steps):
        loss = sft_loss(model, vocab, examples)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - start
    after = evaluate_sft(model, vocab, examples)
    sample_prompt = "Where is Microsoft headquartered?"
    return {
        "objective": "SFT cross entropy on target completions",
        "model": "TinyCharGRU causal LM",
        "steps": args.sft_steps,
        "examples": len(examples),
        "before": before,
        "after": after,
        "sample_prompt": sample_prompt,
        "sample_greedy_completion": greedy_completion(model, vocab, sample_prompt),
        "elapsed_seconds": round(elapsed, 3),
        "success": after["target_minus_bad"] > before["target_minus_bad"] and after["target_wins"] == len(examples),
    }


def train_simpo(args: argparse.Namespace) -> dict[str, object]:
    examples = build_preference_examples()
    vocab = build_vocab_for_preferences(examples)
    model = TinyCausalLM(len(vocab), args.hidden_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.simpo_lr)
    before = evaluate_simpo(model, vocab, examples)
    start = time.perf_counter()
    last_margin = 0.0
    for step in range(args.simpo_steps):
        loss, margin = simpo_loss(model, vocab, examples, beta=args.beta, gamma=args.gamma)
        last_margin = float(margin.mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - start
    after = evaluate_simpo(model, vocab, examples)
    sample_prompt = "Review this code snippet."
    return {
        "objective": "SimPO preference loss on chosen/rejected completions",
        "model": "TinyCharGRU causal LM",
        "steps": args.simpo_steps,
        "examples": len(examples),
        "beta": args.beta,
        "gamma": args.gamma,
        "before": before,
        "after": after,
        "last_train_margin": round(last_margin, 4),
        "sample_prompt": sample_prompt,
        "sample_greedy_completion": greedy_completion(model, vocab, sample_prompt, max_new_chars=80),
        "elapsed_seconds": round(elapsed, 3),
        "success": after["chosen_minus_rejected"] > before["chosen_minus_rejected"] and after["chosen_wins"] == len(examples),
    }


def write_report(output_dir: Path, report: dict[str, object]) -> Path:
    report_path = output_dir / "training_smoke_report.md"
    sft = report["sft"]
    simpo = report["simpo"]
    text = f"""# 실제 SFT / SimPO 학습 스모크 보고서

작성일: 2026-07-15 KST

## 목적

이번 검증은 Qwen 같은 큰 모델을 오래 돌리는 것이 아니라, CPU에서 아주 작은 causal LM을 실제로 학습시켜 SFT 목적함수와 SimPO 목적함수가 파이프라인 안에서 정상 작동하는지 확인한 것이다.

## SFT 결과

| 항목 | 학습 전 | 학습 후 |
| --- | ---: | ---: |
| target 평균 logp | {sft['before']['target_logp']} | {sft['after']['target_logp']} |
| bad 평균 logp | {sft['before']['bad_logp']} | {sft['after']['bad_logp']} |
| target - bad | {sft['before']['target_minus_bad']} | {sft['after']['target_minus_bad']} |
| target wins | {sft['before']['target_wins']}/{sft['before']['count']} | {sft['after']['target_wins']}/{sft['after']['count']} |

샘플 프롬프트:

```text
{sft['sample_prompt']}
```

greedy 생성:

```text
{sft['sample_greedy_completion']}
```

## SimPO 결과

| 항목 | 학습 전 | 학습 후 |
| --- | ---: | ---: |
| chosen 평균 logp | {simpo['before']['chosen_logp']} | {simpo['after']['chosen_logp']} |
| rejected 평균 logp | {simpo['before']['rejected_logp']} | {simpo['after']['rejected_logp']} |
| chosen - rejected | {simpo['before']['chosen_minus_rejected']} | {simpo['after']['chosen_minus_rejected']} |
| chosen wins | {simpo['before']['chosen_wins']}/{simpo['before']['count']} | {simpo['after']['chosen_wins']}/{simpo['after']['count']} |

샘플 프롬프트:

```text
{simpo['sample_prompt']}
```

greedy 생성:

```text
{simpo['sample_greedy_completion']}
```

## 해석

- SFT는 정답 completion의 확률을 기존 오답보다 높이는지 확인했다.
- SimPO는 chosen completion의 평균 logp가 rejected보다 높아지는지 확인했다.
- 이 검증은 학습 objective와 데이터 경로 검증이다. Qwen/LoRA/QLoRA 본 학습 품질 검증은 별도 단계로 남아 있다.
"""
    report_path.write_text(text, encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiny real SFT and SimPO training smoke tests.")
    parser.add_argument("--out", default="runs/training_smoke")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--sft-steps", type=int, default=180)
    parser.add_argument("--simpo-steps", type=int, default=220)
    parser.add_argument("--sft-lr", type=float, default=3e-3)
    parser.add_argument("--simpo-lr", type=float, default=3e-3)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.cpu_threads))

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    sft = train_sft(args)
    simpo = train_simpo(args)
    report = {
        "run_dir": str(output_dir),
        "seed": args.seed,
        "cpu_threads": args.cpu_threads,
        "sft": sft,
        "simpo": simpo,
        "success": bool(sft["success"] and simpo["success"]),
    }
    (output_dir / "training_smoke_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = write_report(output_dir, report)
    print(json.dumps({"report_json": str(output_dir / "training_smoke_report.json"), "report_md": str(md_path), "success": report["success"], "sft": sft["after"], "simpo": simpo["after"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
