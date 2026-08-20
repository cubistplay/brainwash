"""Standard provider-API LLM client for reproducible experiments.

Credentials use the normal SDK environment variables:

- Anthropic: ANTHROPIC_API_KEY
- OpenAI: OPENAI_API_KEY

Model names can be overridden with CLAUDE_MODEL and OPENAI_MODEL. The experiment
scripts use provider="claude" by default.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Literal

Provider = Literal["claude", "openai", "codex"]


@dataclass(frozen=True)
class LLMConfig:
    claude_model: str = os.environ.get("CLAUDE_MODEL", "claude-opus-4-1")
    openai_model: str = os.environ.get("OPENAI_MODEL", "gpt-5.5")
    max_tokens: int = int(os.environ.get("LLM_MAX_TOKENS", "2048"))


class LLMClientError(RuntimeError):
    pass


def claude_complete(prompt: str, *, system: str = "", config: LLMConfig | None = None) -> str:
    cfg = config or LLMConfig()
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        raise LLMClientError("Install the Anthropic SDK: python -m pip install anthropic") from exc

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMClientError("ANTHROPIC_API_KEY is not set.")

    client = Anthropic()
    kwargs = {
        "model": cfg.claude_model,
        "max_tokens": cfg.max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    parts = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def openai_complete(prompt: str, *, system: str = "", config: LLMConfig | None = None) -> str:
    cfg = config or LLMConfig()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMClientError("Install the OpenAI SDK: python -m pip install openai") from exc

    if not os.environ.get("OPENAI_API_KEY"):
        raise LLMClientError("OPENAI_API_KEY is not set.")

    client = OpenAI()
    input_messages = []
    if system:
        input_messages.append({"role": "system", "content": system})
    input_messages.append({"role": "user", "content": prompt})

    response = client.responses.create(
        model=cfg.openai_model,
        input=input_messages,
        max_output_tokens=cfg.max_tokens,
    )
    text = getattr(response, "output_text", None)
    if text:
        return text.strip()

    parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) in {"output_text", "text"}:
                parts.append(getattr(content, "text", ""))
    return "\n".join(parts).strip()


def complete(provider: Provider, prompt: str, *, system: str = "", config: LLMConfig | None = None) -> str:
    if provider == "claude":
        return claude_complete(prompt, system=system, config=config)
    if provider in {"openai", "codex"}:
        return openai_complete(prompt, system=system, config=config)
    raise ValueError(f"Unknown provider: {provider}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Call an LLM through standard provider APIs.")
    parser.add_argument("--provider", choices=["claude", "openai", "codex"], required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default="")
    parser.add_argument("--claude-model", default=os.environ.get("CLAUDE_MODEL", "claude-opus-4-1"))
    parser.add_argument("--openai-model", default=os.environ.get("OPENAI_MODEL", "gpt-5.5"))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("LLM_MAX_TOKENS", "2048")))
    args = parser.parse_args(argv)

    config = LLMConfig(
        claude_model=args.claude_model,
        openai_model=args.openai_model,
        max_tokens=args.max_tokens,
    )

    try:
        print(complete(args.provider, args.prompt, system=args.system, config=config))
    except LLMClientError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
