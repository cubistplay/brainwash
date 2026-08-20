"""Small OAuth-CLI backed LLM client.

This intentionally does not use OPENAI_API_KEY or ANTHROPIC_API_KEY. It calls
the locally authenticated Codex CLI / Claude Code CLI, matching the runbook in
api/oauth-cli-runbook.md.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Provider = Literal["codex", "claude"]


@dataclass(frozen=True)
class OAuthCliConfig:
    gpt_model: str = os.environ.get("LINK_GPT_MODEL", "gpt-5.5")
    claude_model: str = os.environ.get("LINK_CLAUDE_MODEL", "opus")
    timeout_s: int = int(os.environ.get("LINK_CLI_TIMEOUT", "300"))
    retries: int = int(os.environ.get("LINK_CLI_RETRIES", "2"))
    cwd: Path = Path.cwd()


class OAuthCliError(RuntimeError):
    pass


def _cache_dir() -> Path | None:
    enabled = os.environ.get("LINK_LLM_CACHE", "").lower() in {"1", "true", "yes", "on"}
    configured = os.environ.get("LINK_LLM_CACHE_DIR")
    if not enabled and not configured:
        return None
    return Path(configured) if configured else Path(__file__).resolve().parent / ".llm_cache"


def _cache_key(provider: str, model: str, system: str, prompt: str) -> str:
    payload = {
        "provider": provider,
        "model": model,
        "system": system,
        "prompt": prompt,
        "mode": "oauth-cli-no-tools-v1",
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_read(provider: str, model: str, system: str, prompt: str) -> str | None:
    directory = _cache_dir()
    if directory is None:
        return None
    path = directory / provider / f"{_cache_key(provider, model, system, prompt)}.txt"
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        return None
    return None


def _cache_write(provider: str, model: str, system: str, prompt: str, text: str) -> None:
    directory = _cache_dir()
    if directory is None:
        return
    path = directory / provider / f"{_cache_key(provider, model, system, prompt)}.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _base_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["LINK_AUTH_MODE"] = "oauth_cli"
    env["LINK_LIVE"] = "1"
    env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] = "1"

    # Keep stale paid API-key credentials from shadowing local OAuth login.
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        env.pop(key, None)

    return env


def _find_claude_exe(env: dict[str, str]) -> str:
    configured = env.get("LINK_CLAUDE_EXE")
    if configured and Path(configured).exists():
        return configured

    userprofile = env.get("USERPROFILE")
    candidates: list[Path] = []
    if userprofile:
        profile = Path(userprofile)
        candidates.append(profile / ".local" / "bin" / "claude.exe")
        candidates.extend(
            sorted(
                (profile / ".vscode" / "extensions").glob(
                    "anthropic.claude-code-*"
                    "/resources/native-binary/claude.exe"
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        )

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    found = shutil.which("claude")
    if found:
        return found

    raise OAuthCliError("Claude CLI was not found. Run 'claude auth login' after installing Claude Code.")


def _windows_command(command: list[str]) -> list[str]:
    if os.name != "nt":
        return command
    if command and Path(command[0]).name.lower() in {"cmd.exe", "cmd", "powershell.exe", "powershell"}:
        return command
    return ["cmd.exe", "/d", "/c", subprocess.list2cmdline(command)]


def _run(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    timeout_s: int,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    launch_command = _windows_command(command)
    try:
        return subprocess.run(
            launch_command,
            cwd=str(cwd),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=input_text,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OAuthCliError(f"Command timed out after {timeout_s}s: {command[0]}") from exc
    except OSError as exc:
        raise OAuthCliError(f"Failed to launch {command[0]}: {exc}") from exc


def codex_complete(prompt: str, *, system: str = "", config: OAuthCliConfig | None = None) -> str:
    cfg = config or OAuthCliConfig()
    cached = _cache_read("codex", cfg.gpt_model, system, prompt)
    if cached is not None:
        return cached

    env = _base_env()
    env["LINK_GPT_MODEL"] = cfg.gpt_model

    full_prompt = prompt if not system else f"{system}\n\n{prompt}"
    last_error = ""
    for attempt in range(cfg.retries + 1):
        if os.name == "nt":
            proc = _run_codex_windows(full_prompt, env=env, cfg=cfg)
        else:
            command = [
                "codex",
                "exec",
                "--ephemeral",
                "--ignore-rules",
                "--skip-git-repo-check",
                "-m",
                cfg.gpt_model,
                "-s",
                "read-only",
                "--json",
                full_prompt,
            ]
            proc = _run(command, env=env, cwd=cfg.cwd, timeout_s=cfg.timeout_s)

        if proc.returncode == 0:
            last_message = ""
            for raw_line in proc.stdout.splitlines():
                line = raw_line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item = event.get("item") or {}
                if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                    last_message = item.get("text") or ""
            if last_message:
                result = last_message.strip()
                _cache_write("codex", cfg.gpt_model, system, prompt, result)
                return result
            last_error = f"Codex CLI completed but no agent message was parsed:\n{proc.stdout}"
        else:
            detail = (proc.stderr or proc.stdout).strip()
            last_error = f"Codex CLI failed with exit code {proc.returncode}:\n{detail}"

        if attempt < cfg.retries:
            time.sleep(min(2 ** attempt, 8))

    raise OAuthCliError(last_error)


def _run_codex_windows(
    prompt: str,
    *,
    env: dict[str, str],
    cfg: OAuthCliConfig,
) -> subprocess.CompletedProcess[str]:
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "-m",
        cfg.gpt_model,
        "-s",
        "read-only",
        "--json",
        "-",
    ]
    return _run(command, env=env, cwd=cfg.cwd, timeout_s=cfg.timeout_s, input_text=prompt)


def claude_complete(prompt: str, *, system: str = "", config: OAuthCliConfig | None = None) -> str:
    cfg = config or OAuthCliConfig()
    cached = _cache_read("claude", cfg.claude_model, system, prompt)
    if cached is not None:
        return cached

    env = _base_env()
    env["LINK_CLAUDE_MODEL"] = cfg.claude_model

    claude_exe = _find_claude_exe(env)
    env["LINK_CLAUDE_EXE"] = claude_exe

    launcher = "claude" if os.name == "nt" else claude_exe
    command = [
        launcher,
        "--print",
        "--model",
        cfg.claude_model,
        "--permission-mode",
        "dontAsk",
        "--no-session-persistence",
        "--tools=",
        "--disable-slash-commands",
    ]
    if system:
        command.extend(["--system-prompt", system])
    last_error = ""
    for attempt in range(cfg.retries + 1):
        proc = _run(command, env=env, cwd=cfg.cwd, timeout_s=cfg.timeout_s, input_text=prompt)
        if proc.returncode == 0 and proc.stdout.strip():
            result = proc.stdout.strip()
            _cache_write("claude", cfg.claude_model, system, prompt, result)
            return result
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            last_error = f"Claude CLI failed with exit code {proc.returncode}:\n{detail}"
        else:
            last_error = "Claude CLI completed but returned an empty response."
        if attempt < cfg.retries:
            time.sleep(min(2 ** attempt, 8))

    raise OAuthCliError(last_error)


def complete(provider: Provider, prompt: str, *, system: str = "", config: OAuthCliConfig | None = None) -> str:
    if provider == "codex":
        return codex_complete(prompt, system=system, config=config)
    if provider == "claude":
        return claude_complete(prompt, system=system, config=config)
    raise ValueError(f"Unknown provider: {provider}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Call Codex or Claude through local OAuth CLI login.")
    parser.add_argument("--provider", choices=["codex", "claude"], required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default="")
    parser.add_argument("--gpt-model", default=os.environ.get("LINK_GPT_MODEL", "gpt-5.5"))
    parser.add_argument("--claude-model", default=os.environ.get("LINK_CLAUDE_MODEL", "opus"))
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("LINK_CLI_TIMEOUT", "300")))
    parser.add_argument("--retries", type=int, default=int(os.environ.get("LINK_CLI_RETRIES", "2")))
    args = parser.parse_args(argv)

    config = OAuthCliConfig(
        gpt_model=args.gpt_model,
        claude_model=args.claude_model,
        timeout_s=args.timeout,
        retries=args.retries,
    )

    try:
        print(complete(args.provider, args.prompt, system=args.system, config=config))
    except OAuthCliError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
