# OAuth CLI usage

This folder now supports local OAuth-based model calls without paid API-key
balance.

## One-time login

Run these in PowerShell if the machine is not logged in yet:

```powershell
codex login
claude auth login
```

Expected checks:

```powershell
codex login status
claude auth status
```

`codex login status` should say it is logged in using ChatGPT. `claude auth
status` should show `loggedIn: true` and a Max subscription if the account has
that entitlement.

## Load environment

```powershell
.\api\oauth-cli-env.ps1
```

This sets:

- `LINK_AUTH_MODE=oauth_cli`
- `LINK_GPT_MODEL=gpt-5.5`
- `LINK_CLAUDE_MODEL=opus`
- `LINK_CLAUDE_EXE` pinned to a native `claude.exe`
- `CLAUDE_CODE_DISABLE_1M_CONTEXT=1`

It also removes `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and
`CLAUDE_CODE_OAUTH_TOKEN` from the current process so stale API-key credentials
do not shadow local OAuth login.

## Smoke test

If direct PowerShell execution is unstable in this environment, use the explicit
PowerShell host form:

```powershell
cmd /c powershell -NoProfile -ExecutionPolicy Bypass -File api\smoke-oauth-cli.ps1
```

Expected result:

```text
Codex: OK
Claude: OK
```

## Python calls

```python
from api.oauth_cli_client import complete

print(complete("codex", "Reply with exactly OK. Do not run commands."))
print(complete("claude", "Reply with exactly OK."))
```

Claude calls run through Claude Code CLI print mode with tools disabled
(`--tools=`) and slash commands disabled. This is still CLI OAuth, not a raw
Anthropic API key call.

Or from PowerShell:

```powershell
py api\oauth_cli_client.py --provider codex --prompt "Reply with exactly OK. Do not run commands."
py api\oauth_cli_client.py --provider claude --prompt "Reply with exactly OK."
```

The Codex path intentionally defaults to `gpt-5.5`; this local ChatGPT-auth
Codex installation rejected `gpt-5` during smoke testing.
