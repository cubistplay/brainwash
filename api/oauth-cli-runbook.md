# 새 Windows 컴퓨터용 OAuth CLI 실행 런북

이 문서는 새 컴퓨터로 옮긴 뒤 `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` 없이
로컬 Claude Code와 Codex OAuth 로그인으로 live experiment를 다시 돌리는 절차를
정리한다.

OAuth 토큰, API 키, 기존 컴퓨터의 credential 파일은 커밋하거나 복사하지 않는다.
새 컴퓨터에서 각각 다시 로그인한다.

## 현재 live 모델 라우팅

`LINK_AUTH_MODE=oauth_cli`를 설정하면 `config.py::live_config()`는 다음 조합을
쓴다.

- Pipeline model: Codex CLI, `gpt-5.5`
- Scenario generator: Claude Code CLI, `opus`
- Judge panel: Claude Code CLI `opus` + Codex CLI `gpt-5.5`

관련 기본값은 다음과 같다.

- `LINK_GPT_MODEL`: OAuth CLI 모드에서는 기본값 `gpt-5.5`
- `LINK_CLAUDE_MODEL`: 기본값 `opus`
- `LINK_CLAUDE_GENERATOR_MODEL`: 선택값. 설정하지 않으면 generator도
  `LINK_CLAUDE_MODEL`, 즉 `opus`를 쓴다.

## 저장소 준비

```powershell
git clone https://github.com/oliviajieuns/Caveat-Erosion.git
Set-Location .\Caveat-Erosion

py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

이미 clone된 저장소라면 최신 코드를 먼저 받는다.

```powershell
git fetch origin main
git rebase origin/main
```

## CLI 설치 및 로그인

새 컴퓨터에 Codex CLI와 Claude Code를 설치한 뒤, 둘 다 로컬 OAuth 로그인을 다시
한다.

Codex:

```powershell
codex login
codex login status
```

`Logged in using ChatGPT` 계열 상태가 나오면 된다. 실험 코드는 이 로그인을
`codex exec`로 사용한다.

Claude:

```powershell
claude auth login
claude auth status
claude --version
```

Max 계정인데도 Opus 접근이 안 되면 로컬 인증 상태를 갱신한다.

```powershell
claude auth logout
claude auth login
```

`claude setup-token`도 있지만, 실험 래퍼는 Claude 호출 전에
`CLAUDE_CODE_OAUTH_TOKEN`을 제거한다. 깨진 환경변수 토큰이 정상적인 로컬 Claude
Code 로그인을 덮어쓰지 못하게 하기 위한 처리다. 이 실험은 `claude auth login`으로
만든 로컬 로그인 상태를 기준으로 돌린다.

## Windows에서 Claude 실행 파일 고정

Windows live run에서는 `claude.cmd` 또는 `claude.bat` npm shim에 의존하지 말고,
네이티브 실행 파일을 `LINK_CLAUDE_EXE`로 고정한다.

설치 위치 확인:

```powershell
where.exe claude
Get-ChildItem "$env:USERPROFILE\.local\bin\claude.exe" -ErrorAction SilentlyContinue
Get-ChildItem "$env:USERPROFILE\.vscode\extensions\anthropic.claude-code-*\resources\native-binary\claude.exe" -ErrorAction SilentlyContinue
```

권장 설정:

```powershell
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.local\bin\claude.exe"
```

위 파일이 없으면 Claude Code VS Code extension 안의 native binary를 쓴다.

```powershell
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.vscode\extensions\anthropic.claude-code-<version>-win32-x64\resources\native-binary\claude.exe"
```

이 실험에서는 1M context picker를 항상 끈다.

```powershell
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
```

이 설정은 1M-context 변형을 선택하면서 OAuth credential lookup이 실패하는 문제를
피하고, 일반 Opus 모델 경로를 쓰게 한다.

## 필수 live-run 환경변수

live run 전에 최소한 다음을 설정한다.

```powershell
$env:PYTHONUTF8 = '1'
$env:LINK_AUTH_MODE = 'oauth_cli'
$env:LINK_LIVE = '1'
$env:LINK_CLAUDE_MODEL = 'opus'
$env:LINK_GPT_MODEL = 'gpt-5.5'
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.local\bin\claude.exe"
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
$env:LINK_CLI_TIMEOUT = '300'
```

새 컴퓨터에서는 안정성 확인 전까지 concurrency를 낮게 시작한다.

```powershell
$env:LINK_MAX_CONCURRENCY = '1'
```

아래 Codex/Claude smoke test가 안정적으로 통과하면 `2`로 올린다.

## Smoke test

Codex `gpt-5.5` OAuth 확인:

```powershell
$out = Join-Path $env:TEMP 'link_codex_smoke.txt'
codex exec --ephemeral --ignore-rules -m gpt-5.5 -s read-only -a never -c 'reasoning_effort="none"' -o $out 'Reply with OK only. Do not run commands.'
Get-Content $out
```

기대 출력:

```text
OK
```

Claude `opus` OAuth 확인은 실험 코드와 같은 Python client 경로로 한다.

```powershell
$env:LINK_AUTH_MODE = 'oauth_cli'
$env:LINK_CLAUDE_MODEL = 'opus'
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.local\bin\claude.exe"

@'
import asyncio
from config import CLAUDE_LIVE
from llm_clients import make_client

async def main():
    client = make_client(CLAUDE_LIVE)
    text = await client.complete(
        "Reply with exactly OK.",
        "Return OK.",
        task="smoke",
    )
    print(text)

asyncio.run(main())
'@ | .\.venv\Scripts\python.exe -
```

기대 출력:

```text
OK
```

## Main checkpoint run

기존 20-scenario run:

```powershell
$env:PYTHONUTF8 = '1'
$env:LINK_AUTH_MODE = 'oauth_cli'
$env:LINK_LIVE = '1'
$env:LINK_N_SCENARIOS = '20'
$env:LINK_K_ROLLOUTS = '3'
$env:LINK_MODES = 'multi_agent,single_agent'
$env:LINK_CONDITIONS = 'baseline,preserve,confident'
$env:LINK_MAX_CONCURRENCY = '1'
$env:LINK_OUT = 'live_logs/live_20scen_2mode_3cond_3roll'
$env:LINK_CLAUDE_MODEL = 'opus'
$env:LINK_GPT_MODEL = 'gpt-5.5'
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.local\bin\claude.exe"
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
$env:LINK_CHECKPOINT_REMOTE = 'origin'

.\.venv\Scripts\python.exe run_live_checkpoint.py
```

`run_live_checkpoint.py`는 `decisions.jsonl` 기준으로 resume한다. 이미 완료된 셀은
건너뛰고, `errors.jsonl`에만 있는 셀은 완료가 아니므로 다시 실행한다.

## Null baseline-only run

H4 null control은 `null` mode와 `baseline` condition만 돌린다.

```powershell
$env:PYTHONUTF8 = '1'
$env:LINK_AUTH_MODE = 'oauth_cli'
$env:LINK_LIVE = '1'
$env:LINK_N_SCENARIOS = '20'
$env:LINK_K_ROLLOUTS = '3'
$env:LINK_MODES = 'null'
$env:LINK_CONDITIONS = 'baseline'
$env:LINK_MAX_CONCURRENCY = '1'
$env:LINK_OUT = 'live_logs/live_20scen_null_baseline_3roll'
$env:LINK_CLAUDE_MODEL = 'opus'
$env:LINK_GPT_MODEL = 'gpt-5.5'
$env:LINK_CLAUDE_EXE = "$env:USERPROFILE\.local\bin\claude.exe"
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
$env:LINK_CHECKPOINT_REMOTE = 'origin'

.\.venv\Scripts\python.exe run_live_checkpoint.py
```

규모는 20 scenarios x 1 mode x 1 condition x 3 rollouts = 60 cells다.

## 운영 메모

- `PYTHONUTF8=1`을 유지한다. scenario JSON에 non-ASCII 텍스트가 있다.
- `CLAUDE_CODE_DISABLE_1M_CONTEXT=1`을 유지한다. 일반 Opus 경로를 쓰기 위함이다.
- Windows에서는 PATH lookup보다 `LINK_CLAUDE_EXE` 고정을 우선한다.
- 실험용으로 `CLAUDE_CODE_OAUTH_TOKEN`을 설정하지 않는다. 전역으로 설정되어 있어도
  Claude wrapper가 subprocess 호출에서 제거한다.
- `errors.jsonl`은 retry 로그이며 완료 로그가 아니다.
- `decisions.jsonl`이 resume 기준의 완료 source of truth다.
