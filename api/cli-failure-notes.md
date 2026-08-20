# Windows CLI Failure Notes

## 2026-06-28 Caveat-Erosion live run

Run affected:

- `live_logs/live_20scen_2mode_3cond_3roll`

Root cause:

- During the failed run window, `claude` resolved to an npm `.cmd` shim.
- On Windows, `asyncio.create_subprocess_exec()` cannot directly launch `.cmd`
  or `.bat` files.
- This caused many retryable cells to fail in the Claude judge step.

Observed errors:

- `RuntimeError(... The batch file cannot be found ...)`
- `FileNotFoundError(WinError 2, 'The system cannot find the file specified')`

Known-good state:

- `claude` resolving to a native executable works.
- Verified native executable example:
  `C:\Users\olivi\.local\bin\claude.exe`
- The same Python subprocess call returned `rc=0` and `stdout=4` in a smoke
  test when using the native executable.

Preflight before future OAuth CLI runs:

```powershell
where.exe claude
claude --version
```

Mitigation in code:

- `llm_clients.py` supports `LINK_CLAUDE_EXE` to pin a known-good Claude
  executable.
- If `claude` resolves to `.cmd` or `.bat` on Windows, the wrapper now launches
  it through `cmd.exe /c`.

Recommended run setting on Windows:

```powershell
$env:LINK_CLAUDE_EXE = 'C:\Users\olivi\.local\bin\claude.exe'
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = '1'
```

`CLAUDE_CODE_DISABLE_1M_CONTEXT=1` avoids the Claude Code picker selecting a
1M-context model variant that can fail OAuth credential lookup even when the
same account can use a 200k-context Opus model.
