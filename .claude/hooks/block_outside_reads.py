"""PreToolUse hook: deny any tool call or shell command that reads outside the project root.

Reads the hook payload (JSON) from stdin. Prints a deny decision when a path
outside ROOT is referenced; prints nothing (allow normal flow) otherwise.
"""
import json
import os
import re
import sys

ROOT = os.path.normcase(os.path.realpath(r"D:\hanuman_rag"))

# Device paths that are harmless to reference from shell commands.
SAFE_POSIX = {"/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr"}
# Shell-variable / env references that point at the user's home or other dirs.
HOME_REFS = re.compile(
    r"(^~|\$HOME|\$\{HOME\}|\$env:|%[A-Za-z_]+%|\$USERPROFILE|\$TEMP|\$TMP|\$APPDATA)",
    re.IGNORECASE,
)


def inside_root(path: str, cwd: str) -> bool:
    if not os.path.isabs(path):
        path = os.path.join(cwd, path)
    real = os.path.normcase(os.path.realpath(path))
    try:
        return os.path.commonpath([real, ROOT]) == ROOT
    except ValueError:  # different drives
        return False


def posix_to_windows(tok: str) -> str:
    m = re.match(r"^/([a-zA-Z])(/.*)?$", tok)
    if m:
        return f"{m.group(1).upper()}:{(m.group(2) or '/')}"
    return tok


def deny(reason: str) -> None:
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }))
    sys.exit(0)


def check_shell(command: str, cwd: str) -> None:
    if not inside_root(cwd, cwd):
        deny(f"Shell working directory {cwd} is outside {ROOT}.")
    # Split on whitespace and shell operators, then strip quotes.
    for raw in re.split(r"[\s|;&<>(){}`,]+", command):
        for tok in raw.split("="):  # handle --flag=path
            tok = tok.strip("'\"")
            if not tok or "://" in tok:
                continue
            if HOME_REFS.search(tok):
                deny(f"Command references a home/env path ({tok}) outside {ROOT}.")
            if tok.startswith("\\\\"):
                deny(f"Command references a UNC path ({tok}) outside {ROOT}.")
            candidate = None
            if re.match(r"^[A-Za-z]:", tok):
                candidate = tok
            elif tok.startswith("/"):
                if tok in SAFE_POSIX:
                    continue
                if re.match(r"^/[a-zA-Z](/|$)", tok):
                    candidate = posix_to_windows(tok)
                else:
                    deny(f"Command references an absolute path ({tok}) outside {ROOT}.")
            elif ".." in tok.replace("\\", "/").split("/"):
                candidate = tok
            if candidate and not inside_root(candidate, cwd):
                deny(f"Command references {tok}, which is outside {ROOT}.")


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    tool = data.get("tool_name", "")
    inp = data.get("tool_input", {}) or {}
    cwd = data.get("cwd") or os.getcwd()

    if tool in ("Bash", "PowerShell"):
        check_shell(inp.get("command", ""), cwd)
        return

    paths = [inp.get(k) for k in ("file_path", "notebook_path", "path") if inp.get(k)]
    pattern = inp.get("pattern")
    if tool == "Glob" and pattern and (os.path.isabs(pattern) or ".." in pattern):
        paths.append(pattern.split("*")[0] or "/")
    if tool in ("Glob", "Grep") and not inp.get("path"):
        paths.append(cwd)
    for p in paths:
        if not inside_root(posix_to_windows(p), cwd):
            deny(f"{tool} on {p} is blocked: outside {ROOT}.")


if __name__ == "__main__":
    main()
