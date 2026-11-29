#!/usr/bin/python3
"""Prove the SDK-suppression test bites on both protocol arms.

M1 removes the Anthropic arm's max_retries=0 (the gap this round closed).
M2 removes the OpenAI arm's, keeping the direct-provider branch untouched.
Each must fail its own arm's case and no other.
"""
import pathlib
import subprocess
import sys

SRC = pathlib.Path(
    "/var/tmp/audit-v194/privdev/workspace/turnstone/turnstone/core/providers/__init__.py"
)
PY = "/var/tmp/audit-v194/testenv-v194/bin/python"
CWD = "/var/tmp/audit-v194/privdev/workspace/turnstone"
TEST = "tests/test_switchyard_sdk_retry.py"
ENV = {"TMPDIR": "/var/tmp", "PATH": "/usr/local/bin:/usr/bin:/bin",
       "HOME": "/var/lib/turnstone"}

ANTHROPIC = '        kwargs["max_retries"] = 0\n        return anthropic.Anthropic(**kwargs)'
OPENAI_ROUTED = '''                http_client=http_client,
                max_retries=0,
            )'''


def run():
    p = subprocess.run([PY, "-m", "pytest", TEST, "-q", "--no-header", "-p", "no:cacheprovider"],
                       cwd=CWD, env=ENV, capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    summary = [line for line in out.splitlines() if " passed" in line or " failed" in line]
    return p.returncode, (summary[-1] if summary else out[-300:])


def main():
    source = SRC.read_text()
    if ANTHROPIC not in source or OPENAI_ROUTED not in source:
        print("FAIL: anchors missing")
        return 2
    failures = 0
    for name, old, new in (
        ("M1-anthropic-arm", ANTHROPIC, '        return anthropic.Anthropic(**kwargs)'),
        ("M2-openai-arm", OPENAI_ROUTED, '''                http_client=http_client,
            )'''),
    ):
        SRC.write_text(source.replace(old, new, 1))
        try:
            rc, summary = run()
            print(f"{name}: rc={rc} {summary}")
            if rc == 0:
                failures += 1
                print("  SURVIVED — the suite did not notice")
            else:
                print("  KILLED")
        finally:
            SRC.write_text(source)
    rc, summary = run()
    print(f"restored: rc={rc} {summary}")
    return 1 if failures or rc != 0 else 0


if __name__ == "__main__":
    sys.exit(main())
