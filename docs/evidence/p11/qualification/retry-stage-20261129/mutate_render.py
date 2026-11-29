#!/usr/bin/python3
"""Prove the new render test bites where the old direct test did not.

Mutant M1 restores the pre-fix shape: render the error first and paint the header on
that response. Expected: the new test fails, the old one still passes.
Mutant M2 keeps the ApiError route but drops the interval. Expected: both fail.
"""
import pathlib
import subprocess
import sys

SRC = pathlib.Path("/mnt/turnstone-build-ssd/w-fit-esc/crates/switchyard-server/src/lib.rs")
ORIGINAL = """    let mut error = ApiError::new(status, message, "upstream_error", code);
    if let Some(seconds) = retry_after_secs {
        error = error.with_retry_after(seconds);
    }
    let mut response = error.into_response(WireFormat::OpenAiChat);"""

M1 = """    let mut response = error_response(status, message, "upstream_error", code);
    if let Some(seconds) = retry_after_secs
        && let Ok(value) = HeaderValue::from_str(&seconds.to_string())
    {
        response.headers_mut().insert(RETRY_AFTER, value);
    }"""

M2 = """    let _ = retry_after_secs;
    let mut response = ApiError::new(status, message, "upstream_error", code)
        .into_response(WireFormat::OpenAiChat);"""

ENV = {
    "HOME": "/var/lib/turnstone",
    "PATH": "/var/lib/turnstone/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
    "CARGO_TARGET_DIR": "/mnt/turnstone-build-ssd/target-w-fit-esc",
    "TMPDIR": "/var/tmp",
    "CARGO_INCREMENTAL": "0",
}


def run(filter_: str) -> tuple[int, str]:
    proc = subprocess.run(
        ["cargo", "test", "-p", "switchyard-server", "--lib", filter_],
        cwd="/mnt/turnstone-build-ssd/w-fit-esc",
        env=ENV,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    source = SRC.read_text()
    if ORIGINAL not in source:
        print("FAIL: original block not found; refusing to mutate")
        return 2
    failures = 0
    for name, replacement, expect in (
        ("M1-old-shape", M1, {"new": 101, "old": 0}),
        ("M2-interval-dropped", M2, {"new": 101, "old": 101}),
    ):
        SRC.write_text(source.replace(ORIGINAL, replacement, 1))
        try:
            rc_new, out_new = run("upstream_retry_after_survives_the_wire_format_render")
            rc_old, out_old = run("upstream_retry_after_is_forwarded_but_local_refusals")
            print(f"{name}: new rc={rc_new} old rc={rc_old}")
            if rc_new == expect["new"] and rc_old == expect["old"]:
                print(f"  KILLED as expected")
            else:
                failures += 1
                print(f"  UNEXPECTED — new:{out_new[-1500:]} old:{out_old[-800:]}")
        finally:
            SRC.write_text(source)
    rc, out = run("upstream_retry_after")
    print(f"restored: rc={rc} {out.strip().splitlines()[-1] if out.strip() else ''}")
    return 1 if failures or rc != 0 else 0


if __name__ == "__main__":
    sys.exit(main())
