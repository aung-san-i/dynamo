# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide which halves of the XPU heterogeneous pipeline run.

Called by the changed-files job of .github/workflows/xpu-heterogeneous-run.yml.

Two separate questions, answered separately:

  needs_*  What the CHANGED FILES require (the path table). Computed whenever
           there is a diff, even when nothing runs, so xpu-status-check can
           name the XPU tests a PR's files need that its labels did not ask for.
  run_*    What THIS RUN executes, from the test mode guard resolved. Each
           label runs its own framework and nothing else:
             none    no test label                  -> nothing runs
             vllm    label `xpu-test:vllm`,         -> vLLM only
                     /run_xpu_heterog vllm
             sglang  label `xpu-test:sglang`,       -> SGLang only
                     /run_xpu_heterog sglang
             all     label `xpu-test:all` or        -> vLLM and SGLang
                     both labels above, post-merge,
                     nightly, sync PR, /run_xpu_heterog
                     [all]
  missing_tests
           The frameworks the changed files need but this run did not test
           ("vLLM", "SGLang", "vLLM,SGLang" or empty). When it is not empty,
           xpu-status-check fails if the PR has no test label (mode none), and
           passes with a warning naming the untested framework otherwise.

The path table is the `core`, `vllm` and `sglang` filters of
.github/filters.yaml, with one refinement: `core` lists container/context.yaml,
so before this script any edit there ran both frameworks. A change inside the
`vllm:` block now selects vLLM, one inside `sglang:` selects SGLang, one inside
`trtllm:` or `triton:` selects nothing (this pipeline builds neither), and
anything else (`dynamo:`, a new top-level key) still selects both. If the diff
cannot be read, context.yaml counts as `core`, so the fallback over-tests
rather than under-tests.

Inputs come from the environment, outputs go to $GITHUB_OUTPUT and a table to
$GITHUB_STEP_SUMMARY. `--self-test` runs the classifier tests offline.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

CONTEXT_YAML = "container/context.yaml"
# Top-level context.yaml blocks and what a change inside each one selects.
BLOCK_SELECTS = {"vllm": "vllm", "sglang": "sglang", "trtllm": None, "triton": None}
TOP_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*):")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
MODES = ("none", "all", "vllm", "sglang")


def top_key_by_line(text: str) -> list:
    """Index i holds the top-level key that owns line i+1 ('' before the first)."""
    owner, current = [], ""
    for line in text.splitlines():
        match = TOP_KEY.match(line)
        if match:
            current = match.group(1)
        owner.append(current)
    return owner


def changed_blocks(diff: str, old_text: str, new_text: str) -> set:
    """Top-level keys whose lines a unified diff (-U0) touches, on either side."""
    old_owner, new_owner = top_key_by_line(old_text), top_key_by_line(new_text)
    blocks = set()
    for line in diff.splitlines():
        match = HUNK.match(line)
        if not match:
            continue
        old_start, old_len, new_start, new_len = (
            int(match.group(1)),
            int(match.group(2) if match.group(2) is not None else 1),
            int(match.group(3)),
            int(match.group(4) if match.group(4) is not None else 1),
        )
        for owner, start, length in (
            (old_owner, old_start, old_len),
            (new_owner, new_start, new_len),
        ):
            for number in range(start, start + length):
                if 1 <= number <= len(owner):
                    blocks.add(owner[number - 1])
        # A pure insertion (length 0) between two blocks has no line of its own
        # on the old side; the new side above already names its owner.
    return blocks


def classify_context(blocks: set) -> tuple:
    """(shared, vllm, sglang) selected by a set of changed context.yaml blocks."""
    shared = vllm = sglang = False
    for block in blocks:
        if block in BLOCK_SELECTS:
            selected = BLOCK_SELECTS[block]
            vllm |= selected == "vllm"
            sglang |= selected == "sglang"
        else:
            shared = True
    return shared, vllm, sglang


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def context_blocks(base: str):
    """Changed context.yaml blocks between merge-base(base, HEAD) and HEAD, or None."""
    if not base:
        return None
    try:
        merge_base = git("merge-base", base, "HEAD").strip()
        diff = git("diff", "-U0", merge_base, "HEAD", "--", CONTEXT_YAML)
        old_text = git("show", f"{merge_base}:{CONTEXT_YAML}")
        new_text = git("show", f"HEAD:{CONTEXT_YAML}")
    except subprocess.CalledProcessError as error:
        print(
            f"::warning::Could not diff {CONTEXT_YAML} ({error.stderr.strip()}); counting it as core"
        )
        return None
    return changed_blocks(diff, old_text, new_text)


def load_files(path: Path) -> set:
    names = json.loads(path.read_text())
    if not isinstance(names, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return set(names)


def path_table(core: bool, vllm: bool, sglang: bool, files_dir: str, base: str) -> dict:
    """The path table: what the changed files require."""
    note = ""
    if core and files_dir:
        core_files = load_files(Path(files_dir) / "core_all_modified_files.json")
        if CONTEXT_YAML in core_files:
            blocks = context_blocks(base)
            if blocks is None:
                note = f"{CONTEXT_YAML}: diff unavailable, counted as core"
            else:
                shared, ctx_vllm, ctx_sglang = classify_context(blocks)
                core = bool(core_files - {CONTEXT_YAML}) or shared
                vllm |= ctx_vllm
                sglang |= ctx_sglang
                note = f"{CONTEXT_YAML} blocks changed: {', '.join(sorted(b or '(header)' for b in blocks)) or 'none'}"
    return {"core": core, "vllm": vllm, "sglang": sglang, "note": note}


def select(mode: str, paths: dict) -> dict:
    needs_vllm = paths["core"] or paths["vllm"]
    needs_sglang = paths["core"] or paths["sglang"]
    # Downstream jobs gate on `core || vllm` (vLLM half) and `core || sglang`
    # (SGLang half), so a single-framework mode keeps core off.
    run = {
        "none": (False, False, False),
        "all": (True, True, True),
        "vllm": (False, True, False),
        "sglang": (False, False, True),
    }[mode]
    ran_vllm = run[0] or run[1]
    ran_sglang = run[0] or run[2]
    missing = [
        name
        for name, needed, ran in (
            ("vLLM", needs_vllm, ran_vllm),
            ("SGLang", needs_sglang, ran_sglang),
        )
        if needed and not ran
    ]
    return {
        "run_core": run[0],
        "run_vllm": run[1],
        "run_sglang": run[2],
        "needs_vllm": needs_vllm,
        "needs_sglang": needs_sglang,
        "missing_tests": ",".join(missing),
    }


def main() -> int:
    mode = os.environ.get("TEST_MODE", "")
    if mode not in MODES:
        print(
            f"::error::Unknown test mode '{mode}' (expected one of {', '.join(MODES)})"
        )
        return 1
    diffed = os.environ.get("DIFFED", "false") == "true"
    if diffed:
        paths = path_table(
            os.environ.get("CORE") == "true",
            os.environ.get("VLLM") == "true",
            os.environ.get("SGLANG") == "true",
            os.environ.get("FILES_DIR", ""),
            os.environ.get("MERGE_BASE") or os.environ.get("PR_BASE_SHA") or "",
        )
    else:
        # No diff in these modes (post-merge, nightly, slash command): the
        # requirement is reported as what the mode runs, for the summary only.
        paths = {
            "core": mode == "all",
            "vllm": mode in ("all", "vllm"),
            "sglang": mode in ("all", "sglang"),
            "note": "no diff (mode decides)",
        }
    result = select(mode, paths)

    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        for key, value in result.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            out.write(f"{key}={value}\n")

    def yes(value: bool) -> str:
        return "yes" if value else "no"

    summary = [
        "### 🎯 XPU heterog test selection",
        "| | vLLM | SGLang |",
        "|---|---|---|",
        f"| Required by the changed files | {yes(result['needs_vllm'])} | {yes(result['needs_sglang'])} |",
        f"| Runs in this run (mode `{mode}`) | {yes(result['run_core'] or result['run_vllm'])} | {yes(result['run_core'] or result['run_sglang'])} |",
        "",
        f"Path filters: core={yes(paths['core'])}, vllm={yes(paths['vllm'])}, sglang={yes(paths['sglang'])}. {paths['note']}",
        "",
        f"Needed but not tested: {result['missing_tests'] or 'none'}",
        "",
    ]
    print("\n".join(summary))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as out:
            out.write("\n".join(summary) + "\n")
    return 0


def self_test() -> int:
    old = "a: 1\nvllm:\n  x: 1\n  y: 2\nsglang:\n  z: 3\ntrtllm:\n  t: 4\n"
    cases = [
        # (diff hunk header, new text, expected blocks)
        ("@@ -3 +3 @@", old.replace("x: 1", "x: 9"), {"vllm"}),
        ("@@ -6 +6 @@", old.replace("z: 3", "z: 9"), {"sglang"}),
        ("@@ -8 +8 @@", old.replace("t: 4", "t: 9"), {"trtllm"}),
        ("@@ -1 +1 @@", old.replace("a: 1", "a: 2"), {"a"}),
        # insertion after vllm.y (old line 4), new line 5
        ("@@ -4,0 +5 @@", old.replace("  y: 2\n", "  y: 2\n  w: 0\n"), {"vllm"}),
        # deletion of sglang.z (old line 6), nothing on the new side
        ("@@ -6 +5,0 @@", old.replace("  z: 3\n", ""), {"sglang"}),
    ]
    failed = 0
    for header, new, expected in cases:
        got = changed_blocks(header, old, new)
        if got != expected:
            failed += 1
            print(f"FAIL {header}: {got} != {expected}")
    checks = [
        (classify_context({"vllm"}), (False, True, False)),
        (classify_context({"sglang"}), (False, False, True)),
        (classify_context({"trtllm", "triton"}), (False, False, False)),
        (classify_context({"dynamo"}), (True, False, False)),
        (classify_context({"vllm", "sglang"}), (False, True, True)),
    ]
    for got, expected in checks:
        if got != expected:
            failed += 1
            print(f"FAIL {got} != {expected}")

    # Every label combination against every kind of change. Columns: what the
    # vLLM half runs (core||vllm), what the SGLang half runs (core||sglang),
    # and what xpu-status-check is told is missing.
    files = {
        "sglang-only": {"core": False, "vllm": False, "sglang": True},
        "vllm-only": {"core": False, "vllm": True, "sglang": False},
        "core": {"core": True, "vllm": False, "sglang": False},
        "docs": {"core": False, "vllm": False, "sglang": False},
    }
    matrix = [
        # (mode, change, runs vLLM, runs SGLang, missing_tests)
        ("none", "sglang-only", False, False, "SGLang"),
        ("none", "vllm-only", False, False, "vLLM"),
        ("none", "core", False, False, "vLLM,SGLang"),
        ("none", "docs", False, False, ""),
        ("vllm", "sglang-only", True, False, "SGLang"),
        ("vllm", "vllm-only", True, False, ""),
        ("vllm", "core", True, False, "SGLang"),
        ("vllm", "docs", True, False, ""),
        ("sglang", "sglang-only", False, True, ""),
        ("sglang", "vllm-only", False, True, "vLLM"),
        ("sglang", "core", False, True, "vLLM"),
        ("sglang", "docs", False, True, ""),
        ("all", "sglang-only", True, True, ""),
        ("all", "vllm-only", True, True, ""),
        ("all", "core", True, True, ""),
        ("all", "docs", True, True, ""),
    ]
    for mode, change, want_vllm, want_sglang, want_missing in matrix:
        got = select(mode, files[change])
        runs_vllm = got["run_core"] or got["run_vllm"]
        runs_sglang = got["run_core"] or got["run_sglang"]
        if (runs_vllm, runs_sglang, got["missing_tests"]) != (
            want_vllm,
            want_sglang,
            want_missing,
        ):
            failed += 1
            print(
                f"FAIL mode={mode} change={change}: vllm={runs_vllm} "
                f"sglang={runs_sglang} missing='{got['missing_tests']}'"
            )
    total = len(cases) + len(checks) + len(matrix)
    print(f"{total - failed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(self_test() if "--self-test" in sys.argv else main())
