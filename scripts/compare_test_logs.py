#!/usr/bin/env python3
"""Compare two logs of a Rust test binary test by test.

Both logs must come from the same test binary (or from a binary before
and after a refactoring) run with `--test-threads=1 --nocapture`. The
harness prints `test NAME ... ` without a newline; the output of the
test follows, and the result word (`ok`, `FAILED`) then stands alone on
the last line of the block. A test that printed nothing closes its own
`test NAME ... ` line with the result word.

Every test present on both sides is put in the first class whose
normalization makes its two blocks equal:

    same       the blocks are identical
    timing     equal once timings are masked (number + time unit,
               `elapsed=`, and runs of blanks)
    lines      equal once source positions are masked too (panic
               locations `file.rs:12:34`, the code-frame gutter `NNN |`,
               the path of the `Running` line, the test count)
    reason     equal once the reason printed with `ignored` is masked
               (it is documentation, not a result)
    hook       equal once the one-time panic-hook note
               (`note: run with ...RUST_BACKTRACE=1`) is dropped
    position   equal once source positions, tied worst-deviation
               locations and the `--mask` regular expressions are masked
    different  none of the above

Cargo's own status lines (`Compiling`, `Finished`, `Running`, ...) are
dropped before the blocks are cut, so a direct run of a binary and a
`cargo test` run of the same binary compare as `same`.

Test names can be mapped with `--map OLD=NEW` (a module prefix,
without the trailing `::`, replaced in the names of the first log) when
a refactoring moved modules; `--rewrite OLD=NEW` replaces a text (the
path of a moved source file in the panic locations) in the first log.

Usage:
    scripts/compare_test_logs.py [--map OLD=NEW] [--rewrite OLD=NEW] [--mask RE]
                                 [--show CLASS] [--json FILE]
                                 A.log B.log [A.log B.log ...]

The exit status is 0 when no test is `different` (or in a class given
with `--fail-on`), 1 otherwise.
"""

import argparse
import difflib
import json
import re
import sys

CLASSES = ["same", "timing", "lines", "reason", "hook", "position", "different"]

# the start of a block: `test NAME ... ` or `test NAME - should panic ... `
START = re.compile(r"^test (\S+)( - should panic)? \.\.\. ?")
# the result word of a block
STATUS = re.compile(r"^(ok|FAILED|ignored)\b")
# cargo's own status lines
CARGO = re.compile(r"^\s*(Compiling|Finished|Fresh|Running|Downloading|Downloaded|Updating|Locking|Adding)\b")
# the footer of the harness
FOOTER = re.compile(r"^(failures:|test result:)")

TIMING = [
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ns|µs|ms|s)\b"), "<T>"),
    (re.compile(r"elapsed=\S+"), "elapsed=<T>"),
]
POSITION = [
    (re.compile(r"(\S+\.rs):\d+:\d+"), r"\1:<L>"),
    (re.compile(r"^(\s*)\d+ \|"), r"\1<L> |"),
    # the thread id of a panic message changes from run to run
    (re.compile(r"(thread '[^']*') \(\d+\)"), r"\1 (<TID>)"),
    # tests/ppsc_ref prints its worst deviation with its location; two
    # locations tied within the printed digits alternate from run to run
    # while the value and the two numbers stay the same
    (re.compile(r'(worst\s+\S+\s+)\("[^"]*",\s*\d+,\s*\d+\)'), r"\1(<LOC>)"),
]
HOOK_NOTE = re.compile(r"note: run with `RUST_BACKTRACE=1`")
# the reason printed with `ignored` is documentation, not a result
IGNORED = re.compile(r"^(test \S+(?: - should panic)? \.\.\. )ignored, .*$")


def cut(text):
    """Split a log into (header, {name: block}, footer).

    A block is complete once its status word was seen: on the first
    line (a test that printed nothing) or alone on a later line. The
    footer starts at the first `failures:` line seen after a complete
    block.
    """
    header, blocks, footer = [], {}, []
    current, complete, in_footer = None, True, False
    for line in text.split("\n"):
        if CARGO.match(line):
            continue
        if not in_footer and complete and FOOTER.match(line):
            in_footer = True
        if in_footer:
            footer.append(line)
            continue
        m = START.match(line)
        if m:
            name = m.group(1)
            if name in blocks:
                raise SystemExit(f"duplicate test name in one log: {name}")
            current = [line]
            blocks[name] = current
            complete = bool(STATUS.match(line[m.end():]))
            continue
        if current is None:
            header.append(line)
        else:
            current.append(line)
            # a blank line is never a status word: the harness prints one
            # right after a completed block when the failures follow
            if line.strip():
                complete = bool(STATUS.match(line))
    return header, blocks, footer


def normalize(lines, masks, stage):
    out = []
    for line in lines:
        if stage >= 1:
            line = line.rstrip()
            for rx, rep in TIMING:
                line = rx.sub(rep, line)
            line = re.sub(r" {2,}", " ", line)
        if stage >= 2:
            for rx, rep in POSITION:
                line = rx.sub(rep, line)
        if stage >= 3:
            line = IGNORED.sub(r"\1ignored, <REASON>", line)
        if stage >= 4 and HOOK_NOTE.search(line):
            # the one-time note is dropped with its line
            line = HOOK_NOTE.sub("", line).strip()
            if not line:
                continue
        if stage >= 5:
            for rx in masks:
                line = re.sub(rx, "<POS>", line)
        out.append(line)
    return out


def classify(a, b, masks):
    for stage, name in enumerate(CLASSES[:-1]):
        if normalize(a, masks, stage) == normalize(b, masks, stage):
            return name
    return "different"


def remap(name, maps):
    for old, new in maps:
        if name == old or name.startswith(old + "::"):
            return new + name[len(old):]
    return name


def compare(path_a, path_b, maps, rewrites, masks):
    with open(path_a, errors="replace") as f:
        header_a, blocks_a, footer_a = cut(f.read())
    with open(path_b, errors="replace") as f:
        header_b, blocks_b, footer_b = cut(f.read())
    for name, block in blocks_a.items():
        # moved source files: the old path sits in the panic locations
        for old, new in rewrites:
            block[:] = [line.replace(old, new) for line in block]
    a = {remap(n, maps): n for n in blocks_a}
    result = {
        "a": path_a,
        "b": path_b,
        "classes": {c: [] for c in CLASSES},
        "only_a": [],
        "only_b": [],
        "diffs": {},
    }
    for new, old in a.items():
        if new not in blocks_b:
            result["only_a"].append(new)
            continue
        if new != old:
            # the old name also sits in the block text (its first line,
            # the thread name of a panic, the failure list)
            block_a = [line.replace(old, new) for line in blocks_a[old]]
        else:
            block_a = blocks_a[old]
        cls = classify(block_a, blocks_b[new], masks)
        result["classes"][cls].append(new)
        if cls == "different":
            na = normalize(block_a, masks, 5)
            nb = normalize(blocks_b[new], masks, 5)
            result["diffs"][new] = list(
                difflib.unified_diff(na, nb, f"a/{new}", f"b/{new}", lineterm="", n=1)
            )
    for n in blocks_b:
        if n not in a:
            result["only_b"].append(n)
    summary_a = next((l for l in footer_a if l.startswith("test result:")), "")
    summary_b = next((l for l in footer_b if l.startswith("test result:")), "")
    result["summary_a"] = summary_a
    result["summary_b"] = summary_b
    return result


def counts(summary):
    m = re.search(r"(\d+) passed; (\d+) failed; (\d+) ignored", summary)
    return tuple(int(x) for x in m.groups()) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+", help="pairs of logs: A.log B.log [A.log B.log ...]")
    ap.add_argument("--map", action="append", default=[], metavar="OLD=NEW",
                    help="rename tests of the first log whose name starts with OLD")
    ap.add_argument("--rewrite", action="append", default=[], metavar="OLD=NEW",
                    help="text replacement applied to the first log (a moved source file path)")
    ap.add_argument("--mask", action="append", default=[], metavar="RE",
                    help="regular expression masked on both sides before the `position` class")
    ap.add_argument("--show", action="append", default=[], metavar="CLASS",
                    help="print the unified diff of the tests in this class (repeatable)")
    ap.add_argument("--fail-on", default="different",
                    help="comma-separated classes that make the exit status 1")
    ap.add_argument("--json", metavar="FILE", help="write the full result to this file")
    args = ap.parse_args()
    if len(args.logs) % 2:
        ap.error("the logs must come in pairs: A.log B.log")
    maps = [tuple(m.split("=", 1)) for m in args.map]
    rewrites = [tuple(m.split("=", 1)) for m in args.rewrite]
    masks = [re.compile(m) for m in args.mask]
    failing = args.fail_on.split(",")
    results, bad = [], 0
    for path_a, path_b in zip(args.logs[::2], args.logs[1::2]):
        r = compare(path_a, path_b, maps, rewrites, masks)
        results.append(r)
        n = {c: len(v) for c, v in r["classes"].items()}
        print(f"{path_a} vs {path_b}")
        print(f"    A: {r['summary_a']}")
        print(f"    B: {r['summary_b']}")
        print("    " + ", ".join(f"{c} {n[c]}" for c in CLASSES)
              + f", only A {len(r['only_a'])}, only B {len(r['only_b'])}")
        for c in ("only_a", "only_b"):
            if r[c]:
                print(f"    {c}: " + ", ".join(r[c]))
        ca, cb = counts(r["summary_a"]), counts(r["summary_b"])
        cut_a = sum(n[c] for c in CLASSES) + len(r["only_a"])
        cut_b = sum(n[c] for c in CLASSES) + len(r["only_b"])
        if ca and cut_a != sum(ca):
            print(f"    WARNING: {cut_a} blocks cut on side A, the summary says {sum(ca)}")
        if cb and cut_b != sum(cb):
            print(f"    WARNING: {cut_b} blocks cut on side B, the summary says {sum(cb)}")
        if ca and cb and ca[1] != cb[1]:
            print("    WARNING: the numbers of failed tests differ")
        for c in args.show:
            for name, diff in r["diffs"].items():
                if name in r["classes"][c]:
                    print("\n".join(diff))
        if any(r["classes"][c] for c in failing):
            bad += 1
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
