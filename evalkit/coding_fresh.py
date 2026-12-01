"""Contamination-free coding items for evalkit v3.

Items are generated from a fixed seed and scored by executing the model's code in the Docker sandbox.
The model's code is untrusted: it is never exec'd in the host process (only in the sandbox, or in
self-test subprocesses that run trusted reference code).

Three ptypes (60 items each):
- spec_function: model implements a randomized function spec from 12 templates; scoring is valid because
  hidden tests (8+ cases incl. empty/negative/duplicate inputs) call the function and compare exact output.
- bug_fix: model repairs a generated function with one known injected bug; scoring is valid because the same
  hidden tests pass only on the correct implementation (verified at generation time that the bug fails >=1 test).
- stdin_program: model writes a full stdin->stdout program for a generated spec (random parameters in the
  spec text); scoring is valid because hidden tests feed known stdin and compare exact stdout, so only a
  correct program passes all pairs.
"""
import random
import re
import subprocess
import sys

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer, stderr

from .fresh import PER_TYPE, SEED

SYLL = ["ka", "lo", "mi", "ru", "te", "vo", "zen", "pra", "dul", "sor", "fi", "gan", "bel", "tho", "cri", "nax"]


def _word(r, n):
    return "".join(r.choice(SYLL) for _ in range(n))


def _fname(r):
    return _word(r, 2) + "_" + _word(r, 2)


def _int_list(r, n, lo=-20, hi=20):
    return [r.randint(lo, hi) for _ in range(n)]


def _text(r, n):
    alphabet = "abcXYZ012!?"
    return "".join(r.choice(alphabet) for _ in range(n))


# ---------- pure code helpers ----------

def extract_code(reply):
    """Return the contents of the last python code block in reply, or None if absent.

    Accepts a ```python fence (any case) closed by ```, and a bare ``` fence as fallback, so a
    reply that opens with ```python and closes with ``` is still parsed.
    """
    blocks = re.findall(r"```python\s*\n(.*?)```", reply or "", flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", reply or "", flags=re.DOTALL)
    if not blocks:
        return None
    return blocks[-1].strip()


def build_harness(code, tests, entry):
    """Build a trusted harness program string that prints exactly one verdict line: 'PASS' or 'FAIL'.

    For entry != 'stdin': execs model code in a namespace with stdout/stderr (and __stdout__/__stderr__)
    captured, then calls the function on each test case with the same capture. The function's captured
    output must be empty (the spec forbids printing), and the return value must equal the expected one.
    The verdict is the LAST line the harness prints, so anything the model code managed to write can at
    best prepend lines and can never make the final line a harness PASS.
    For entry == 'stdin': runs model code as a subprocess per test (fresh interpreter, so no shared state),
    comparing stripped stdout to the expected string; a crash or timeout is FAIL.
    """
    if entry == "stdin":
        tests_repr = repr(tests)
        code_repr = repr(code)
        return (
            "import subprocess, sys\n"
            f"model_code = {code_repr}\n"
            f"tests = {tests_repr}\n"
            "for stdin_data, expected in tests:\n"
            "    try:\n"
            "        p = subprocess.run([sys.executable, '-c', model_code], input=stdin_data,\n"
            "                           capture_output=True, text=True, timeout=3)\n"
            "    except subprocess.TimeoutExpired:\n"
            "        print('FAIL')\n"
            "        sys.exit(0)\n"
            "    except Exception:\n"
            "        print('FAIL')\n"
            "        sys.exit(0)\n"
            "    if p.stdout.strip() != expected.strip():\n"
            "        print('FAIL')\n"
            "        sys.exit(0)\n"
            "print('PASS')\n"
        )
    tests_repr = repr(tests)
    code_repr = repr(code)
    name_repr = repr(entry)
    return (
        "import sys, io\n"
        f"model_code = {code_repr}\n"
        f"tests = {tests_repr}\n"
        f"entry_name = {name_repr}\n"
        "ns = {}\n"
        "_saved_out = sys.stdout\n"
        "_saved_err = sys.stderr\n"
        "_saved_sys_out = sys.__stdout__\n"
        "_saved_sys_err = sys.__stderr__\n"
        "_buf = io.StringIO()\n"
        "sys.stdout = _buf\n"
        "sys.stderr = _buf\n"
        "sys.__stdout__ = _buf\n"
        "sys.__stderr__ = _buf\n"
        "try:\n"
        "    exec(model_code, ns)\n"
        "except BaseException:\n"
        "    sys.stdout = _saved_out\n"
        "    sys.stderr = _saved_err\n"
        "    sys.__stdout__ = _saved_sys_out\n"
        "    sys.__stderr__ = _saved_sys_err\n"
        "    print('FAIL')\n"
        "    sys.exit(0)\n"
        "sys.stdout = _saved_out\n"
        "sys.stderr = _saved_err\n"
        "sys.__stdout__ = _saved_sys_out\n"
        "sys.__stderr__ = _saved_sys_err\n"
        "fn = ns.get(entry_name)\n"
        "if fn is None or not callable(fn):\n"
        "    print('FAIL')\n"
        "    sys.exit(0)\n"
        "for args, expected in tests:\n"
        "    _buf = io.StringIO()\n"
        "    sys.stdout = _buf\n"
        "    sys.stderr = _buf\n"
        "    sys.__stdout__ = _buf\n"
        "    sys.__stderr__ = _buf\n"
        "    _ok_call = True\n"
        "    try:\n"
        "        got = fn(*args)\n"
        "    except BaseException:\n"
        "        got = None\n"
        "        _ok_call = False\n"
        "    finally:\n"
        "        sys.stdout = _saved_out\n"
        "        sys.stderr = _saved_err\n"
        "        sys.__stdout__ = _saved_sys_out\n"
        "        sys.__stderr__ = _saved_sys_err\n"
        "    _printed = _buf.getvalue()\n"
        "    if not _ok_call:\n"
        "        print('FAIL')\n"
        "        sys.exit(0)\n"
        "    if _printed.strip() != '':\n"
        "        print('FAIL')\n"
        "        sys.exit(0)\n"
        "    if got != expected:\n"
        "        print('FAIL')\n"
        "        sys.exit(0)\n"
        "print('PASS')\n"
    )


def parse_harness(stdout):
    """Pure: True iff the last non-empty line of harness output is exactly 'PASS'."""
    lines = [l.strip() for l in (stdout or "").splitlines() if l.strip()]
    return bool(lines) and lines[-1] == "PASS"


def grade_reply(reply_text, sample_metadata):
    """Pure structural pre-check (no execution). Returns True if the reply contains a plausible code block.

    spec_function / bug_fix: the last python block must define the expected function name.
    stdin_program: the last python block must reference input() or sys.stdin.
    This is a fast reject; the authoritative check is running the harness in the sandbox.
    """
    code = extract_code(reply_text)
    if code is None:
        return False
    ptype = sample_metadata.get("ptype")
    entry = sample_metadata.get("entry")
    if ptype in ("spec_function", "bug_fix"):
        if entry is None:
            return False
        return re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, flags=re.MULTILINE) is not None
    if ptype == "stdin_program":
        return "input(" in code or "sys.stdin" in code
    return False


def _run_trusted(harness):
    """Self-test only: run a trusted harness in a host subprocess. 60s covers 10 stdin tests x 3s + overhead."""
    p = subprocess.run([sys.executable, "-I", "-c", harness], capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"harness crashed (rc={p.returncode}): {p.stderr[-500:]}")
    return p.stdout


# ---------- spec_function templates ----------
# Each returns a dict: name, spec, ref_code, buggy_code, gen_tests(r, fn) -> [(args, expected), ...] (8+ cases).
# Random parameters and random function names prevent memorisation.

def _t_rotate_drop(r):
    name = _fname(r)
    k, m = r.randint(0, 20), r.randint(1, 5)
    spec = (
        f"def {name}(xs, k, m):\n"
        f"    \"\"\"Rotate list xs left by k positions, then drop every m-th element (1-indexed) of the result.\n"
        f"    k may exceed len(xs) (use k % len(xs)). Empty input returns []. m >= 1.\n"
        f"    Return the remaining list in order.\"\"\""
    )
    ref_code = (
        f"def {name}(xs, k, m):\n"
        "    if not xs:\n"
        "        return []\n"
        "    k = k % len(xs)\n"
        "    rot = xs[k:] + xs[:k]\n"
        "    return [x for i, x in enumerate(rot, 1) if i % m != 0]\n"
    )
    buggy_code = (
        f"def {name}(xs, k, m):\n"
        "    if not xs:\n"
        "        return []\n"
        "    k = k % len(xs)\n"
        "    rot = xs[k:] + xs[:k]\n"
        "    return [x for i, x in enumerate(rot, 1) if i % m == 0]\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([], 3, 2),
            ([1], 5, 1),
            ([1, 2, 3, 4, 5], 2, 2),
            ([-5, 0, 5, -5, 0], 7, 3),
            ([7, 7, 7, 7, 7, 7], 1, 2),
            (list(range(12, 0, -1)), 25, 4),
            (_int_list(r, r.randint(0, 12), -50, 50), r.randint(0, 30), r.randint(1, 6)),
            (_int_list(r, r.randint(0, 12), -50, 50), r.randint(0, 30), r.randint(1, 6)),
            (_int_list(r, r.randint(0, 12), -50, 50), r.randint(0, 30), r.randint(1, 6)),
            (_int_list(r, r.randint(0, 12), -50, 50), r.randint(0, 30), r.randint(1, 6)),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_run_length(r):
    name = _fname(r)
    t = r.randint(2, 4)
    spec = (
        f"def {name}(xs, t):\n"
        f"    \"\"\"Run-length encode list xs, keeping only runs of length >= t.\n"
        f"    Return a list of [value, count] pairs in original order. Empty input returns [].\"\"\""
    )
    ref_code = (
        f"def {name}(xs, t):\n"
        "    out = []\n"
        "    i = 0\n"
        "    n = len(xs)\n"
        "    while i < n:\n"
        "        j = i\n"
        "        while j + 1 < n and xs[j + 1] == xs[i]:\n"
        "            j += 1\n"
        "        if j - i + 1 >= t:\n"
        "            out.append([xs[i], j - i + 1])\n"
        "        i = j + 1\n"
        "    return out\n"
    )
    buggy_code = (
        f"def {name}(xs, t):\n"
        "    out = []\n"
        "    i = 0\n"
        "    n = len(xs)\n"
        "    while i < n:\n"
        "        j = i\n"
        "        while j + 1 < n and xs[j + 1] == xs[i]:\n"
        "            j += 1\n"
        "        if j - i + 1 > t:\n"
        "            out.append([xs[i], j - i + 1])\n"
        "        i = j + 1\n"
        "    return out\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([], t),
            ([1], t),
            ([1, 1, 2, 2, 2, 3], t),
            ([-1, -1, -1, 0, 0, 0, 0], t),
            ([5] * 10, t),
            ([1, 2, 1, 2, 1, 2], t),
            (_int_list(r, r.randint(0, 14), -5, 5), t),
            (_int_list(r, r.randint(0, 14), -5, 5), t),
            (_int_list(r, r.randint(0, 14), -5, 5), t),
            (_int_list(r, r.randint(0, 14), -5, 5), t),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_sum_digits_base(r):
    name = _fname(r)
    b = r.randint(2, 16)
    spec = (
        f"def {name}(n, b):\n"
        f"    \"\"\"Return the sum of digits of abs(n) when written in base b.\n"
        f"    n is an integer, b is 2..16. Negative n uses abs(n).\"\"\""
    )
    ref_code = (
        f"def {name}(n, b):\n"
        "    n = abs(n)\n"
        "    s = 0\n"
        "    while n:\n"
        "        s += n % b\n"
        "        n //= b\n"
        "    return s\n"
    )
    buggy_code = (
        f"def {name}(n, b):\n"
        "    n = abs(n)\n"
        "    s = 1\n"
        "    while n:\n"
        "        s += n % b\n"
        "        n //= b\n"
        "    return s\n"
    )

    def gen_tests(r, fn):
        cases = [
            (0, b),
            (1, b),
            (-1, b),
            (123, b),
            (-987654, b),
            (b ** 3 + b ** 2 + b, b),
            (r.randint(-10**6, 10**6), b),
            (r.randint(-10**6, 10**6), b),
            (r.randint(-10**6, 10**6), b),
            (r.randint(-10**6, 10**6), b),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_merge_intervals(r):
    name = _fname(r)
    g = r.randint(0, 5)
    spec = (
        f"def {name}(ivs, g):\n"
        f"    \"\"\"Merge intervals [start, end] whose gap (next_start - cur_end) is <= g.\n"
        f"    Input: list of [start, end] pairs. Return merged [[start, end], ...] sorted by start.\n"
        f"    Empty input returns [].\"\"\""
    )
    ref_code = (
        f"def {name}(ivs, g):\n"
        "    if not ivs:\n"
        "        return []\n"
        "    ivs = sorted([list(iv) for iv in ivs], key=lambda x: (x[0], x[1]))\n"
        "    out = [ivs[0][:]]\n"
        "    for s, e in ivs[1:]:\n"
        "        if s <= out[-1][1] + g:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n"
    )
    buggy_code = (
        f"def {name}(ivs, g):\n"
        "    if not ivs:\n"
        "        return []\n"
        "    ivs = sorted([list(iv) for iv in ivs], key=lambda x: (x[0], x[1]))\n"
        "    out = [ivs[0][:]]\n"
        "    for s, e in ivs[1:]:\n"
        "        if s < out[-1][1] + g:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n"
    )

    def gen_tests(r, fn):
        def rand_ivs(n):
            out = []
            for _ in range(n):
                a = r.randint(-20, 20)
                b = a + r.randint(0, 10)
                out.append([a, b])
            return out

        cases = [
            ([], g),
            ([[0, 0]], g),
            ([[0, 1], [2, 3], [4, 5]], g),
            ([[-5, -2], [-4, 0], [0, 2]], g),
            ([[1, 10], [2, 3], [4, 5]], g),
            (rand_ivs(r.randint(0, 12)), g),
            (rand_ivs(r.randint(0, 12)), g),
            (rand_ivs(r.randint(0, 12)), g),
            (rand_ivs(r.randint(0, 12)), g),
            (rand_ivs(r.randint(0, 12)), g),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_caesar_even(r):
    name = _fname(r)
    s = r.randint(1, 25)
    spec = (
        f"def {name}(text, s):\n"
        f"    \"\"\"Caesar-shift only alphabetic characters at even 0-based indices by s positions.\n"
        f"    Preserve case. Non-letters and letters at odd indices are unchanged.\"\"\""
    )
    ref_code = (
        f"def {name}(text, s):\n"
        "    out = []\n"
        "    for i, ch in enumerate(text):\n"
        "        if i % 2 == 0 and ch.isalpha():\n"
        "            base = ord('A') if ch.isupper() else ord('a')\n"
        "            out.append(chr((ord(ch) - base + s) % 26 + base))\n"
        "        else:\n"
        "            out.append(ch)\n"
        "    return ''.join(out)\n"
    )
    buggy_code = (
        f"def {name}(text, s):\n"
        "    out = []\n"
        "    for i, ch in enumerate(text):\n"
        "        if i % 2 == 1 and ch.isalpha():\n"
        "            base = ord('A') if ch.isupper() else ord('a')\n"
        "            out.append(chr((ord(ch) - base + s) % 26 + base))\n"
        "        else:\n"
        "            out.append(ch)\n"
        "    return ''.join(out)\n"
    )

    def gen_tests(r, fn):
        cases = [
            ("", s),
            ("a", s),
            ("ab", s),
            ("Ab", s),
            ("Hello World", s),
            ("abcXYZ012!?", s),
            (_text(r, r.randint(0, 24)), s),
            (_text(r, r.randint(0, 24)), s),
            (_text(r, r.randint(0, 24)), s),
            (_text(r, r.randint(0, 24)), s),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_second_largest(r):
    name = _fname(r)
    spec = (
        f"def {name}(xs):\n"
        f"    \"\"\"Return the second-largest distinct value in xs, or None if fewer than 2 distinct values.\n"
        f"    xs is a list of integers. Duplicates count once.\"\"\""
    )
    ref_code = (
        f"def {name}(xs):\n"
        "    u = sorted(set(xs), reverse=True)\n"
        "    return u[1] if len(u) >= 2 else None\n"
    )
    buggy_code = (
        f"def {name}(xs):\n"
        "    u = sorted(set(xs), reverse=True)\n"
        "    return u[1] if len(u) > 2 else None\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([]),
            ([7]),
            ([7, 7, 7]),
            ([3, 1]),
            ([-5, -5, -9]),
            ([100, 0, -100, 0, 100]),
            (_int_list(r, r.randint(0, 15), -50, 50)),
            (_int_list(r, r.randint(0, 15), -50, 50)),
            (_int_list(r, r.randint(0, 15), -50, 50)),
            (_int_list(r, r.randint(0, 15), -50, 50)),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_pairs_sum(r):
    name = _fname(r)
    spec = (
        f"def {name}(xs, target):\n"
        f"    \"\"\"Count pairs (i, j) with i < j such that xs[i] + xs[j] == target.\n"
        f"    xs is a list of integers. Duplicates count separately by index.\"\"\""
    )
    ref_code = (
        f"def {name}(xs, target):\n"
        "    seen = {}\n"
        "    cnt = 0\n"
        "    for x in xs:\n"
        "        cnt += seen.get(target - x, 0)\n"
        "        seen[x] = seen.get(x, 0) + 1\n"
        "    return cnt\n"
    )
    buggy_code = (
        f"def {name}(xs, target):\n"
        "    seen = {}\n"
        "    cnt = 0\n"
        "    for x in xs:\n"
        "        cnt += seen.get(target + x, 0)\n"
        "        seen[x] = seen.get(x, 0) + 1\n"
        "    return cnt\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([], 0),
            ([1], 0),
            ([1, 1], 2),
            ([1, 2, 3, 4], 5),
            ([-1, -1, -1, 2], -1),
            ([5, 5, 5, 5], 10),
            (_int_list(r, r.randint(0, 16), -20, 20), r.randint(-40, 40)),
            (_int_list(r, r.randint(0, 16), -20, 20), r.randint(-40, 40)),
            (_int_list(r, r.randint(0, 16), -20, 20), r.randint(-40, 40)),
            (_int_list(r, r.randint(0, 16), -20, 20), r.randint(-40, 40)),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_max_subarray(r):
    name = _fname(r)
    spec = (
        f"def {name}(xs):\n"
        f"    \"\"\"Return the maximum sum of a non-empty contiguous subarray of xs.\n"
        f"    If xs is empty, return 0. xs is a list of integers, may contain negatives.\"\"\""
    )
    ref_code = (
        f"def {name}(xs):\n"
        "    if not xs:\n"
        "        return 0\n"
        "    best = cur = xs[0]\n"
        "    for x in xs[1:]:\n"
        "        cur = max(x, cur + x)\n"
        "        best = max(best, cur)\n"
        "    return best\n"
    )
    buggy_code = (
        f"def {name}(xs):\n"
        "    if not xs:\n"
        "        return 0\n"
        "    best = cur = xs[0]\n"
        "    for x in xs[1:]:\n"
        "        cur = min(x, cur + x)\n"
        "        best = max(best, cur)\n"
        "    return best\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([]),
            ([1]),
            ([-1]),
            ([-1, -2, -3]),
            ([1, -2, 3, -4, 5]),
            ([5, 5, 5, 5]),
            (_int_list(r, r.randint(0, 18), -30, 30)),
            (_int_list(r, r.randint(0, 18), -30, 30)),
            (_int_list(r, r.randint(0, 18), -30, 30)),
            (_int_list(r, r.randint(0, 18), -30, 30)),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_remove_k_digits(r):
    name = _fname(r)
    spec = (
        f"def {name}(s, k):\n"
        f"    \"\"\"Remove exactly k digits from digit-string s to make the smallest number.\n"
        f"    Return the resulting string (no leading-zero stripping). k==0 returns s. k==len(s) returns ''.\"\"\""
    )
    ref_code = (
        f"def {name}(s, k):\n"
        "    stack = []\n"
        "    for ch in s:\n"
        "        while k and stack and stack[-1] > ch:\n"
        "            stack.pop()\n"
        "            k -= 1\n"
        "        stack.append(ch)\n"
        "    return ''.join(stack[:len(s) - k])\n"
    )
    buggy_code = (
        f"def {name}(s, k):\n"
        "    stack = []\n"
        "    for ch in s:\n"
        "        while k and stack and stack[-1] < ch:\n"
        "            stack.pop()\n"
        "            k -= 1\n"
        "        stack.append(ch)\n"
        "    return ''.join(stack[:len(s) - k])\n"
    )

    def gen_tests(r, fn):
        def digits(n):
            return "".join(r.choice("0123456789") for _ in range(n))

        raw = [
            ("", 0),
            ("1", 0),
            ("1", 1),
            ("12345", 2),
            ("54321", 2),
            ("10200", 1),
            (digits(r.randint(0, 18)), r.randint(0, 18)),
            (digits(r.randint(0, 18)), r.randint(0, 18)),
            (digits(r.randint(0, 18)), r.randint(0, 18)),
            (digits(r.randint(0, 18)), r.randint(0, 18)),
        ]
        cases = [(s, min(k, len(s))) for s, k in raw]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_lcs_length(r):
    name = _fname(r)
    spec = (
        f"def {name}(a, b):\n"
        f"    \"\"\"Return the length of the longest common subsequence of strings a and b.\n"
        f"    A subsequence preserves order but may skip characters. Empty strings allowed.\"\"\""
    )
    ref_code = (
        f"def {name}(a, b):\n"
        "    m, n = len(a), len(b)\n"
        "    prev = [0] * (n + 1)\n"
        "    for i in range(1, m + 1):\n"
        "        cur = [0] * (n + 1)\n"
        "        for j in range(1, n + 1):\n"
        "            if a[i - 1] == b[j - 1]:\n"
        "                cur[j] = prev[j - 1] + 1\n"
        "            else:\n"
        "                cur[j] = max(prev[j], cur[j - 1])\n"
        "        prev = cur\n"
        "    return prev[n]\n"
    )
    buggy_code = (
        f"def {name}(a, b):\n"
        "    m, n = len(a), len(b)\n"
        "    prev = [0] * (n + 1)\n"
        "    for i in range(1, m + 1):\n"
        "        cur = [0] * (n + 1)\n"
        "        for j in range(1, n + 1):\n"
        "            if a[i - 1] == b[j - 1]:\n"
        "                cur[j] = prev[j - 1] + 1\n"
        "            else:\n"
        "                cur[j] = min(prev[j], cur[j - 1])\n"
        "        prev = cur\n"
        "    return prev[n]\n"
    )

    def gen_tests(r, fn):
        cases = [
            ("", ""),
            ("abc", ""),
            ("", "abc"),
            ("abc", "abc"),
            ("abc", "def"),
            ("abab", "baba"),
            (_word(r, r.randint(0, 12)), _word(r, r.randint(0, 12))),
            (_word(r, r.randint(0, 12)), _word(r, r.randint(0, 12))),
            (_word(r, r.randint(0, 12)), _word(r, r.randint(0, 12))),
            (_word(r, r.randint(0, 12)), _word(r, r.randint(0, 12))),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_sort_by_freq(r):
    name = _fname(r)
    spec = (
        f"def {name}(xs):\n"
        f"    \"\"\"Sort list xs by ascending frequency, breaking ties by ascending value.\n"
        f"    Return a new list. Duplicates are preserved.\"\"\""
    )
    ref_code = (
        f"def {name}(xs):\n"
        "    freq = {}\n"
        "    for x in xs:\n"
        "        freq[x] = freq.get(x, 0) + 1\n"
        "    return sorted(xs, key=lambda x: (freq[x], x))\n"
    )
    buggy_code = (
        f"def {name}(xs):\n"
        "    freq = {}\n"
        "    for x in xs:\n"
        "        freq[x] = freq.get(x, 0) + 1\n"
        "    return sorted(xs, key=lambda x: (freq[x], -x))\n"
    )

    def gen_tests(r, fn):
        cases = [
            ([]),
            ([1]),
            ([2, 1, 1, 2, 3]),
            ([-1, -1, 0, 0, 0, 2]),
            ([5, 5, 5, 5, 5]),
            (list(range(10, 0, -1)),),
            (_int_list(r, r.randint(0, 16), -10, 10)),
            (_int_list(r, r.randint(0, 16), -10, 10)),
            (_int_list(r, r.randint(0, 16), -10, 10)),
            (_int_list(r, r.randint(0, 16), -10, 10)),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


def _t_count_primes(r):
    name = _fname(r)
    spec = (
        f"def {name}(n):\n"
        f"    \"\"\"Return the count of prime numbers in the range [2, n] inclusive.\n"
        f"    n is a non-negative integer. If n < 2, return 0.\"\"\""
    )
    ref_code = (
        f"def {name}(n):\n"
        "    if n < 2:\n"
        "        return 0\n"
        "    sieve = [True] * (n + 1)\n"
        "    sieve[0] = sieve[1] = False\n"
        "    for i in range(2, int(n**0.5) + 1):\n"
        "        if sieve[i]:\n"
        "            for j in range(i * i, n + 1, i):\n"
        "                sieve[j] = False\n"
        "    return sum(sieve)\n"
    )
    buggy_code = (
        f"def {name}(n):\n"
        "    if n < 2:\n"
        "        return 0\n"
        "    sieve = [True] * (n + 1)\n"
        "    sieve[0] = sieve[1] = False\n"
        "    for i in range(2, int(n**0.5) + 1):\n"
        "        if sieve[i]:\n"
        "            for j in range(i * i, n + 1, i):\n"
        "                sieve[j] = False\n"
        "    return sum(sieve) - 1\n"
    )

    def gen_tests(r, fn):
        cases = [
            (0,),
            (1,),
            (2,),
            (10,),
            (30,),
            (100,),
            (r.randint(0, 500),),
            (r.randint(0, 500),),
            (r.randint(0, 500),),
            (r.randint(0, 500),),
        ]
        return [(args, fn(*args)) for args in cases]

    return {"name": name, "spec": spec, "ref_code": ref_code, "buggy_code": buggy_code, "gen_tests": gen_tests}


SPEC_TEMPLATES = [
    _t_rotate_drop,
    _t_run_length,
    _t_sum_digits_base,
    _t_merge_intervals,
    _t_caesar_even,
    _t_second_largest,
    _t_pairs_sum,
    _t_max_subarray,
    _t_remove_k_digits,
    _t_lcs_length,
    _t_sort_by_freq,
    _t_count_primes,
]


def _exec_fn(code, name):
    """Execute trusted code (our own reference/buggy templates, never model code) and return the named callable."""
    ns = {}
    exec(code, ns)
    fn = ns.get(name)
    if fn is None or not callable(fn):
        raise RuntimeError(f"code did not define callable {name!r}")
    return fn


def _spec_prompt(spec):
    return (
        "Implement the following Python function exactly as specified.\n"
        "Your reply must contain one ```python block with the complete function definition.\n\n"
        f"{spec}\n\n"
        "Requirements:\n"
        "- Use exactly the function name and parameter names shown.\n"
        "- Do not print anything.\n"
        "- Do not read from stdin.\n"
        "- Return the value described in the docstring.\n"
    )


def _bug_prompt(spec, buggy_code):
    return (
        "The following Python function is supposed to satisfy the spec below, but contains exactly one bug.\n"
        "Return the corrected function in one ```python block. Keep the same function name and signature.\n\n"
        f"Spec:\n{spec}\n\n"
        f"Buggy code:\n```python\n{buggy_code}```\n"
    )


# ---------- stdin_program templates ----------
# Each template has >=1 random parameter interpolated into the spec text (so prompts are unique per item),
# and the same parameter drives both the reference implementation and the hidden (stdin, stdout) tests.

def _t_stdin_reverse_words(r):
    """Drop the first k words, then print the rest reversed; k varies so the spec is generated, not fixed."""
    k = r.randint(0, 5)
    spec = (
        f"Write a full Python program that reads one line from stdin, splits it into whitespace-separated words, "
        f"drops the first {k} word(s) (if there are fewer than {k}, drop them all), then prints the remaining "
        f"words in reversed order, space-separated, on one line. If no words remain, print an empty line."
    )
    ref_code = (
        "import sys\n"
        "line = sys.stdin.readline().rstrip('\\n')\n"
        f"words = line.split()[{k}:]\n"
        "print(' '.join(words[::-1]))\n"
    )

    def gen_tests(r):
        def rand_line():
            return " ".join(_word(r, r.randint(1, 6)) for _ in range(r.randint(0, 10)))

        cases = ["", "hello", "a b c", "The quick brown fox", "  spaced   out  ",
                 rand_line(), rand_line(), rand_line(), rand_line(), rand_line()]
        return [(line, ' '.join(line.split()[k:][::-1])) for line in cases]

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_sum_ints(r):
    """Sum only the integers divisible by d; d varies so the spec is generated, not fixed."""
    d = r.randint(2, 9)
    spec = (
        f"Write a full Python program that reads one line of whitespace-separated tokens from stdin, "
        f"selects only the tokens that are integers divisible by {d}, sums them, and prints the sum. "
        f"If no token qualifies, print 0. Non-integer tokens are ignored."
    )
    ref_code = (
        "import sys\n"
        "total = 0\n"
        "for p in sys.stdin.readline().split():\n"
        "    try:\n"
        "        x = int(p)\n"
        f"        if x % {d} == 0:\n"
        "            total += x\n"
        "    except ValueError:\n"
        "        pass\n"
        "print(total)\n"
    )

    def gen_tests(r):
        def rand_line():
            return " ".join(str(r.randint(-50, 50)) for _ in range(r.randint(0, 12)))

        cases = ["", "0", "1 2 3", "-1 -2 -3", "10 -10 5",
                 rand_line(), rand_line(), rand_line(), rand_line(), rand_line()]
        out = []
        for line in cases:
            total = 0
            for p in line.split():
                try:
                    x = int(p)
                    if x % d == 0:
                        total += x
                except ValueError:
                    pass
            out.append((line, str(total)))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_vowels(r):
    """Count vowels then multiply by k; k varies so the spec is generated, not fixed."""
    k = r.randint(2, 6)
    spec = (
        f"Write a full Python program that reads one line from stdin, counts the vowels "
        f"(a, e, i, o, u, case-insensitive), multiplies the count by {k}, and prints the result as one integer."
    )
    ref_code = (
        "import sys\n"
        "line = sys.stdin.readline().rstrip('\\n')\n"
        "v = set('aeiouAEIOU')\n"
        f"print(sum(ch in v for ch in line) * {k})\n"
    )

    def gen_tests(r):
        cases = ["", "aeiou", "AEIOU", "hello world", "rhythm",
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24))]
        v = set("aeiouAEIOU")
        return [(line, str(sum(ch in v for ch in line) * k)) for line in cases]

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_longest_word(r):
    """Longest token of length >= m; m varies so the spec is generated, not fixed."""
    m = r.randint(1, 8)
    spec = (
        f"Write a full Python program that reads one line from stdin and prints the length of the longest "
        f"whitespace-separated token whose length is at least {m}. If no token has length >= {m}, print 0."
    )
    ref_code = (
        "import sys\n"
        "tokens = sys.stdin.readline().split()\n"
        f"lengths = [len(t) for t in tokens if len(t) >= {m}]\n"
        "print(max(lengths) if lengths else 0)\n"
    )

    def gen_tests(r):
        def rand_line():
            return " ".join(_word(r, r.randint(1, 10)) for _ in range(r.randint(0, 8)))

        cases = ["", "a", "aa bbb cccc", "  leading  and  trailing  ", "one two three four",
                 rand_line(), rand_line(), rand_line(), rand_line(), rand_line()]
        out = []
        for line in cases:
            lengths = [len(t) for t in line.split() if len(t) >= m]
            out.append((line, str(max(lengths) if lengths else 0)))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_dup_chars(r):
    """Characters appearing at least k times, in first-appearance order; k varies so the spec is generated."""
    k = r.randint(2, 4)
    spec = (
        f"Write a full Python program that reads one line from stdin and prints the characters that appear "
        f"at least {k} times (spaces and punctuation count as characters), in order of first appearance. "
        f"If no character qualifies, print an empty line."
    )
    ref_code = (
        "import sys\n"
        "line = sys.stdin.readline().rstrip('\\n')\n"
        "cnt = {}\n"
        "for ch in line:\n"
        "    cnt[ch] = cnt.get(ch, 0) + 1\n"
        "seen = set()\n"
        "out = []\n"
        "for ch in line:\n"
        f"    if cnt[ch] >= {k} and ch not in seen:\n"
        "        out.append(ch)\n"
        "        seen.add(ch)\n"
        "print(''.join(out))\n"
    )

    def gen_tests(r):
        cases = ["", "abc", "aabbcc", "abacadae", "Hello, World!",
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24))]
        out = []
        for line in cases:
            cnt = {}
            for ch in line:
                cnt[ch] = cnt.get(ch, 0) + 1
            seen = set()
            res = []
            for ch in line:
                if cnt[ch] >= k and ch not in seen:
                    res.append(ch)
                    seen.add(ch)
            out.append((line, ''.join(res)))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_caesar_all(r):
    """Caesar-shift every letter by s positions; s varies so the spec is generated, not fixed."""
    s = r.randint(1, 25)
    spec = (
        f"Write a full Python program that reads one line from stdin and prints every alphabetic character "
        f"shifted by {s} positions in the alphabet (preserving case, wrapping around). Non-letters unchanged."
    )
    ref_code = (
        "import sys\n"
        "line = sys.stdin.readline().rstrip('\\n')\n"
        "out = []\n"
        "for ch in line:\n"
        "    if ch.isalpha():\n"
        "        base = ord('A') if ch.isupper() else ord('a')\n"
        f"        out.append(chr((ord(ch) - base + {s}) % 26 + base))\n"
        "    else:\n"
        "        out.append(ch)\n"
        "print(''.join(out))\n"
    )

    def gen_tests(r):
        cases = ["", "abc", "xyz", "ABC", "Hello, World!",
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24))]
        out = []
        for line in cases:
            res = []
            for ch in line:
                if ch.isalpha():
                    base = ord("A") if ch.isupper() else ord("a")
                    res.append(chr((ord(ch) - base + s) % 26 + base))
                else:
                    res.append(ch)
            out.append((line, ''.join(res)))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_running_max(r):
    """Running max over integers >= t (smaller ones skipped); t varies so the spec is generated."""
    t = r.randint(-20, 20)
    spec = (
        f"Write a full Python program that reads one line of whitespace-separated integers from stdin. "
        f"Skip any integer that is less than {t}. For the remaining integers (in order), print the running "
        f"maximum after each one, space-separated on one line. If no integer qualifies, print an empty line."
    )
    ref_code = (
        "import sys\n"
        "out = []\n"
        "cur = None\n"
        "for p in sys.stdin.readline().split():\n"
        "    try:\n"
        "        x = int(p)\n"
        "    except ValueError:\n"
        "        continue\n"
        f"    if x < {t}:\n"
        "        continue\n"
        "    cur = x if cur is None else max(cur, x)\n"
        "    out.append(str(cur))\n"
        "print(' '.join(out))\n"
    )

    def gen_tests(r):
        def rand_line():
            return " ".join(str(r.randint(-50, 50)) for _ in range(r.randint(0, 12)))

        cases = ["", "1", "1 2 3", "3 2 1", "-5 -1 -10 0",
                 rand_line(), rand_line(), rand_line(), rand_line(), rand_line()]
        out = []
        for line in cases:
            res = []
            cur = None
            for p in line.split():
                try:
                    x = int(p)
                except ValueError:
                    continue
                if x < t:
                    continue
                cur = x if cur is None else max(cur, x)
                res.append(str(cur))
            out.append((line, " ".join(res)))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_sort_nums(r):
    """Sort ascending and print only the first k; k varies so the spec is generated, not fixed."""
    k = r.randint(1, 6)
    spec = (
        f"Write a full Python program that reads one line of whitespace-separated integers from stdin, "
        f"sorts them ascending, and prints only the first {k} (or all, if fewer), space-separated on one line. "
        f"Non-integer tokens are ignored. If no integer is present, print an empty line."
    )
    ref_code = (
        "import sys\n"
        "nums = []\n"
        "for p in sys.stdin.readline().split():\n"
        "    try:\n"
        "        nums.append(int(p))\n"
        "    except ValueError:\n"
        "        pass\n"
        f"print(' '.join(map(str, sorted(nums)[:{k}])))\n"
    )

    def gen_tests(r):
        def rand_line():
            return " ".join(str(r.randint(-50, 50)) for _ in range(r.randint(0, 12)))

        cases = ["", "1", "3 1 2", "0 -1 0 -1", "10 20 10 30",
                 rand_line(), rand_line(), rand_line(), rand_line(), rand_line()]
        out = []
        for line in cases:
            nums = []
            for p in line.split():
                try:
                    nums.append(int(p))
                except ValueError:
                    pass
            out.append((line, " ".join(map(str, sorted(nums)[:k]))))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


def _t_stdin_palindrome(r):
    """Palindrome (ignoring case/non-alpha) AND at least k alpha characters; k varies so the spec is generated."""
    k = r.randint(1, 10)
    spec = (
        f"Write a full Python program that reads one line from stdin and prints YES if, after removing all "
        f"non-alpha characters and ignoring case, the remaining string is a palindrome AND has at least {k} "
        f"characters. Otherwise print NO."
    )
    ref_code = (
        "import sys\n"
        "line = sys.stdin.readline().rstrip('\\n')\n"
        "chars = [ch for ch in line.lower() if ch.isalpha()]\n"
        f"print('YES' if len(chars) >= {k} and chars == chars[::-1] else 'NO')\n"
    )

    def gen_tests(r):
        cases = ["", "a", "ab", "aba", "A man, a plan, a canal: Panama", "racecar",
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24)),
                 _text(r, r.randint(0, 24)), _text(r, r.randint(0, 24))]
        out = []
        for line in cases:
            chars = [ch for ch in line.lower() if ch.isalpha()]
            out.append((line, "YES" if len(chars) >= k and chars == chars[::-1] else "NO"))
        return out

    return {"spec": spec, "ref_code": ref_code, "gen_tests": gen_tests}


STDIN_TEMPLATES = [
    _t_stdin_reverse_words,
    _t_stdin_sum_ints,
    _t_stdin_vowels,
    _t_stdin_longest_word,
    _t_stdin_dup_chars,
    _t_stdin_caesar_all,
    _t_stdin_running_max,
    _t_stdin_sort_nums,
    _t_stdin_palindrome,
]


def _stdin_prompt(spec):
    return (
        "Write a complete Python program for the specification below.\n"
        "Your reply must contain one ```python block with the full program.\n\n"
        f"{spec}\n\n"
        "Requirements:\n"
        "- Read from stdin.\n"
        "- Write exactly the required output to stdout.\n"
        "- Do not print extra text.\n"
    )


# ---------- dataset builders ----------

def _spec_samples():
    """Generate 60 spec_function items. Scoring is valid: hidden tests call the function and check exact return."""
    r = random.Random(SEED + 2)
    out = []
    seen = set()
    i = 0
    tries = 0
    while i < PER_TYPE:
        tries += 1
        if tries > PER_TYPE * 200:
            raise RuntimeError("spec_function: too many retries")
        tmpl = r.choice(SPEC_TEMPLATES)
        item = tmpl(r)
        try:
            fn = _exec_fn(item["ref_code"], item["name"])
            tests = item["gen_tests"](r, fn)
        except Exception:
            continue
        if len(tests) < 8:
            continue
        prompt = _spec_prompt(item["spec"])
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(Sample(
            id=f"spec_function-{i:03d}",
            input=prompt,
            target=item["ref_code"].strip(),
            metadata={"ptype": "spec_function", "fresh": True, "entry": item["name"], "tests": tests},
        ))
        i += 1
    return out


def _bug_samples():
    """Generate 60 bug_fix items. Scoring is valid: same hidden tests; only the correct fix passes all."""
    r = random.Random(SEED + 3)
    out = []
    seen = set()
    i = 0
    tries = 0
    while i < PER_TYPE:
        tries += 1
        if tries > PER_TYPE * 200:
            raise RuntimeError("bug_fix: too many retries")
        tmpl = r.choice(SPEC_TEMPLATES)
        item = tmpl(r)
        try:
            fn = _exec_fn(item["ref_code"], item["name"])
            tests = item["gen_tests"](r, fn)
            bfn = _exec_fn(item["buggy_code"], item["name"])
        except Exception:
            continue
        if len(tests) < 8:
            continue
        # Verify the buggy code actually fails at least one hidden test
        buggy_fails = False
        for args, expected in tests:
            try:
                if bfn(*args) != expected:
                    buggy_fails = True
                    break
            except Exception:
                buggy_fails = True
                break
        if not buggy_fails:
            continue
        prompt = _bug_prompt(item["spec"], item["buggy_code"])
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(Sample(
            id=f"bug_fix-{i:03d}",
            input=prompt,
            target=item["ref_code"].strip(),
            metadata={"ptype": "bug_fix", "fresh": True, "entry": item["name"], "tests": tests},
        ))
        i += 1
    return out


def _stdin_samples():
    """Generate 60 stdin_program items. Scoring is valid: hidden (stdin, stdout) pairs check exact output.

    Each template interpolates random parameters into the spec text, so every prompt is unique per item
    (this is what the `seen` dedup relies on; static specs would cap distinct prompts at the template count).
    """
    r = random.Random(SEED + 4)
    out = []
    seen = set()
    i = 0
    tries = 0
    while i < PER_TYPE:
        tries += 1
        if tries > PER_TYPE * 200:
            raise RuntimeError("stdin_program: too many retries")
        tmpl = r.choice(STDIN_TEMPLATES)
        item = tmpl(r)
        tests = item["gen_tests"](r)
        if len(tests) < 8:
            continue
        prompt = _stdin_prompt(item["spec"])
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(Sample(
            id=f"stdin_program-{i:03d}",
            input=prompt,
            target=item["ref_code"].strip(),
            metadata={"ptype": "stdin_program", "fresh": True, "entry": "stdin", "tests": tests},
        ))
        i += 1
    return out


def coding_samples():
    """Build all 180 coding samples (60 per ptype). Deterministic via fixed seeds."""
    return _spec_samples() + _bug_samples() + _stdin_samples()


# ---------- scorer ----------

@scorer(metrics=[accuracy(), stderr()])
def coding_scorer():
    """Run the model's code in the Docker sandbox against hidden tests. Score CORRECT iff harness prints PASS."""
    async def score(state, target):
        reply = state.output.completion or ""
        meta = state.metadata

        if not grade_reply(reply, meta):
            return Score(value=INCORRECT, answer="", explanation="no usable Python code block")

        code = extract_code(reply)
        tests = meta.get("tests")
        entry = meta.get("entry")
        if code is None or tests is None or entry is None:
            return Score(value=INCORRECT, answer="", explanation="missing harness metadata")

        program = build_harness(code, tests, entry)

        from inspect_ai.util import sandbox
        try:
            res = await sandbox().exec(["python3", "-c", program], timeout=60)
        except Exception as ex:
            return Score(value=INCORRECT, answer="", explanation=f"sandbox error: {ex}")

        ok = res.success and parse_harness(res.stdout)
        return Score(
            value=CORRECT if ok else INCORRECT,
            answer="PASS" if ok else "FAIL",
            explanation=None if ok else (res.stderr or res.stdout or "")[:500],
        )
    return score


def fresh_coding():
    """Return the inspect Task for the fresh coding benchmark (3 ptypes x 60 items, sandbox=True in catalog)."""
    return Task(dataset=MemoryDataset(coding_samples(), name="fresh_coding"), scorer=coding_scorer(),
                sandbox="docker")


# ---------- self-test ----------

def _selftest():
    sys.stdout.reconfigure(encoding="utf-8")

    # 1. Build dataset, check counts, unique ids, valid targets
    ds1 = coding_samples()
    n = len(ds1)
    assert n == PER_TYPE * 3, f"expected {PER_TYPE * 3} samples, got {n}"

    counts = {}
    ids = set()
    for s in ds1:
        p = s.metadata["ptype"]
        counts[p] = counts.get(p, 0) + 1
        assert s.id not in ids, f"duplicate id {s.id}"
        ids.add(s.id)
        assert s.target, f"empty target for {s.id}"
        assert s.metadata.get("fresh") is True, f"missing fresh flag for {s.id}"
        assert p in ("spec_function", "bug_fix", "stdin_program"), f"bad ptype {p}"
        assert "tests" in s.metadata and len(s.metadata["tests"]) >= 8, f"insufficient tests for {s.id}"
        entry = s.metadata.get("entry")
        assert entry, f"missing entry for {s.id}"
        if p in ("spec_function", "bug_fix"):
            assert re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", s.target, flags=re.MULTILINE), \
                f"target for {s.id} does not define entry {entry!r}"
        else:
            assert entry == "stdin", f"unexpected entry {entry!r} for {s.id}"
    assert counts == {"spec_function": PER_TYPE, "bug_fix": PER_TYPE, "stdin_program": PER_TYPE}, counts

    # 2. Determinism: build twice, compare all fields
    ds2 = coding_samples()
    key = lambda s: (s.id, s.input, s.target, repr(s.metadata))
    assert [key(s) for s in ds1] == [key(s) for s in ds2], "dataset is not deterministic"

    # 3. grade_reply: 3 handwritten replies per ptype (correct, wrong, edge/missing block)
    spec_meta = {"ptype": "spec_function", "entry": "my_fn"}
    bug_meta = {"ptype": "bug_fix", "entry": "my_fn"}
    stdin_meta = {"ptype": "stdin_program", "entry": "stdin"}

    # spec_function: correct defines my_fn; wrong defines other_fn; edge has no code block at all
    assert grade_reply("```python\ndef my_fn(x):\n    return x\n```", spec_meta) is True
    assert grade_reply("```python\ndef other_fn(x):\n    return x\n```", spec_meta) is False
    assert grade_reply("I believe the solution is: def my_fn(x): return x", spec_meta) is False

    # bug_fix: correct defines my_fn; wrong has no matching def; edge is empty string (no block)
    assert grade_reply("```python\ndef my_fn(x):\n    return x + 1\n```", bug_meta) is True
    assert grade_reply("```python\nclass A:\n    pass\n```", bug_meta) is False
    assert grade_reply("", bug_meta) is False

    # stdin_program: correct uses input(); wrong has no stdin reference; edge uses wrong fence language
    assert grade_reply("```python\nimport sys\nprint(input())\n```", stdin_meta) is True
    assert grade_reply("```python\ndef f():\n    return 1\n```", stdin_meta) is False
    assert grade_reply("```text\nprint(input())\n```", stdin_meta) is False

    # 4. Harness: run reference (expect PASS) and deliberately wrong code (expect FAIL) for each ptype.
    #    Test entries are (args_tuple, expected) pairs, matching the contract the dataset builders use.
    ref_fn = "def add(a, b):\n    return a + b\n"
    wrong_fn = "def add(a, b):\n    return a - b\n"
    fn_tests = [((1, 2), 3), ((0, 0), 0), ((-5, 5), 0)]
    assert parse_harness(_run_trusted(build_harness(ref_fn, fn_tests, "add"))) is True
    assert _run_trusted(build_harness(wrong_fn, fn_tests, "add")).strip().splitlines()[-1] == "FAIL"

    # A function that raises on a test must yield FAIL (harness catches it), not a harness crash.
    raising_fn = "def add(a, b):\n    raise ValueError('boom')\n"
    assert parse_harness(_run_trusted(build_harness(raising_fn, fn_tests, "add"))) is False

    # Model code that prints "PASS" must NOT cause a false positive: the harness captures the function's
    # stdout (and __stdout__), requires it to be empty, and only then emits its own PASS/FAIL token.
    sneaky_fn = "def add(a, b):\n    print('PASS')\n    return a - b\n"
    assert parse_harness(_run_trusted(build_harness(sneaky_fn, fn_tests, "add"))) is False

    # stdin_program: subprocess harness
    ref_stdin = "import sys\nprint(int(sys.stdin.readline()) * 2)\n"
    wrong_stdin = "import sys\nprint(int(sys.stdin.readline()) * 3)\n"
    stdin_tests = [("1", "2"), ("2", "4"), ("-4", "-8")]
    assert parse_harness(_run_trusted(build_harness(ref_stdin, stdin_tests, "stdin"))) is True
    assert _run_trusted(build_harness(wrong_stdin, stdin_tests, "stdin")).strip().splitlines()[-1] == "FAIL"

    # 5. Verify all 180 reference implementations pass their own hidden tests (trusted code, self-test only)
    for s in ds1:
        harness = build_harness(s.target, s.metadata["tests"], s.metadata["entry"])
        assert parse_harness(_run_trusted(harness)), f"reference failed for {s.id} ({s.metadata['ptype']})"

    print(f"SELFTEST OK {n} samples")


if __name__ == "__main__":
    _selftest()
