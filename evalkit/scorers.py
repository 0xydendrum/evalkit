"""Scorers and item filters that replace upstream ones which `python -m evalkit.run --audit` found broken (2.4 loop 4b).

The audit feeds each source's REAL scorer a reference, an empty and a known-wrong reply. These came out wrong:
  bbh exact-match / dyck   match(location="end") strips punctuation, so the dyck key 'ANSWER: >' became "answer" and any
                           bracket string passed; 'ANSWER: 15' passed for target '5'              -> bbh_strict
  gsm8k, mgsm              match(numeric=True) compares 5 significant digits: 129201 passed for 129200 -> numeric_exact
  mbpp                     ignores the sample's test_imports, so 10 of 257 references die on `math`   -> mbpp_verify
  apps                     compares raw stdout, so '-' != '-\\n' and trailing spaces fail correct code  -> apps_verify
  math (sympy scorer)      cannot parse some of its own targets (matrices, intervals, percents) and raises
                           -> math_skip drops those items at build time instead of leaving silent grader errors
  apps                     a handful of items are not gradable at all (APPS_UNGRADABLE)                -> apps_skip
Everything here is evalkit's own code: nothing in site-packages is edited. catalog.py plugs these in.
"""
import ast
import asyncio
import concurrent.futures
import re
from decimal import Decimal, InvalidOperation

from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, answer, choice, grouped, scorer, stderr

# ---------------------------------------------------------------- bbh


def final_answer_text(completion):
    """The reply's final answer: the first line after the last 'ANSWER:' (case-insensitive), else the last non-empty line."""
    text = completion or ""
    parts = re.split(r"ANSWER\s*:", text, flags=re.I)
    if len(parts) > 1:
        rest = parts[-1].strip()
        return rest.splitlines()[0].strip() if rest else ""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


_WRAP = "*_`\"'$ "


def strict_equal(completion, key):
    """Exact comparison, case-insensitive for words: no punctuation stripping, no endswith. The dyck key is stored as
    'ANSWER: ) } }', so a leading 'ANSWER:' is taken off the key too."""
    got = final_answer_text(completion).strip(_WRAP)     # '**ANSWER:** 5', 'ANSWER: **5**', '`>`', '"5"', '$5$'
    want = re.sub(r"^\s*ANSWER\s*:\s*", "", key, flags=re.I).strip()
    if got[-1:] in (".", ",") and not want.endswith(got[-1]):   # one sentence-final mark: a lost correct answer is
        got = got[:-1].strip(_WRAP)                              # an instrument error too
    if re.fullmatch(r"[\s()\[\]{}<>]+", want):                 # dyck: brackets only, spacing does not matter
        return bool(got) and re.sub(r"\s+", "", got) == re.sub(r"\s+", "", want), got
    return bool(got) and got.casefold() == want.casefold(), got


@scorer(metrics=[grouped(accuracy(), "dataset_name"), stderr()])
def bbh_strict():
    """inspect_evals' bbh_scorer with the exact-match and dyck branch made strict; multiple choice (choice()) and
    binary (answer(pattern="word"), already an exact word match) keep their own scorers."""
    choice_score, word_score = choice(), answer(pattern="word")

    async def score(state, target):
        kind = state.metadata["dataset_type"]
        kind = str(getattr(kind, "name", kind)).upper()
        if "MULTIPLE" in kind:
            return await choice_score(state, target)
        if "BINARY" in kind:
            return await word_score(state, target)
        if kind not in ("EXACT_MATCH", "DYCK"):
            raise ValueError(f"bbh_strict: unknown dataset_type {kind}")
        ok, got = strict_equal(state.output.completion, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=got, explanation=state.output.completion)
    return score


# ---------------------------------------------------------------- gsm8k, mgsm
_TRIM = "!?:;,()[]{}'\"`"
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _clean(s):
    s = re.sub(r"\\([$,£€*_])", r"\1", s)                    # LaTeX-escaped currency
    s = re.sub(r"[$£€*_]", "", s)                            # currency and markdown marks
    s = _THOUSANDS.sub("", s)                                # 1,200 -> 1200 ('1,5' stays, it is not a thousands group)
    return re.sub(r"\.(?=\s|$|\D)", "", s)                   # a full stop that ends a sentence


def to_decimal(token):
    """A finite Decimal, or None. ASCII and other Unicode decimal digits parse directly; vulgar fractions, Chinese
    numerals and Unicode minus go through inspect's parser (float, then exact repr) so mgsm replies in those scripts
    still count."""
    token = token.strip(_TRIM)
    try:
        d = Decimal(token)
        return d if d.is_finite() else None
    except InvalidOperation:
        pass
    if token.isascii():
        return None
    try:
        from inspect_ai.scorer._unicode import unicode_number_to_float
        f = unicode_number_to_float(token)
        return Decimal(repr(f)) if f == f and abs(f) != float("inf") else None
    except (ValueError, TypeError, InvalidOperation):
        return None


def last_number(text):
    """The last whitespace-separated token of the reply that is a number (what match(location='end') looked at)."""
    for tok in reversed(re.split(r"\s+", _clean(text or ""))):
        d = to_decimal(tok)
        if d is not None:
            return d
    return None


@scorer(metrics=[accuracy(), stderr()])
def numeric_exact():
    """Last number of the reply equals the key as a Decimal. Replaces match(numeric=True), which rounds to 5 digits."""
    async def score(state, target):
        want = to_decimal(_clean(target.text).strip())
        if want is None:
            raise ValueError(f"numeric_exact: key {target.text!r} is not a number")
        got = last_number(state.output.completion)
        return Score(value=CORRECT if got is not None and got == want else INCORRECT,
                     answer="" if got is None else str(got), explanation=state.output.completion)
    return score


# ---------------------------------------------------------------- mbpp
MBPP_TIMEOUT = 30


def mbpp_program(completion, tests, imports):
    """The model's code, then the sample's test_imports, then each assert (with the failing assert as its message)."""
    from inspect_evals.mbpp.mbpp import find_code
    code = find_code(completion)
    if imports:
        code += "\n" + "\n".join(imports)
    for t in tests:
        code += f"\n{t}, {t[len('assert '):]!r}"
    return code


@scorer(metrics=[accuracy(), stderr()])
def mbpp_verify():
    """inspect_evals' mbpp verify() plus the sample's test_imports (the tests of 10 of 257 items use `math`)."""
    from inspect_ai.util import ExecResult, sandbox

    async def score(state, target):
        code = mbpp_program(state.output.completion, target.target, (state.metadata or {}).get("test_imports") or [])
        explanation = f"The following code was executed:\n\n```python\n{code}\n```\n"
        try:
            result = await sandbox().exec(cmd=["python", "-c", code], timeout=MBPP_TIMEOUT)
            explanation += "All test cases passed.\n" if result.success else \
                f"Code did not pass all test cases.\n```python\n{result.stderr}\n```\n"
        except TimeoutError:
            result = ExecResult(False, 1, "", "Verification timed out.")
            explanation += "Verification timed out."
        return Score(value=CORRECT if result.success else INCORRECT, answer=state.output.completion,
                     explanation=explanation)
    return score


# ---------------------------------------------------------------- apps
APPS_TIMEOUT = 120
APPS_MAX_CMD = 100000        # bytes, safely under ARG_MAX (same cap as upstream)

# The sandbox-side normaliser: trailing whitespace of every line and trailing blank lines (standard APPS practice).
# Nothing looser: leading whitespace, inner blanks, case and float digits all still count.
APPS_NORM_SRC = (
    "def _apps_norm(x):\n"
    "    if not isinstance(x, str):\n"
    "        return x\n"
    "    lines = [ln.rstrip() for ln in x.splitlines()]\n"
    "    while lines and not lines[-1]:\n"
    "        lines.pop()\n"
    "    return '\\n'.join(lines)\n"
)

# Items that whitespace-normalised exact comparison cannot grade, found by auditing the dataset's own reference
# solutions (python -m evalkit.run --audit; 295 items of the seeded pick order checked). For the special-judge and float
# ones, up to 12 of the dataset's solutions were run against the key and none of them matches it exactly.
_JUDGE = "several outputs are valid (the original checker is a special judge) but the key holds only one"
_FLOAT = "float output; the key is printed to fixed digits and the original checker compares with a tolerance"
APPS_UNGRADABLE = {
    43: _JUDGE, 386: "no dataset solution reproduces the key", 914: _JUDGE, 939: _JUDGE, 1077: _JUDGE, 1348: _JUDGE,
    1699: _JUDGE, 2136: _JUDGE, 2393: _JUDGE,
    437: _FLOAT, 519: _FLOAT, 611: _FLOAT, 624: _FLOAT, 1151: _FLOAT, 1657: _FLOAT, 2197: _FLOAT, 2199: _FLOAT,
    2404: "every expected output is the empty string",
    2492: "its reference solution needs numpy, which the sandbox image does not have; no pure-Python one was found to pass",
}


def apps_skip(x):
    """A reason when an APPS item cannot be graded fairly, else None (used as Source.skip)."""
    return APPS_UNGRADABLE.get(int((x.metadata or {}).get("problem_id", -1)))


def apps_program(completion, tests):
    """The model's code, the normaliser, and one normalised assert per test: assert _apps_norm(solution(IN)) == _apps_norm(OUT)."""
    from inspect_evals.apps.apps import find_code
    code = find_code(completion) + "\n\n" + APPS_NORM_SRC + "\n# Test cases\n"
    size = len(code)
    for t in tests:
        line = f"{t}, {t[len('assert '):]!r}\n"                 # fallback: the upstream exact assert
        try:
            cmp_ = ast.parse(t).body[0].test
            arg, want = cmp_.left.args[0], cmp_.comparators[0]
            if not (isinstance(cmp_.ops[0], ast.Eq) and cmp_.left.func.id == "solution"):
                raise ValueError
            line = (f"assert _apps_norm(solution({ast.get_source_segment(t, arg)})) == "
                    f"_apps_norm({ast.get_source_segment(t, want)}), {t[len('assert '):]!r}\n")
        except (SyntaxError, AttributeError, IndexError, ValueError):
            pass
        if size + len(line) > APPS_MAX_CMD:
            break
        code += line
        size += len(line)
    return code


@scorer(metrics=[accuracy(), stderr()])
def apps_verify():
    """inspect_evals' apps verify() with stdout compared after stripping trailing whitespace per line and trailing blanks."""
    from inspect_ai.util import ExecResult, sandbox

    async def score(state, target):
        code = apps_program(state.output.completion, target.target)
        explanation = f"The following code was executed:\n\n```python\n{code}\n```\n"
        try:
            result = await sandbox().exec(cmd=["python", "-c", code], timeout=APPS_TIMEOUT)
            explanation += "All test cases passed.\n" if result.success else \
                f"Code did not pass all test cases.\n```python\n{result.stderr}\n```\n"
        except TimeoutError:
            result = ExecResult(False, 1, "", "Verification timed out.")
            explanation += "Verification timed out."
        return Score(value=CORRECT if result.success else INCORRECT, answer=state.output.completion,
                     explanation=explanation)
    return score


# ---------------------------------------------------------------- math
def _run_sync(coro):
    """Run a coroutine to completion from sync code, also when an event loop is already running in this thread."""
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def math_skip(x):
    """A reason when expression_exact_match_sympy cannot parse this item's own key (it would raise on every reply)."""
    from inspect_evals.math.utils import _sympy_equal, normalize_final_answer
    key = _run_sync(normalize_final_answer(x.target if isinstance(x.target, str) else x.target[0]))
    try:
        _sympy_equal(key, key)
    except ValueError:
        return "the answer is not LaTeX the sympy scorer can parse (matrix, interval, percent ...)"
    return None
