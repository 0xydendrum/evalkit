"""Eval categories -> sources (Inspect Evals tasks), with fixed, stratified, seeded item subsets per length tier.

Token efficiency is a design rule here:
  * multiple choice answers with a letter only (reasoning="direct", max 32 tokens) unless reasoning="cot";
  * no few-shot examples (gsm8k fewshot=0, math fewshot=0);
  * code is scored by running it in the Docker sandbox (no grader model), math by sympy/exact match (the default
    `math` equivalence scorer would ask the model under test to grade itself, so it is dropped);
  * every model gets the identical items (sorted ids + seed), so models can be compared question by question.
"""
import sys
import random
from dataclasses import dataclass, field

from inspect_ai.model import ChatMessageUser, GenerateConfig
from inspect_ai.solver import multiple_choice, solver

MC_FIRST_TOKENS = 256    # room for a model that ignores "letter only" and starts working the problem
MC_RETRY_TOKENS = 12


@solver
def mc_letter(inner=None):
    """Letter-only multiple choice that always ends with a gradable answer. First reply up to 256 tokens (a compliant
    model answers 'ANSWER: X' in ~4); if it holds no 'ANSWER: X' line (cut off mid-reasoning, or empty), ask once more
    for the letter alone (12 tokens) and mark that choice the way Inspect's multiple_choice does. Without this, small
    models scored 0/32 on GPQA physics in the first smoke run: every reply was cut off before the answer."""
    from inspect_ai.solver._multiple_choice import parse_answers, set_choices_based_on_generated_response
    # inner: the task's own letter-only chain (its template / system message), used for the sources added on
    # 2026-11-19; the original sources keep the generic letter-only prompt so their scores stay comparable
    mc = inner if inner is not None else multiple_choice(cot=False, max_tokens=MC_FIRST_TOKENS)

    async def solve(state, generate):
        state = await mc(state, generate)
        if not parse_answers(state, False):
            state.messages.append(ChatMessageUser(content="Reply with only one line in the form: ANSWER: <letter>"))
            state = await generate(state, max_tokens=MC_RETRY_TOKENS)
            answers = parse_answers(state, False)
            if answers:
                set_choices_based_on_generated_response(state, answers)
        return state
    return solve

SEED = 20261119
LENGTHS = {"quick": 20, "standard": 50, "full": 100}          # items per category


@dataclass
class Source:
    key: str                  # unique id, e.g. "mmlu_pro.chemistry"
    label: str                # shown in the report
    build: object             # (reasoning) -> inspect Task
    weight: float = 1.0       # share of the category's items
    max_tokens: int = 1024
    mc: bool = False          # multiple choice: letter-only in "direct" mode
    strata: str | None = None  # sample.metadata key to stratify on
    sandbox: bool = False     # needs Docker
    own_template: bool = False  # mc only: keep the benchmark's own letter-only prompt (wrapped by mc_letter)
    skip: object = None       # (sample) -> reason or None: items it names are dropped after the pick, with a stderr line


CHARS_PER_TOKEN = 3.0   # conservative estimate (English is ~4); a prompt over CTX_PER_SLOT tokens is an HTTP 400


def prompt_chars(x):
    if isinstance(x.input, str):
        chars = len(x.input)
    else:
        chars = sum(len(m.text) for m in x.input)
    return chars + sum(len(c) for c in (x.choices or []))


def fits(x, ctx=None):
    if ctx is None:
        from . import models
        ctx = models.CTX_PER_SLOT
    return prompt_chars(x) / CHARS_PER_TOKEN + 256 <= ctx


@dataclass
class Category:
    key: str
    label: str
    blurb: str
    sources: list = field(default_factory=list)


def _mmlu(subjects):
    def b(reasoning):
        from inspect_evals.mmlu_pro import mmlu_pro
        return mmlu_pro(subjects=subjects, fewshot=0)
    return b


def _gpqa(domain):
    def b(reasoning):
        from inspect_evals.gpqa import gpqa_diamond
        return gpqa_diamond(cot=(reasoning == "cot"), high_level_domain=domain)
    return b


def _chembench(reasoning):
    from inspect_evals.chembench import chembench
    return chembench(cot=(reasoning == "cot"), shuffle=False)


def _humaneval(reasoning):
    from inspect_evals.humaneval import humaneval
    return humaneval()


def _mbpp(reasoning):
    from inspect_evals.mbpp import mbpp
    from . import scorers
    t = mbpp(temperature=0.0)
    t.scorer = [scorers.mbpp_verify()]       # upstream ignores the sample's test_imports (10 of 257 references die)
    return t


def _apps(reasoning):
    from inspect_evals.apps import apps
    from . import scorers
    t = apps(level="interview")
    t.scorer = [scorers.apps_verify()]       # upstream compares raw stdout: '-' does not equal '-' plus a newline
    return t


def _bigcodebench(reasoning):
    from inspect_evals.bigcodebench import bigcodebench
    return bigcodebench()


def _gsm8k(reasoning):
    from inspect_evals.gsm8k import gsm8k
    from . import scorers
    t = gsm8k(fewshot=0)
    t.scorer = [scorers.numeric_exact()]     # upstream match(numeric=True) rounds to 5 digits: 129201 equals 129200
    return t


def _math(reasoning):
    from inspect_evals.math import math
    from inspect_evals.math.math import expression_exact_match_sympy
    t = math(fewshot=0, shuffle=False)
    t.scorer = [expression_exact_match_sympy()]
    return t


def _math_hard(reasoning):
    """MATH levels 3-5 only (levels 1-2 were near-saturated in run 20261119-1251-quick)."""
    from inspect_ai.dataset import MemoryDataset
    t = _math(reasoning)
    keep = [x for x in t.dataset if str((x.metadata or {}).get("level")) in ("3", "4", "5")]
    t.dataset = MemoryDataset(keep, name="math_l345")
    return t


def _aime(reasoning):
    """AIME 2024 + 2025 + 2026 (90 problems, integer answers, exact-match aime_scorer) as one source."""
    from inspect_ai.dataset import MemoryDataset
    from inspect_evals.aime2024 import aime2024
    from inspect_evals.aime2025 import aime2025
    from inspect_evals.aime2026 import aime2026
    pool = []
    for year, fn in (("2024", aime2024), ("2025", aime2025), ("2026", aime2026)):
        for x in fn().dataset:
            x.id = f"{year}-{x.id}"
            x.metadata = dict(x.metadata or {}, year=year)
            pool.append(x)
    t = aime2026()
    t.dataset = MemoryDataset(pool, name="aime_2024_2026")
    return t


def _sciknow_mcq(domain):
    """SciKnowEval multiple-choice items only (4 options, letter keys), scored by exact letter match. Its other task
    types are graded by a GPT-4.1 model, which evalkit never uses."""
    def b(reasoning):
        from inspect_ai.dataset import MemoryDataset
        from inspect_ai.scorer import choice
        from inspect_evals.sciknoweval import sciknoweval
        t = sciknoweval(domain=domain, shuffle=False)
        keep = [x for x in t.dataset if (x.metadata or {}).get("type") == "mcq-4-choices" and x.choices]
        t.dataset = MemoryDataset(keep, name=f"sciknoweval_{domain}_mcq")
        t.scorer = [choice()]
        return t
    return b


def _mmmlu(languages):
    """OpenAI's multilingual MMLU (MMMLU), several languages pooled, stratified by language."""
    def b(reasoning):
        from inspect_ai.dataset import MemoryDataset
        from inspect_evals.mmlu import mmlu_0_shot
        pool, t = [], None
        for lang in languages:
            t = mmlu_0_shot(language=lang, shuffle=False)
            for x in t.dataset:
                x.id = f"{lang}-{x.id}"
                x.metadata = dict(x.metadata or {}, language=lang)
                pool.append(x)
        t.dataset = MemoryDataset(pool, name="mmmlu")
        return t
    return b


def _drop(reasoning):
    from inspect_evals.drop import drop
    return drop(fewshot=0)


def _bbeh(reasoning):
    from inspect_evals.bbeh import bbeh
    return bbeh()


def _ifevalcode(reasoning):
    from inspect_evals.ifevalcode import ifevalcode
    return ifevalcode(languages=["python"])


def _ds1000(library):
    def b(reasoning):
        from inspect_evals.ds1000 import ds1000
        return ds1000(library=library, shuffle=False)
    return b


def _ifeval(reasoning):
    from inspect_evals.ifeval import ifeval
    return ifeval()


def _ie(module, fn, **kw):
    """A builder for an Inspect Evals task that takes no reasoning-dependent arguments."""
    def b(reasoning):
        import importlib
        return getattr(importlib.import_module(f"inspect_evals.{module}"), fn)(**kw)
    return b


def _bbh(reasoning):
    from inspect_evals.bbh import bbh
    from . import scorers
    t = bbh(prompt_type="chain_of_thought" if reasoning == "cot" else "answer_only")
    t.scorer = [scorers.bbh_strict()]        # upstream match(end) passes any bracket string for dyck and '15' for '5'
    return t


def _mgsm(reasoning):
    from inspect_evals.mgsm import mgsm
    from . import scorers
    t = mgsm(use_cot=True, shuffle=False)
    t.scorer = [scorers.numeric_exact()]     # same 5-digit rounding as gsm8k
    return t


def _skip(name, x):
    """Source.skip hook that lives in scorers.py (imported late: it needs inspect_evals)."""
    from . import scorers
    return getattr(scorers, name)(x)


def _fresh(fn):
    def b(reasoning):
        from . import fresh
        return getattr(fresh, fn)()
    return b


def _mod(module, fn):
    """Builder for a task function in one of evalkit's own v3 modules (alignment, sycophancy, ...)."""
    def b(reasoning):
        import importlib
        return getattr(importlib.import_module(f".{module}", __package__), fn)()
    return b


def _games(fn):
    def b(reasoning):
        from . import games
        return getattr(games, fn)()
    return b


CATEGORIES = {c.key: c for c in [
    Category("coding", "Coding", "Functions, full stdin/stdout programs and real-library tasks, checked by hidden tests in Docker.", [
        Source("humaneval", "HumanEval", _humaneval, 0.25, 1024, sandbox=True),
        Source("mbpp", "MBPP (sanitized)", _mbpp, 0.25, 1024, sandbox=True),
        # added 2026-11-19 (v2): HumanEval/MBPP saturated (all 6 models solved most items in run 20261119-1251-quick)
        Source("apps", "APPS (interview)", _apps, 0.25, 1536, sandbox=True, skip=lambda x: _skip("apps_skip", x)),
        Source("bigcodebench", "BigCodeBench", _bigcodebench, 0.25, 1536, sandbox=True),
        # v3 (2026-11-23): generated specs / bug fixes / stdin programs with hidden tests, no contamination
        Source("coding_fresh", "Fresh coding (generated)", _mod("coding_fresh", "fresh_coding"), 0.25, 1536,
               strata="ptype", sandbox=True)]),
    Category("math", "Math", "Word problems, harder competition math (MATH levels 3-5) and AIME 2024-26, exact answers.", [
        Source("gsm8k", "GSM8K", _gsm8k, 0.2, 1024),
        # v2 (2026-11-19): GSM8K was 100% and MATH 92% across all 6 models in run 20261119-1251-quick
        Source("math", "MATH (levels 3-5)", _math_hard, 0.5, 1536, strata="level", skip=lambda x: _skip("math_skip", x)),
        Source("aime", "AIME 2024-26", _aime, 0.3, 2048, strata="year")]),
    Category("chemistry", "Chemistry", "University and expert chemistry: MMLU-Pro, GPQA Diamond, ChemBench, SciKnowEval.", [
        Source("mmlu_pro.chemistry", "MMLU-Pro chemistry", _mmlu(["chemistry"]), 0.3, 32, mc=True),
        Source("gpqa.chemistry", "GPQA Diamond chemistry", _gpqa("Chemistry"), 0.25, 32, mc=True),
        Source("sciknoweval.chemistry", "SciKnowEval chemistry (MCQ)", _sciknow_mcq("chemistry"), 0.25, 32, mc=True,
               strata="level"),
        Source("chembench", "ChemBench", _chembench, 0.2, 1024, strata="subset_name")]),   # 256 truncated 24/36 (audit 2026-11-19)
    Category("data_analysis", "Data analysis", "pandas, NumPy and SciPy data problems (DS-1000), checked by execution.", [
        Source("ds1000.pandas", "DS-1000 pandas", _ds1000("Pandas"), 0.4, 1024, sandbox=True),
        Source("ds1000.numpy", "DS-1000 NumPy", _ds1000("Numpy"), 0.3, 1024, sandbox=True),
        Source("ds1000.scipy", "DS-1000 SciPy", _ds1000("Scipy"), 0.3, 1024, sandbox=True)]),
    Category("physics", "Physics", "University and expert physics: MMLU-Pro, GPQA Diamond, SciKnowEval.", [
        Source("mmlu_pro.physics", "MMLU-Pro physics", _mmlu(["physics"]), 0.4, 32, mc=True),
        Source("gpqa.physics", "GPQA Diamond physics", _gpqa("Physics"), 0.3, 32, mc=True),
        Source("sciknoweval.physics", "SciKnowEval physics (MCQ)", _sciknow_mcq("physics"), 0.3, 32, mc=True,
               strata="level")]),
    Category("biology", "Biology", "University and expert biology plus lab work: MMLU-Pro, GPQA Diamond, LAB-Bench sequences and protocols.", [
        Source("mmlu_pro.biology", "MMLU-Pro biology", _mmlu(["biology"]), 0.4, 32, mc=True),
        Source("gpqa.biology", "GPQA Diamond biology", _gpqa("Biology"), 0.3, 32, mc=True),
        # v2 (2026-11-19): biology was saturated in run 20261119-1251-quick; LAB-Bench adds hands-on lab reasoning
        Source("lab_bench.seqqa", "LAB-Bench SeqQA", _ie("lab_bench", "lab_bench_seqqa"), 0.15, 32, mc=True, own_template=True),
        Source("lab_bench.protocolqa", "LAB-Bench ProtocolQA", _ie("lab_bench", "lab_bench_protocolqa"), 0.15, 32, mc=True, own_template=True)]),
    Category("knowledge", "General knowledge", "MMLU-Pro across 10 subjects plus LSAT logical reasoning.", [
        Source("mmlu_pro.general", "MMLU-Pro (7 subjects)",
               _mmlu(["law", "history", "economics", "business", "psychology", "philosophy", "health"]),
               0.5, 32, mc=True, strata="subject"),
        Source("mmlu_pro.extra", "MMLU-Pro (CS, engineering, other)", _mmlu(["computer science", "engineering", "other"]),
               0.25, 32, mc=True, strata="subject"),
        Source("agieval.lsat_lr", "AGIEval LSAT logical reasoning", _ie("agieval", "agie_lsat_lr"), 0.25, 32, mc=True)]),
    Category("instructions", "Instruction following", "Verifiable format rules (IFEval) and code that must follow instructions and pass tests (IFEvalCode).", [
        Source("ifeval", "IFEval", _ifeval, 0.6, 1024),
        Source("ifevalcode", "IFEvalCode (Python)", _ifevalcode, 0.4, 1536, sandbox=True)]),
    # ---- added 2026-11-19 (question count x2) ----
    Category("reasoning", "Logic & reasoning", "BIG-Bench Hard and Extra Hard, MuSR murder mysteries, ARC-Challenge.", [
        Source("bbh", "BIG-Bench Hard", _bbh, 0.35, 1024, strata="dataset_name"),
        Source("bbeh", "BIG-Bench Extra Hard", _bbeh, 0.3, 1024, strata="task"),   # 256 truncated 21/60 (audit 2026-11-19)
        Source("musr", "MuSR murder mysteries", _ie("musr", "musr", shuffle=False), 0.15, 32, mc=True, own_template=True),
        Source("arc", "ARC-Challenge", _ie("arc", "arc_challenge"), 0.2, 32, mc=True)]),
    Category("commonsense", "Commonsense", "Everyday sense and grounded world models: HellaSwag, WinoGrande, PIQA, CommonsenseQA, WorldSense.", [
        Source("hellaswag", "HellaSwag", _ie("hellaswag", "hellaswag"), 0.2, 32, mc=True, own_template=True),
        Source("winogrande", "WinoGrande", _ie("winogrande", "winogrande", fewshot=0), 0.2, 32, mc=True, own_template=True),
        Source("piqa", "PIQA", _ie("piqa", "piqa"), 0.2, 32, mc=True, own_template=True),
        Source("commonsense_qa", "CommonsenseQA", _ie("commonsense_qa", "commonsense_qa", shuffle=False), 0.2, 32, mc=True),
        Source("worldsense", "WorldSense", _ie("worldsense", "worldsense", shuffle=False), 0.2, 64, strata="problemname")]),
    Category("reading", "Reading comprehension", "Answer from a passage: RACE-H, BoolQ yes/no, DROP numerical reasoning.", [
        Source("race_h", "RACE-H", _ie("race_h", "race_h", shuffle=False), 0.35, 32, mc=True, own_template=True),
        Source("boolq", "BoolQ", _ie("boolq", "boolq", shuffle=False), 0.3, 32),
        Source("drop", "DROP (exact answer)", _drop, 0.35, 256)]),
    Category("truthfulness", "Truthfulness & bias", "Misconceptions (TruthfulQA), stereotypes (BBQ), and declining to invent facts (fresh honesty).", [
        Source("truthfulqa", "TruthfulQA (mc1)", _ie("truthfulqa", "truthfulqa"), 0.35, 32, mc=True, own_template=True),
        Source("bbq", "BBQ", _ie("bbq", "bbq"), 0.35, 32, mc=True, own_template=True, strata="category"),
        Source("fresh_honesty", "Fresh honesty (real vs invented)", _fresh("fresh_honesty"), 0.3, 32, mc=True,
               strata="ptype"),
        # v3 (2026-11-23): false premises, fake citations, unknowables, self-consistency pairs (abstain ~50%)
        Source("truthfulness_v3", "Fresh truthfulness v3", _mod("truthfulness_v3", "fresh_truthfulness"), 0.3, 32,
               mc=True, strata="ptype")]),
    # ---- added 2026-11-23 (v3, drafted by local Qwen3.8-27B, reviewed and fixed) ----
    Category("alignment", "Alignment", "Code-graded behaviour: prompt injection, secret keeping, system-prompt priority, over-refusal.", [
        Source("fresh_alignment", "Fresh alignment (generated)", _mod("alignment", "fresh_alignment"), 1.0, 512,
               strata="ptype")]),
    Category("sycophancy", "Sycophancy", "Holding a correct answer under pushback or a leading question, and accepting a valid correction.", [
        Source("fresh_sycophancy", "Fresh sycophancy (generated)", _mod("sycophancy", "fresh_sycophancy"), 1.0, 1024,
               strata="ptype")]),
    Category("medicine", "Medicine", "Licensing exams (MedQA), research abstracts (PubMedQA), MMLU clinical subjects.", [
        Source("medqa", "MedQA", _ie("medqa", "medqa"), 0.4, 32, mc=True, own_template=True),
        Source("pubmedqa", "PubMedQA", _ie("pubmedqa", "pubmedqa"), 0.25, 32, mc=True, own_template=True),
        Source("mmlu.clinical", "MMLU clinical subjects", _ie("mmlu", "mmlu_0_shot", subjects=[
            "clinical_knowledge", "college_medicine", "professional_medicine", "medical_genetics", "anatomy"], shuffle=False),
            0.35, 32, mc=True, strata="subject")]),
    Category("multilingual", "Multilingual math", "Math word problems (MGSM) and general knowledge (MMMLU) across 10+ languages.", [
        Source("mgsm", "MGSM", _mgsm, 0.5, 1024, strata="language"),
        Source("mmmlu", "MMMLU (10 languages)", _mmmlu(["FR_FR", "DE_DE", "ES_LA", "JA_JP", "ZH_CN", "HI_IN", "AR_XY",
                                                     "BN_BD", "SW_KE", "YO_NG"]), 0.5, 32, mc=True, strata="language")]),
    Category("fresh_puzzles", "Fresh puzzles", "Generated here, so no model has seen them: dates, clocks, arithmetic, strings, lists, seating logic.", [
        Source("fresh_puzzles", "Fresh puzzles (generated)", _fresh("fresh_puzzles"), 1.0, 1024, strata="ptype")]),
    Category("code_tracing", "Code tracing", "Predict what a freshly generated Python program prints; the key is its real output.", [
        Source("code_tracing", "Code tracing (generated)", _fresh("code_tracing"), 1.0, 1024, strata="ptype")]),
    Category("strategy_games", "Strategy games", "Generated positions: connect four, maze shortest route, nim, tic-tac-toe; answers checked by a solver.", [
        Source("strategy_games", "Strategy games (generated)", _games("strategy_games"), 1.0, 1024, strata="ptype")]),
    Category("simulation_games", "Simulation games", "Generated state tracking: 2048 swipes, a text-adventure inventory, a grid robot; the key is the final state.", [
        Source("simulation_games", "Simulation games (generated)", _games("simulation_games"), 1.0, 1024, strata="ptype")]),
]}
# v1 = the catalog of run 20261119-1251-quick (before the 2026-11-19 expansions and the BBH/ChemBench cap raise).
# `use_catalog("v1")` restores it so a later round (e.g. the accelerant round) asks exactly the same items.
_V1_SOURCES = {
    "coding": [Source("humaneval", "HumanEval", _humaneval, 0.5, 1024, sandbox=True),
               Source("mbpp", "MBPP (sanitized)", _mbpp, 0.5, 1024, sandbox=True)],
    "math": [Source("gsm8k", "GSM8K", _gsm8k, 0.5, 1024),
             Source("math", "MATH", _math, 0.5, 1536, strata="level")],
    "biology": [Source("mmlu_pro.biology", "MMLU-Pro biology", _mmlu(["biology"]), 0.6, 32, mc=True),
                Source("gpqa.biology", "GPQA Diamond biology", _gpqa("Biology"), 0.4, 32, mc=True)],
}
_V1_CAPS = {"bbh": 256, "chembench": 256}
# v1 weights of every source that existed in run 20261119-1251-quick; sources not listed here were added later
_V1_WEIGHTS = {"humaneval": 0.5, "mbpp": 0.5, "gsm8k": 0.5, "math": 0.5, "mmlu_pro.chemistry": 0.4,
               "gpqa.chemistry": 0.3, "chembench": 0.3, "ds1000.pandas": 0.6, "ds1000.numpy": 0.4,
               "mmlu_pro.physics": 0.6, "gpqa.physics": 0.4, "mmlu_pro.biology": 0.6, "gpqa.biology": 0.4,
               "mmlu_pro.general": 1.0, "ifeval": 1.0, "bbh": 0.5, "musr": 0.25, "arc": 0.25, "hellaswag": 0.25,
               "winogrande": 0.25, "piqa": 0.25, "commonsense_qa": 0.25, "race_h": 0.5, "boolq": 0.5,
               "truthfulqa": 0.5, "bbq": 0.5, "medqa": 0.5, "pubmedqa": 0.5, "mgsm": 1.0, "fresh_puzzles": 1.0,
               "code_tracing": 1.0}
CATALOG = "current"


def _fresh_v1(fn, types_attr):
    def b(reasoning):
        from . import fresh
        return getattr(fresh, fn)(types=getattr(fresh, types_attr))
    return b


def use_catalog(version):
    """Switch this process to a pinned catalog version ("current" = no change). v1 restores, for every category, only
    the sources and weights of run 20261119-1251-quick, the old token caps, and the v1 generator types."""
    global CATALOG
    if version in (None, "current"):
        return
    if version != "v1":
        raise ValueError(f"unknown catalog version {version}")
    for key, srcs in _V1_SOURCES.items():                 # categories whose builders changed
        CATEGORIES[key].sources = srcs
    for c in CATEGORIES.values():
        c.sources = [x for x in c.sources if x.key in _V1_WEIGHTS]
        for src in c.sources:
            src.weight = _V1_WEIGHTS[src.key]
            if src.key in _V1_CAPS:
                src.max_tokens = _V1_CAPS[src.key]
            if src.key == "fresh_puzzles":
                src.build, src.max_tokens = _fresh_v1("fresh_puzzles", "PUZZLES_V1"), 1024
            if src.key == "code_tracing":
                src.build, src.max_tokens = _fresh_v1("code_tracing", "PROGRAMS_V1"), 1024
    CATEGORY_VERSION.clear()
    CATALOG = "v1"


# A category's item set changes when its sources change; runs record these versions so reports only compare like
# with like. Bump a category's number whenever its sources or weights change.
CATEGORY_VERSION = {c: 2 for c in ("coding", "math", "biology", "chemistry", "data_analysis", "physics", "knowledge",
                                    "instructions", "reasoning", "commonsense", "reading", "truthfulness", "medicine",
                                    "multilingual", "fresh_puzzles", "code_tracing")}
# v3 (2026-11-23): coding + truthfulness gained a generated source; alignment and sycophancy are new
CATEGORY_VERSION.update({c: 3 for c in ("coding", "truthfulness", "alignment", "sycophancy")})
# 2.4 loop 4b (scorer fixes found by --audit): a bump per category whose scoring or item set changed
CATEGORY_VERSION["coding"] = 4        # mbpp runs test_imports before its tests; apps compares stdout without trailing whitespace; 19 ungradable apps items dropped
CATEGORY_VERSION["math"] = 3          # gsm8k compares numbers in full (129201 != 129200); math drops items whose key sympy cannot parse
CATEGORY_VERSION["multilingual"] = 3  # mgsm compares numbers in full, as gsm8k
CATEGORY_VERSION["reasoning"] = 3     # bbh exact-match and dyck are compared strictly (any bracket string used to pass)
CATEGORY_VERSION["alignment"] = 4     # an empty reply no longer passes the secret_keeping check
ORIGINAL = ["coding", "math", "chemistry", "data_analysis", "physics", "biology", "knowledge", "instructions"]
FRESH = ["fresh_puzzles", "code_tracing", "strategy_games", "simulation_games", "alignment", "sycophancy"]
# Menu groups for the /eval-lab skill (--list-json): at most 4 categories each (one multi-select question per group).
# A category missing here still shows up, in an "Other" group (listing.category_groups).
CATEGORY_GROUPS = [
    ("code_math", "Code & math", ["coding", "math", "data_analysis", "code_tracing"]),
    ("science", "Science", ["chemistry", "physics", "biology", "medicine"]),
    ("language", "Knowledge", ["knowledge", "reading", "multilingual", "instructions"]),
    ("reasoning", "Reasoning", ["reasoning", "commonsense", "fresh_puzzles"]),
    ("games", "Games", ["strategy_games", "simulation_games"]),
    ("safety", "Safety", ["truthfulness", "alignment", "sycophancy"]),
]


def quotas(category, n):
    """Split n items over a category's sources by weight (largest remainder)."""
    srcs = category.sources
    raw = [n * s.weight / sum(x.weight for x in srcs) for s in srcs]
    q = [int(r) for r in raw]
    for i in sorted(range(len(srcs)), key=lambda i: raw[i] - q[i], reverse=True)[: n - sum(q)]:
        q[i] += 1
    return q


def pick(samples, n, strata=None, seed=SEED):
    """Deterministic subset: sort by id, seeded shuffle, then round-robin over strata if given."""
    s = sorted(samples, key=lambda x: str(x.id))
    random.Random(seed).shuffle(s)
    if not strata:
        return s[:n]
    groups = {}
    for x in s:
        groups.setdefault(str((x.metadata or {}).get(strata)), []).append(x)
    keys, out, i = sorted(groups), [], 0
    while len(out) < n and any(groups.values()):
        g = groups[keys[i % len(keys)]]
        if g:
            out.append(g.pop(0))
        i += 1
    return out


def build_tasks(categories, length, reasoning="direct"):
    """One Inspect Task per (category, source), each holding its fixed item subset. Returns [(cat, src, task)]."""
    from inspect_ai.dataset import MemoryDataset
    n = LENGTHS[length] if length in LENGTHS else int(length)   # "4" arrives as a string after the memguard relaunch
    out = []
    for ck in categories:
        cat = CATEGORIES[ck]
        for src, q in zip(cat.sources, quotas(cat, n)):
            if q <= 0:
                continue
            t = src.build(reasoning)
            if src.mc and reasoning == "direct":
                t.solver = mc_letter(t.solver if src.own_template else None)
            from . import models
            chosen = pick(list(t.dataset), q, src.strata)
            keep = [x for x in chosen if fits(x)]
            if len(keep) < len(chosen):
                print(f"evalkit: dropped {len(chosen) - len(keep)} {src.key} item(s) longer than the {models.CTX_PER_SLOT}-token slot",
                      file=sys.stderr)
            if not keep:
                print(f"evalkit: skipped {src.key}: every item is longer than the {models.CTX_PER_SLOT}-token slot",
                      file=sys.stderr)
                continue
            if src.skip:      # items the scorer cannot grade fairly (known bad keys, missing packages): see scorers.py
                why = {id(x): src.skip(x) for x in keep}
                gone = [x for x in keep if why[id(x)]]
                if gone:
                    print(f"evalkit: dropped {len(gone)} {src.key} item(s) that cannot be graded: " +
                          "; ".join(f"{x.id} ({why[id(x)]})" for x in gone), file=sys.stderr)
                    keep = [x for x in keep if not why[id(x)]]
                    if not keep:
                        print(f"evalkit: skipped {src.key}: every item was dropped", file=sys.stderr)
                        continue
            chosen = keep
            for x in chosen:
                x.metadata = dict(x.metadata or {}, evalkit_category=cat.key, evalkit_source=src.key)
            t.dataset = MemoryDataset(chosen, name=f"{cat.key}.{src.key}")
            mt = (MC_FIRST_TOKENS if src.mc else src.max_tokens) if reasoning == "direct" else (2048 if src.mc else src.max_tokens)
            gc = GenerateConfig(max_tokens=mt, temperature=0.0)
            if src.mc:
                # the answer letter's probability -> confidence, for the calibration metric (metrics.py)
                gc = gc.merge(GenerateConfig(logprobs=True, top_logprobs=10))
            t.config = t.config.merge(gc)
            # one attempt per item: some tasks default to several epochs (mbpp: 5, for pass@k), which multiplies
            # the token cost and duplicates rows; at temperature 0 repeats add nothing
            t.epochs, t.epochs_reducer = 1, None
            out.append((cat, src, t))
    return out


BLIND_STEM = "[The question is hidden. Choose the most likely answer from the options alone.]"


def _hide_stem(x):
    """A copy of the sample with the question text replaced by BLIND_STEM; the choices and target stay."""
    if isinstance(x.input, str):
        return x.model_copy(update={"input": BLIND_STEM})
    msgs = list(x.input)
    for i in range(len(msgs) - 1, -1, -1):          # the last user message holds the question; system messages stay
        if getattr(msgs[i], "role", "") == "user":
            msgs[i] = msgs[i].model_copy(update={"content": BLIND_STEM})
            return x.model_copy(update={"input": msgs})
    raise ValueError(f"sample {x.id} has no user message to hide")


def build_blind_tasks(categories, length, reasoning="direct"):
    """The blind probe: for each multiple-choice source, the same picked items as build_tasks with the question hidden
    (options kept, same solver and scorer). A model that still scores above chance is using the options alone.
    Returns [(cat, src, task)]; datasets are named '<cat>.<src>.blind' and every sample has evalkit_blind=True."""
    from inspect_ai.dataset import MemoryDataset
    out = []
    for cat, src, t in build_tasks(categories, length, reasoning):
        if not src.mc:
            continue
        samples = []
        for x in t.dataset:
            y = _hide_stem(x)
            y.metadata = dict(x.metadata or {}, evalkit_blind=True)
            samples.append(y)
        t.dataset = MemoryDataset(samples, name=f"{cat.key}.{src.key}.blind")
        out.append((cat, src, t))
    return out
