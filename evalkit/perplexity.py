"""evalkit.perplexity: language-modelling quality via llama-perplexity.

This is a CLI, not an inspect_ai task. It measures perplexity and bits-per-byte
for each model in evalkit.models on local text corpora, using llama.cpp's
llama-perplexity binary.

Intended corpora:
1. wikitext-2 test: the standard, widely published test set. Numbers on this
   corpus are directly comparable to published model benchmarks.
2. A "post-cutoff" corpus: text written after the models were trained, for
   example notes written in Nov 2026. This tests generalisation to new text
   without the risk of training-data contamination.

Usage:
    python -m evalkit.perplexity --models key1,key2|all --corpus FILE \
        [--corpus FILE ...] --ctx 2048 --out DIR [--ngl 99] [--force]

Run with no arguments, or with --selftest, to execute a no-model self-test.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from .models import MODELS, BY_KEY

# Kept for catalog consistency; this module performs no sampling, so it is
# trivially deterministic (no randomness at all).
SEED = 20261119

DEFAULT_BINARY = Path.home() / "Dump" / "Tools" / "llama.cpp" / "build" / "bin" / "llama-perplexity"

# Only these model.extra flags are safe/useful for llama-perplexity.
# --load-mode controls how weights are loaded; its value is kept together with it.
ALLOWED_EXTRA_FLAGS = {"--load-mode"}

_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

# Final line looks like: "Final estimate: PPL = 7.1234 +/- 0.05678"
_FINAL_RE = re.compile(
    rf"Final estimate:\s*PPL\s*=\s*({_FLOAT})\s*(?:\+/-|±|\+|-)\s*({_FLOAT})"
)
# e.g. "perplexity: calculating perplexity over 141 chunks, n_ctx=2048, batch_size=2048, n_seq=1"
_CHUNKS_RE = re.compile(
    r"calculating perplexity over\s+(\d+)\s+chunks,\s*n_ctx\s*=\s*(\d+)"
)
# Token count is optional; try a few common spellings.
# The standard perplexity path in llama.cpp does NOT log the token count (only the strided v2 path prints
# "have N tokens"), so a normal run yields tokens=None and the CLI counts them with llama-tokenize instead.
_TOKEN_RES = (
    re.compile(r"\bhave\s+(\d+)\s+tokens\b"),
    re.compile(r"\bn_tokens\s*[:=]\s*(\d+)"),
    re.compile(r"\btotal\s+tokens?\s*[:=]\s*(\d+)"),
)
_TOKEN_COUNT_RE = re.compile(r"Total number of tokens:\s*(\d+)")


def parse_token_count(text: str | None) -> int | None:
    """Pure: the count from llama-tokenize --show-count output ("Total number of tokens: N"), else None."""
    m = _TOKEN_COUNT_RE.findall(text or "")
    return int(m[-1]) if m else None


def count_tokens(tokenize_bin: Path, model_file: Path, corpus: Path) -> int | None:
    """Corpus token count from llama-tokenize (loads the vocabulary only, so it takes well under a second).
    --ids keeps the output to one line instead of one line per token. None if the tool is missing or fails."""
    if not tokenize_bin.exists():
        return None
    try:
        proc = subprocess.run([str(tokenize_bin), "-m", str(model_file), "-f", str(corpus), "--ids",
                               "--show-count", "--log-disable"], capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    return parse_token_count(proc.stdout) if proc.returncode == 0 else None


def parse_log(text: str) -> dict:
    """Pure parser for llama-perplexity output.

    Extracts:
      ppl: final perplexity, or None
      ppl_err: final +/- error, or None
      chunks: number of chunks, or None
      n_ctx: context length used, or None
      tokens: total tokens if present, or None

    Missing values are None; this never raises on malformed input. If several
    "Final estimate" lines appear, the last one wins.
    """
    out = {
        "ppl": None,
        "ppl_err": None,
        "chunks": None,
        "n_ctx": None,
        "tokens": None,
    }
    if text is None:
        return out
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return out
    if not text:
        return out

    final_matches = _FINAL_RE.findall(text)
    if final_matches:
        try:
            out["ppl"] = float(final_matches[-1][0])
            out["ppl_err"] = float(final_matches[-1][1])
        except (ValueError, IndexError, TypeError):
            pass

    chunk_match = _CHUNKS_RE.search(text)
    if chunk_match:
        try:
            out["chunks"] = int(chunk_match.group(1))
            out["n_ctx"] = int(chunk_match.group(2))
        except (ValueError, IndexError, TypeError):
            pass

    for token_re in _TOKEN_RES:
        token_match = token_re.search(text)
        if token_match:
            try:
                out["tokens"] = int(token_match.group(1))
                break
            except (ValueError, IndexError, TypeError):
                pass

    return out


def scored_tokens_for(chunks: int | None, n_ctx: int | None) -> int | None:
    """llama-perplexity scores the second half of each chunk:
    scored_tokens = chunks * (n_ctx - n_ctx // 2)."""
    if chunks is None or n_ctx is None:
        return None
    try:
        chunks = int(chunks)
        n_ctx = int(n_ctx)
    except (TypeError, ValueError):
        return None
    if chunks <= 0 or n_ctx <= 0:
        return None
    return chunks * (n_ctx - n_ctx // 2)


def bits_per_byte(
    ppl: float | None,
    scored_tokens: int | float | None,
    total_tokens: int | float | None,
    corpus_bytes: int | float | None,
) -> float | None:
    """Convert perplexity to bits per byte of the corpus.

    BPB, not PPL, is the comparable number across models with different
    tokenizers: PPL is measured per token, so it depends on how many tokens a
    tokenizer produces for the same bytes. BPB normalizes the total bits of
    cross-entropy by the number of bytes in the corpus, making it a
    tokenizer-independent language-modelling quality metric.

    Spec formula: bpb = scored_tokens * ln(ppl) / (ln 2 * corpus_bytes *
    scored_tokens / total_tokens), computed when total_tokens is known, else
    None. Note that scored_tokens cancels, so this equals total_tokens *
    ln(ppl) / (ln 2 * corpus_bytes); we still validate scored_tokens when it
    is supplied.
    """
    if ppl is None or total_tokens is None or corpus_bytes is None:
        return None

    try:
        ppl = float(ppl)
        total_tokens = float(total_tokens)
        corpus_bytes = float(corpus_bytes)
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(ppl) and math.isfinite(total_tokens) and math.isfinite(corpus_bytes)):
        return None
    if ppl <= 0.0 or total_tokens <= 0.0 or corpus_bytes <= 0.0:
        return None

    if scored_tokens is not None:
        try:
            scored_tokens = float(scored_tokens)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(scored_tokens) or scored_tokens <= 0.0:
            return None

        # Literal spec form (scored_tokens present).
        denom = math.log(2.0) * corpus_bytes * scored_tokens / total_tokens
        if denom == 0.0 or not math.isfinite(denom):
            return None
        result = (scored_tokens * math.log(ppl)) / denom
    else:
        # Equivalent form (scored_tokens cancels) when it is not available.
        denom = math.log(2.0) * corpus_bytes
        if denom == 0.0 or not math.isfinite(denom):
            return None
        result = (total_tokens * math.log(ppl)) / denom

    if not math.isfinite(result):
        return None
    return result


def filter_extra_args(extra: list[str]) -> list[str]:
    """Keep only allowlisted flags from model.extra, preserving their values.

    A valueless `--load-mode` at the end of the list is dropped rather than
    forwarded (it would be invalid on its own).
    """
    if not extra:
        return []
    out: list[str] = []
    i = 0
    while i < len(extra):
        arg = extra[i]
        if arg in ALLOWED_EXTRA_FLAGS:
            if i + 1 < len(extra):
                out.append(arg)
                out.append(extra[i + 1])
                i += 2
                continue
            # valueless: skip it
        elif arg.startswith("--load-mode="):
            out.append(arg)
        i += 1
    return out


def _server_pids() -> list[str]:
    """Return PIDs of a running llama-server, or [] if none / pgrep unavailable.

    pgrep exits non-zero both when nothing matches and on error; both mean
    "treat as not running" here so we never crash the run.
    """
    try:
        proc = subprocess.run(
            ["pgrep", "-x", "llama-server"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    return [p for p in proc.stdout.split() if p]


def _fmt_float(x: float | None, nd: int = 4) -> str:
    if x is None:
        return "-"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(x):
        return str(x)
    return f"{x:.{nd}f}"


def _fmt_int(x: int | float | None) -> str:
    if x is None:
        return "-"
    try:
        return str(int(x))
    except (TypeError, ValueError, OverflowError):
        return str(x)


def _record_sort_key(record: dict):
    # Sort by bpb (None last), then ppl (None last), then stable identity.
    bpb = record.get("bpb")
    ppl = record.get("ppl")
    return (
        bpb is None,
        bpb if bpb is not None else 0.0,
        ppl is None,
        ppl if ppl is not None else 0.0,
        str(record.get("model", "")),
        str(record.get("corpus", "")),
    )


def _select_models(spec: str) -> list:
    if spec.strip().lower() == "all":
        return [m for m in MODELS if m.available]

    seen = set()
    models = []
    for key in (k.strip() for k in spec.split(",") if k.strip()):
        if key not in BY_KEY:
            raise SystemExit(f"unknown model key: {key!r}")
        if key in seen:
            continue
        seen.add(key)
        models.append(BY_KEY[key])

    if not models:
        raise SystemExit("no model keys given")
    return models


def _write_markdown(records: list[dict], path: Path) -> None:
    rows = sorted(records, key=_record_sort_key)
    lines = [
        "# Perplexity results",
        "",
        "Sorted by bits-per-byte, then perplexity. Lower is better.",
        "",
        "| model | corpus | ppl | ppl_err | bpb | chunks | n_ctx | scored_tokens | seconds | exit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r.get("model", "")),
                    str(r.get("corpus", "")),
                    _fmt_float(r.get("ppl")),
                    _fmt_float(r.get("ppl_err"), 5),
                    _fmt_float(r.get("bpb"), 5),
                    _fmt_int(r.get("chunks")),
                    _fmt_int(r.get("n_ctx")),
                    _fmt_int(r.get("scored_tokens")),
                    _fmt_float(r.get("seconds"), 2),
                    _fmt_int(r.get("exit_code")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_selftest() -> None:
    # 1) Complete log: final estimate + chunks + tokens.
    complete_log = """
llama_model_loader: loaded weights
perplexity: calculating perplexity over 141 chunks, n_ctx=2048, batch_size=2048, n_seq=1
n_tokens = 288555
Final estimate: PPL = 7.1234 +/- 0.05678
"""
    parsed = parse_log(complete_log)
    assert parsed["ppl"] is not None and math.isclose(parsed["ppl"], 7.1234, rel_tol=0.0, abs_tol=1e-12)
    assert parsed["ppl_err"] is not None and math.isclose(parsed["ppl_err"], 0.05678, rel_tol=0.0, abs_tol=1e-12)
    assert parsed["chunks"] == 141
    assert parsed["n_ctx"] == 2048
    assert parsed["tokens"] == 288555

    # 1b) llama.cpp's own spellings: the v2 "have N tokens" line, and llama-tokenize --show-count output.
    assert parse_log("perplexity_v2: have 4096 tokens. Calculation chunk = 1024\n")["tokens"] == 4096
    assert parse_log("print_info: max token length = 256\n")["tokens"] is None
    assert parse_token_count("[151643, 785, 3974]\nTotal number of tokens: 3\n") == 3
    assert parse_token_count("error: could not load model") is None
    assert parse_token_count(None) is None

    # 2) Truncated log: chunks line present, no Final estimate line.
    truncated_log = """
llama_model_loader: loaded weights
perplexity: calculating perplexity over 141 chunks, n_ctx=2048, batch_size=2048, n_seq=1
"""
    parsed = parse_log(truncated_log)
    assert parsed["ppl"] is None
    assert parsed["ppl_err"] is None
    assert parsed["chunks"] == 141
    assert parsed["n_ctx"] == 2048
    assert parsed["tokens"] is None

    # Edge: empty / non-string input never crashes.
    assert parse_log("") == {"ppl": None, "ppl_err": None, "chunks": None, "n_ctx": None, "tokens": None}
    assert parse_log(None) == {"ppl": None, "ppl_err": None, "chunks": None, "n_ctx": None, "tokens": None}

    # Edge: last final estimate wins.
    multi = "Final estimate: PPL = 1.0000 +/- 0.00001\nFinal estimate: PPL = 2.5000 +/- 0.00002\n"
    parsed = parse_log(multi)
    assert parsed["ppl"] is not None and math.isclose(parsed["ppl"], 2.5, rel_tol=0.0, abs_tol=1e-12)
    assert parsed["ppl_err"] is not None and math.isclose(parsed["ppl_err"], 0.00002, rel_tol=0.0, abs_tol=1e-12)

    # Edge: final estimate without a chunks line.
    parsed = parse_log("Final estimate: PPL = 3.2500 +/- 0.01000\n")
    assert parsed["ppl"] is not None and math.isclose(parsed["ppl"], 3.25, rel_tol=0.0, abs_tol=1e-12)
    assert parsed["chunks"] is None
    assert parsed["n_ctx"] is None

    # 3) bits_per_byte on known numbers.
    # ppl=2, total_tokens=200, corpus_bytes=1000 -> 0.2 bits/byte.
    bpb = bits_per_byte(2.0, 100, 200, 1000)
    assert bpb is not None
    assert math.isclose(bpb, 0.2, rel_tol=0.0, abs_tol=1e-12)

    # Missing total_tokens -> None (the "else None" rule).
    assert bits_per_byte(2.0, 100, None, 1000) is None
    assert bits_per_byte(None, 100, 200, 1000) is None
    assert bits_per_byte(2.0, 100, 200, None) is None

    # Missing scored_tokens but known total_tokens still computes (cancellation).
    bpb = bits_per_byte(2.0, None, 200, 1000)
    assert bpb is not None
    assert math.isclose(bpb, 0.2, rel_tol=0.0, abs_tol=1e-12)

    # Invalid / non-finite inputs -> None.
    assert bits_per_byte(0.0, 100, 200, 1000) is None
    assert bits_per_byte(-1.0, 100, 200, 1000) is None
    assert bits_per_byte(2.0, 0, 200, 1000) is None
    assert bits_per_byte(2.0, 100, 0, 1000) is None
    assert bits_per_byte(2.0, 100, 200, 0) is None
    assert bits_per_byte(float("nan"), 100, 200, 1000) is None
    assert bits_per_byte(float("inf"), 100, 200, 1000) is None

    # scored_tokens helper (second half of each chunk).
    assert scored_tokens_for(141, 2048) == 141 * 1024
    assert scored_tokens_for(1, 2049) == 1025  # odd n_ctx rounds the half up
    assert scored_tokens_for(None, 2048) is None
    assert scored_tokens_for(141, None) is None
    assert scored_tokens_for(0, 2048) is None
    assert scored_tokens_for(141, 0) is None

    # 4) Allowlist filter.
    extra = ["--load-mode", "none", "-ub", "1024", "-b", "2048"]
    assert filter_extra_args(extra) == ["--load-mode", "none"]
    assert filter_extra_args([]) == []
    assert filter_extra_args(["-fa", "on"]) == []
    assert filter_extra_args(["--load-mode=none"]) == ["--load-mode=none"]
    assert filter_extra_args(["--load-mode"]) == []  # valueless dropped

    print("SELFTEST OK")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Measure perplexity and bits-per-byte for evalkit models using llama-perplexity."
    )
    p.add_argument("--models", default="all", help="Comma-separated model keys, or 'all'.")
    p.add_argument(
        "--corpus",
        action="append",
        default=None,
        help="Path to a text corpus file. May be repeated.",
    )
    p.add_argument("--ctx", type=int, default=2048, help="Context length for llama-perplexity.")
    p.add_argument("--out", default=None, help="Output directory for logs and results.")
    p.add_argument("--ngl", type=int, default=99, help="Number of layers to offload to GPU.")
    p.add_argument("--force", action="store_true", help="Run even if llama-server is already running.")
    p.add_argument(
        "--binary",
        default=str(DEFAULT_BINARY),
        help="Path to the llama-perplexity binary.",
    )
    p.add_argument("--selftest", action="store_true", help="Run the no-model self-test and exit.")
    return p


def _main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        _run_selftest()
        return 0

    if args.corpus is None:
        parser.error("at least one --corpus FILE is required (or run with no args for selftest)")
    if args.out is None:
        parser.error("--out DIR is required")
    if args.ctx <= 0:
        parser.error("--ctx must be a positive integer")

    binary = Path(args.binary).expanduser()
    if not binary.exists():
        print(f"llama-perplexity binary not found: {binary}", file=sys.stderr)
        return 1

    pids = _server_pids()
    if pids and not args.force:
        print(
            "llama-server is already running (PID(s): "
            + ", ".join(pids)
            + "). Stop it before measuring perplexity, or pass --force to share the GPU.",
            file=sys.stderr,
        )
        return 1
    if pids and args.force:
        print(
            "warning: llama-server is running (PID(s): "
            + ", ".join(pids)
            + "); continuing because --force was given.",
            file=sys.stderr,
        )

    try:
        models = _select_models(args.models)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 1

    corpora = [Path(c) for c in args.corpus]
    for corpus in corpora:
        if not corpus.exists():
            print(f"corpus file not found: {corpus}", file=sys.stderr)
            return 1
        if not corpus.is_file():
            print(f"corpus path is not a file: {corpus}", file=sys.stderr)
            return 1

    try:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"cannot create output directory {args.out}: {exc}", file=sys.stderr)
        return 1

    records: list[dict] = []

    for model in models:
        if not model.file.exists():
            print(f"model file not found for {model.key}: {model.file}", file=sys.stderr)
            return 1

        for corpus in corpora:
            corpus_bytes = corpus.stat().st_size
            log_path = out_dir / f"{model.key}__{corpus.stem}.log"
            cmd = [
                str(binary),
                "-m",
                str(model.file),
                "-f",
                str(corpus),
                "-c",
                str(args.ctx),
                "-ngl",
                str(args.ngl),
            ] + filter_extra_args(model.extra)

            print(f"Running {model.key} on {corpus.name} ...")
            start = time.perf_counter()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            except FileNotFoundError:
                print(f"failed to execute binary: {binary}", file=sys.stderr)
                return 1
            except Exception as exc:
                print(f"failed to run llama-perplexity: {exc}", file=sys.stderr)
                return 1
            seconds = time.perf_counter() - start

            log_text = proc.stdout or ""
            if proc.stderr:
                if log_text and not log_text.endswith("\n"):
                    log_text += "\n"
                log_text += proc.stderr
            log_path.write_text(log_text, encoding="utf-8")

            parsed = parse_log(log_text)
            scored = scored_tokens_for(parsed["chunks"], parsed["n_ctx"])
            tokens = parsed["tokens"]
            if tokens is None:
                tokens = count_tokens(binary.with_name("llama-tokenize"), model.file, corpus)
            bpb = bits_per_byte(parsed["ppl"], scored, tokens, corpus_bytes)

            records.append(
                {
                    "model": model.key,
                    "label": model.label,
                    "corpus": str(corpus),
                    "ppl": parsed["ppl"],
                    "ppl_err": parsed["ppl_err"],
                    "chunks": parsed["chunks"],
                    "n_ctx": parsed["n_ctx"],
                    "scored_tokens": scored,
                    "tokens": tokens,
                    "bpb": bpb,
                    "seconds": seconds,
                    "exit_code": proc.returncode,
                }
            )

    (out_dir / "perplexity.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    _write_markdown(records, out_dir / "perplexity.md")

    print(f"Wrote {out_dir / 'perplexity.json'} and {out_dir / 'perplexity.md'}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 1 or "--selftest" in sys.argv:
        _run_selftest()
    else:
        raise SystemExit(_main())
