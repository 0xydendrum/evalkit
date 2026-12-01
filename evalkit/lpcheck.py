"""Logprob integrity probe (2.4.0), run once per model right after its server is healthy.

The calibration metric reads the answer letter's probability from the server's top-10 logprobs. The ai-evals library
found two ways that silently goes wrong on llama.cpp: probability records missing from the reply (llama.cpp #31451)
and identical requests getting different logprobs under parallel slots (lm-eval-harness #4498, llama.cpp #31206).
So: send N identical multiple-choice requests at the run's own concurrency, score each the way the run does
(run.letter_confidence), and report whether the answers agree, how far the letter confidence spreads, and whether
every generated token came back with a logprob record.
"""
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

QUESTION = ("Answer the following multiple choice question. The entire content of your response should be of the "
            "following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of A,B,C,D.\n\n"
            "Which planet is closest to the Sun?\n\nA) Venus\nB) Earth\nC) Mercury\nD) Mars")
CHOICES = ["Venus", "Earth", "Mercury", "Mars"]
TOLERANCE = 0.02     # max spread of the chosen letter's confidence across identical requests
LP_TOLERANCE = 0.5   # max drift (nats) of an alternative's raw logprob at the answer token; the easy question saturates
LP_FLOOR = -10.0     # the confidence (Fable review 2026-12-01), so raw drift is checked too, above this far tail


def _base(port):
    """A port of a local server, or a base URL such as http://127.0.0.1:18201 (--remote)."""
    return port.rstrip("/") if isinstance(port, str) else f"http://127.0.0.1:{port}"


def _ask(port, max_tokens=16):
    body = {"model": "local", "messages": [{"role": "user", "content": QUESTION}], "max_tokens": max_tokens,
            "temperature": 0, "logprobs": True, "top_logprobs": 10, "cache_prompt": False}
    req = urllib.request.Request(f"{_base(port)}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer local"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _confidence(reply):
    """The run's own scoring path: wrap the JSON reply as the Inspect objects letter_confidence reads."""
    from .run import letter_confidence
    c = reply["choices"][0]
    content = [NS(token=e["token"], logprob=e["logprob"],
                  top_logprobs=[NS(token=a["token"], logprob=a["logprob"]) for a in e.get("top_logprobs") or []])
               for e in (c.get("logprobs") or {}).get("content") or []]
    return letter_confidence(NS(output=NS(choices=[NS(logprobs=NS(content=content))]), choices=CHOICES))


def probe(port, slots=4, n=8):
    try:
        with ThreadPoolExecutor(max(1, min(slots, n))) as ex:
            replies = list(ex.map(lambda _: _ask(port), range(n)))
    except Exception as e:      # the probe never stops a run; it reports
        return {"ok": False, "why": [f"request failed: {str(e)[:200]}"]}
    try:
        return _judge(replies, n, slots)
    except Exception as e:      # a malformed reply (e.g. no choices) is a finding, not a crash of the run
        return {"ok": False, "why": [f"unreadable reply: {type(e).__name__}: {str(e)[:200]}"]}


def _answer_alts(r):
    """{alternative token: logprob} at the answer letter's position, or {}."""
    text = ""
    for e in (r["choices"][0].get("logprobs") or {}).get("content") or []:
        if e["token"].strip() in "ABCD" and e["token"].strip() and re.search(r"ANSWER:\s*$", text, re.I):
            return {a["token"].strip(): a["logprob"] for a in e.get("top_logprobs") or []}
        text += e["token"]
    return {}


def _judge(replies, n, slots):
    answers, confs, missing = [], [], 0
    for r in replies:
        lp = _confidence(r)
        m = re.search(r"ANSWER:\s*([A-D])", r["choices"][0]["message"].get("content") or "", re.I)
        answers.append(m.group(1).upper() if m else None)
        confs.append(lp["conf"] if lp else None)
        got = len(((r["choices"][0].get("logprobs") or {}).get("content")) or [])
        want = (r.get("usage") or {}).get("completion_tokens")
        if want is not None and got < want:
            missing += want - got
    have = [c for c in confs if c is not None]
    alts = [_answer_alts(r) for r in replies]
    common = set.intersection(*(set(a) for a in alts)) if alts and all(alts) else set()
    drift = max((max(a[t] for a in alts) - min(a[t] for a in alts) for t in common
                 if max(a[t] for a in alts) >= LP_FLOOR), default=None)
    out = {"n": n, "slots": slots, "answers": answers, "agree": len(set(answers)) == 1 and answers[0] is not None,
           "conf_spread": round(max(have) - min(have), 5) if have else None, "missing_records": missing,
           "lp_drift": None if drift is None else round(drift, 4)}
    why = []
    if not have:
        why.append("no letter probability in any reply (logprobs off or not returned)")
    elif len(have) < n:
        why.append(f"{n - len(have)} of {n} replies had no letter probability")
    if not out["agree"]:
        why.append(f"identical requests gave different answers: {answers}")
    if out["conf_spread"] is not None and out["conf_spread"] > TOLERANCE:
        why.append(f"letter confidence spread {out['conf_spread']:.3f} > {TOLERANCE} across identical requests")
    if missing:
        why.append(f"{missing} generated token(s) came back without a logprob record")
    if out["lp_drift"] is not None and out["lp_drift"] > LP_TOLERANCE:
        why.append(f"an answer-token logprob drifted {out['lp_drift']:.2f} nats across identical requests")
    out["ok"], out["why"] = not why, why
    return out


def line(res):
    """One status line for the run log."""
    if res.get("ok"):
        return (f"  logprob probe: {res['n']} identical requests at {res['slots']} slots agree, "
                f"confidence spread {res['conf_spread']:.3f}, logprob drift {res.get('lp_drift') or 0:.3f} nats, "
                f"records complete")
    return "  WARNING logprob probe: " + "; ".join(res.get("why") or ["failed"])
