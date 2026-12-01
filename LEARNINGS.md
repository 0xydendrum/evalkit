# Lessons (eval-lab)
Mistakes found and fixed: symptom, wrong assumption, evidence, root cause, fix, rule. One JSON record per entry in lessons.jsonl.

## Items index widened the report to 11,059 px once folds were opened (el-2026-11-25-1)
- **Symptom:** Probe with every <details> open: scrollWidth 11059 at 1440 px and 10912 on a phone.
- **Wrong assumption:** That the overflow-wrap on <pre> covered the index; and that the layout test was running.
- **Evidence:** headless Chromium probe on run 20261122-1939-quick with items.jsonl rebuilt from its logs (kind: browser measurement)
- **Root cause:** Long unbroken strings in <p>/<li>/<code> overflowed their boxes; the layout test was skipped on Linux (looked only for /usr/bin/google-chrome, and Chromium's sandbox fails under Ubuntu's userns restriction).
- **Fix:** #items { overflow-wrap: anywhere }; test finds Playwright Chromium, passes --no-sandbox, opens every fold and adds 3000-char unbroken item text.
- **Rule:** Measure layout with folds open and with real data; treat a skipped layout test as a missing check.
- **Verification:** test passes with the fix, fails at 29683 px without it.

## The printed follow-up command '--status --run DIR' ignored --run (el-2026-11-25-2)
- **Symptom:** After --detach, the suggested status command would have shown the newest run, not the one named.
- **Wrong assumption:** That the unit checks covered the commands the CLI tells users to type.
- **Evidence:** live detached run 20261125-2103-1 (kind: live run)
- **Root cause:** --status used only its own optional argument; --run was added later for --skip/--finish.
- **Fix:** find_run(a.status or a.run).
- **Rule:** In a live test, run every command the tool prints as advice.
- **Verification:** --status --run runs/20261122-1939-quick shows that run.

## Bootstrap test data made every cluster identical, so the interval had zero width (el-2026-11-30-1)
- **Symptom:** Acceptance check asserted lo < hi for a paired cluster bootstrap; the worker (Qwen3.8 Flash Next) could not pass it and raised a BLOCKER.
- **Wrong assumption:** That clusters s{i % 5} over 60 items with outcomes i % 2 and i % 3 differ from each other.
- **Evidence:** round3 check output (0.1667, 0.1667, 0.1667); 5 and 6 are coprime, so each residue class mod 5 holds the same mix of residues mod 6 (kind: test)
- **Root cause:** Synthetic data built from residues that line up: every resample had the same mean difference.
- **Fix:** Clusters s{i % 7} (uneven mixes); later the summarize case used 8 sources with effects spread evenly.
- **Rule:** Check synthetic test data for degeneracy (per-cluster means) before blaming the code; a worker's BLOCKER on a check is worth reading.
- **Verification:** check passes with lo < obs < hi on the new data

## Expected 'resolved' with 4 sources whose effects pointed opposite ways (el-2026-11-30-2)
- **Symptom:** McNemar p = 3e-6 but the paired cluster bootstrap CI was -0.20 to +1.00, so the pair read unresolved and the check failed.
- **Wrong assumption:** That a significant item-level test implies a cluster-level interval that excludes 0.
- **Evidence:** two sources favoured A by 1.0, two favoured B by 0.2 (kind: test)
- **Root cause:** With few heterogeneous clusters the cluster bootstrap is honestly wide; the verdict rule needs both Holm p < 0.05 and a CI excluding 0 on purpose.
- **Fix:** Kept the rule (items inside a source are correlated); test data spread the effect over 8 sources, plus a deliberately unresolved pair.
- **Rule:** A model-vs-model claim needs the cluster-level interval, not only McNemar; few sources means wide intervals, so report 'unresolved' rather than a winner.
- **Verification:** tests/test_stats.py

## Piping pytest into tail hid a failing suite and a broken test got committed (el-2026-11-30-3)
- **Symptom:** 'pytest -q tests/ | tail -1 && git commit' committed tests/test_compare.py with an IndentationError (1 error).
- **Wrong assumption:** That the && chain stops on test failure.
- **Evidence:** commit 160c087 then pytest showed '1 error'; amended to 2cdc8f2 (kind: test)
- **Root cause:** A pipeline's exit status is tail's, not pytest's.
- **Fix:** Run pytest to a file, check rc, then commit.
- **Rule:** Never gate a commit on a piped command; check the test command's own exit code (or set -o pipefail).
- **Verification:** rc=0 printed before every later commit

## My strict-bbh spec turned formatting into wrong answers (el-2026-12-01-1)
- **Symptom:** The fixed bbh scorer failed 'ANSWER: 5.', '**ANSWER:** 5', 'ANSWER: **5**', quoted answers and dyck ')]}' vs ') ] }'.
- **Wrong assumption:** That 'no punctuation stripping' only removes false positives; it also creates false negatives.
- **Evidence:** scorer-fix agent's judgement note (trailing period); Claude Fable 5.2 review reproduced 9 forms strict=I vs upstream=C (kind: test)
- **Root cause:** The original bug was punctuation stripping that erased dyck keys; the spec over-corrected to byte equality.
- **Fix:** strict_equal strips wrapping * _ ` quotes $ and one trailing . or ,; dyck compares with whitespace removed.
- **Rule:** A scorer fix must be audited for false negatives too: send the correct answer in the formats real models use, not only the bare key.
- **Verification:** tests/test_review_fixes.py, tests/test_scorer_fixes.py

## A dead server would hang a run forever (no retry cap) (el-2026-12-01-2)
- **Symptom:** Review: a 1-sample eval against a refused port had not returned after 95 s; an SSH tunnel to a rented pod dropped once mid-session.
- **Wrong assumption:** That Inspect gives up on a dead server by itself.
- **Evidence:** inspect_ai/model/_model.py: 'we rely on timeout and/or max_retries for termination' (kind: code + repro)
- **Root cause:** execute() passed neither max_retries nor (below 5 slots) a timeout.
- **Fix:** inspect_eval(..., max_retries=8); lium/tunnel.sh reconnects the tunnel within ~5 s.
- **Rule:** Every remote call in a long run needs a bound (retries or timeout), and the run must move on with an error row.
- **Verification:** code review; live remote run kept going through the tunnel

## lium port-forward reaches only the pod's exposed ports (el-2026-12-01-3)
- **Symptom:** 'Port 8000 is not exposed on pod' (exposed: 22, 40000-40009).
- **Wrong assumption:** That port-forward tunnels to any internal port (the ai-evals notes implied it).
- **Evidence:** lium 0.46.19 error message (kind: live)
- **Root cause:** port-forward maps exposed ports only; the servers listened on 127.0.0.1:8000/8001.
- **Fix:** plain ssh -L through the pod's SSH port (lium describe), kept alive by lium/tunnel.sh.
- **Rule:** For pod servers bound to localhost use an SSH tunnel; keep them off public ports.
- **Verification:** both pod servers reached through 18201/18202, probes ok

## A RAM-heavy delegate left memguard waiting forever (el-2026-12-01-4)
- **Symptom:** spillsafe: waiting for memory: need 1.0 GiB, RAM free 6.7 GiB, reserve 6.0 (Strata held a 44 GB expert cache).
- **Wrong assumption:** That a remote-only run needs no local memory check.
- **Evidence:** run.log of 20261201-1326-full (kind: live)
- **Root cause:** memguard's reserve applies to every run; the delegate had most of the RAM.
- **Fix:** stopped the delegate once its build work was done; EVALKIT_MEMGUARD_RAM=1 for P40-only runs.
- **Rule:** Before a long run, free what delegates hold or size memguard's budget to the job; check the log for 'waiting for memory'.
- **Verification:** run started within a minute of stopping Strata

## The report spec broke at loop 6 and only the release gate caught it (el-2026-12-01-5)
- **Symptom:** evalkit/specs/test_report.py failed at collection: the overall pairwise entry gained p_holm/ci/needed/resolved.
- **Wrong assumption:** That 'pytest tests/' was the whole gate; the baseline run at the start also ran evalkit/specs/test_report.py.
- **Evidence:** release-time run of 'pytest tests/ evalkit/specs/test_report.py' (kind: test)
- **Root cause:** Every loop after the baseline ran only tests/; the spec pinned the exact pre-2.4 dict.
- **Fix:** Spec checks the old keys' values and that the new keys exist.
- **Rule:** Run the same gate command every loop that the baseline used; write it down once and reuse it.
- **Verification:** 136 passed with the spec included
