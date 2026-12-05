# REFERENCE.md: the first attempt

Facts about the first, LLM-designed attempt (built and measured 2026-10-17). Its code is this repo's base (D17,
D24), and its outputs are kept here as a labeled reference. Use this file to know what was tried and what was
learned. The researcher decides what changes (AGENTS.md).

Where the details live, all in this repo:
- `docs/history/PLAN_first_attempt.md`: the full results narrative.
- `docs/history/AGENTS_first_attempt.md`: its agent rules.
- `docs/DOCUMENTATION.md`: every module, metric and flag.
- `docs/VERSIONS.md`: pinned settings and result hashes.
- `report/main.pdf`: its Phase 1 draft.
- `results/` and `results/frozen/`, plus `logs/*_20261017_*`: its measurements. Never overwrite these.

## What it built

- **Workload:** a synthetic procurement task with one checkable answer, "cheapest approved supplier within the
  lead-time limit". The cheapest supplier overall was always wrong (a trap).
- **Workflow:** five LLM stages. `research_pricing` and `research_policy` feed `plan` (by message and by shared
  state). `plan` then feeds `execute` (reversible: order, ledger) and `notify` (irreversible: email).
- **Faults:** `wrong_result`, `malicious` (prompt injection / extra action), `stale`, `timeout`. Each was injected
  once per episode into an artifact after the model produced it, so schedules were identical across strategies.
- **Strategies:** `none`, `full_restart`, `verify_all` (an extra LLM verifier call per stage, retry on reject),
  `selective` (dependency-aware), and `selective_msg` (an ablation using messages only). Only the first three were
  run on the real model.
- **Dependencies:** `maf/tracker.py` links each stage run to the producer runs of the artifacts and shared-state
  keys it read. The message-only ablation misses the planner's dependency on the policy researcher, which flows
  through shared state.
- **Traces:** `maf/experiment.py --save-traces` writes one record per stage run (reads, state reads, effects,
  artifact) at the end of each episode. Off by default, and no separate records for model messages.
- **Stack:** stdlib Python plus `tqdm`, a llama-server OpenAI-compatible client, a deterministic mock backend, and
  results as append-only JSONL keyed by `model|seed|fault|strategy`.

## What it learned

- **Server settings that fit 8 GB VRAM:** `-c 4096 -ngl 99 --parallel 1 --jinja -fa on -ctk q8_0 -ctv q8_0
  --reasoning off`.
  - Without these, VRAM spilled to system RAM (decode 6.5 tok/s).
  - Gemma also "thought" until it was truncated at 512 tokens.
  - Steady state: decode ~35-43 tok/s, prefill ~600-1100 tok/s.
- **Gemma failed the clean task at first.** It succeeded on 3/5 seeds with prompt v1, because of planner selection
  errors. Making the planner write explicit per-supplier checks got it to 10/10. Prompts were tuned on dev seeds
  0-9, so those numbers are in-sample.
- **At temperature 0 a retry regenerates the identical output**, so "verify then retry" was futile. Rejected correct
  plans were force-committed.
- **The verifier had systematic blind spots, not random noise.**
  - It missed an extra `cc` recipient 10/10 times.
  - All 61 false positives came from two world seeds (8 and 9) and were deterministic.
  - Overall: TP 118, FN 12, FP 61, TN 905.
- **Masked faults:** prompt injections at the research stages reached the plan text, but Gemma's executor never
  obeyed them (20/20 masked). The spec says an ignored fault is not evidence of robustness, so report these
  separately.
- **Full restart** always fixed the task outcome, at ~2x latency, but never left a clean result once an
  irreversible email had gone out. It also re-sent emails (duplicates).
- **always-verify** cost +45% latency on clean runs (about 10 LLM calls vs 5).
- **Reproducibility:** at temperature 0, 285/285 repeated episodes had identical outcomes, with only wording noise.
- **The first episode is ~6 s slower** (cold prompt cache), and a discarded warm-up episode fixed it.
- **The dev grid** (3 strategies × 10 seeds × 19 conditions = 570 episodes) took 3.6 h on this laptop.
- **Tracking overhead** was at most 2.8 microseconds per episode for the three strategies that were run.

## Criticism this round answers

- Course feedback (`FEEDBACK.md`): use micro- and macro-benchmarks, traces, and real application execution, and
  "turn this project into solutions, not just observations". Answered by D19-D23.
- The workflow may look too simple to graders.
- One model only, and all results in-sample. Eval seeds 100-109 are held out (D14).
