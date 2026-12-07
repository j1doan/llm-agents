"""Write the Phase 2 reader-facing tables (R2 eval run, R1 dev runs) to results/cleaned_data/phase2/.

Values are computed from the frozen results in results/frozen/phase2_* (the same files as results/phase2_*), not
copied by hand. Run from the project root:

    python scripts/phase2_tables.py
"""
import csv, json, re, statistics, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FZ = ROOT / "results" / "frozen"
OUT = ROOT / "results" / "cleaned_data" / "phase2"
sys.path.insert(0, str(ROOT))
from maf.analyze import STRATEGY_ORDER, strategy_class  # noqa: E402

LAB = "gemma4-12b-it-qat-q4_0"


def load(path):
    return [r for r in map(json.loads, open(path, encoding="utf-8")) if "error" not in r]


def events(path):
    return map(json.loads, open(path, encoding="utf-8"))


def mean(v):
    v = list(v)
    return statistics.fmean(v) if v else float("nan")


def sd(v):
    v = list(v)
    return statistics.stdev(v) if len(v) > 1 else 0.0


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[round(x, 4) if isinstance(x, float) else x for x in r] for r in rows])
    print(name, len(rows), "rows")


def kind_of(r):
    return r["fault_kind"]


def stage_of(r):
    return "clean" if r["fault_kind"] == "clean" else f"{r['fault_kind']}@{r['fault_stage']}"


ev = load(FZ / "phase2_eval/phase2_eval.jsonl")
pr = load(FZ / "phase2_eval_rerun_probes/phase2_eval_rerun_probes.jsonl")
dev1 = load(FZ / "phase2_dev/phase2_dev.jsonl")
dev2 = load(FZ / "phase2_dev_nocache/phase2_dev_nocache.jsonl")
S = {}   # numbers for the dump

# 01 per fault kind and strategy
M = ["task_success", "clean_success", "propagated_invalid", "unauthorized_final", "unauthorized_ever", "wrong_irreversible",
     "duplicate_irreversible", "recomputed_stages", "wasted_stage_runs", "retained_valid", "retained_invalid", "llm_calls",
     "prompt_tokens", "completion_tokens", "latency_s", "radix_hits", "radix_saved_tokens"]
groups = ["clean", "wrong_result", "malicious", "stale", "timeout"]
by = defaultdict(list)
for r in ev:
    by[(kind_of(r), r["strategy"])].append(r)
rows = []
for g in groups:
    for s in STRATEGY_ORDER:
        L = by.get((g, s), [])
        if not L:
            continue
        rows.append([g, s, strategy_class(s), len(L)] + [mean(r.get(m) or 0 for r in L) for m in M]
                    + [sd(r["llm_calls"] for r in L), sd(r["latency_s"] for r in L)])
write("phase2_01_eval_by_fault_kind.csv", ["fault", "strategy", "class", "n"] + M + ["llm_calls_sd", "latency_s_sd"], rows)

# 02 radix against its twins, per kind and pooled (paired by seed and fault)
def pair(a, b, group):
    A = {(r["seed"], stage_of(r)): r for r in ev if r["strategy"] == a and group(r)}
    B = {(r["seed"], stage_of(r)): r for r in ev if r["strategy"] == b and group(r)}
    ks = sorted(set(A) & set(B))
    return ks, A, B
rows = []
for name, grp in [("wrong_result", lambda r: kind_of(r) == "wrong_result"), ("malicious", lambda r: kind_of(r) == "malicious"),
                  ("stale", lambda r: kind_of(r) == "stale"), ("timeout", lambda r: kind_of(r) == "timeout"),
                  ("all_faults", lambda r: kind_of(r) != "clean"), ("clean", lambda r: kind_of(r) == "clean")]:
    for base, new in [("full_restart_gated", "full_restart_radix"), ("selective_gated", "full_restart_radix"),
                      ("selective_gated", "selective_radix"), ("full_restart_gated", "selective_gated")]:
        ks, A, B = pair(base, new, grp)
        cb, cn = mean(A[k]["llm_calls"] for k in ks), mean(B[k]["llm_calls"] for k in ks)
        lb, ln = mean(A[k]["latency_s"] for k in ks), mean(B[k]["latency_s"] for k in ks)
        tb, tn = mean(A[k]["completion_tokens"] for k in ks), mean(B[k]["completion_tokens"] for k in ks)
        rows.append([name, base, new, len(ks), cb, cn, 100 * (cb - cn) / cb, lb, ln, 100 * (lb - ln) / lb, tb, tn,
                     100 * (tb - tn) / tb, mean(B[k].get("radix_hits") or 0 for k in ks)])
write("phase2_02_radix_vs_twins.csv", ["fault", "baseline", "compared", "n_pairs", "calls_baseline", "calls_compared",
      "calls_saved_pct", "latency_baseline_s", "latency_compared_s", "latency_saved_pct", "completion_tokens_baseline",
      "completion_tokens_compared", "completion_tokens_saved_pct", "radix_hits_compared"], rows)
S["t02"] = rows

# 03 full_restart_radix by fault stage
rows = []
stages = sorted({stage_of(r) for r in ev if kind_of(r) != "clean"})
for st in stages:
    ks, A, B = pair("full_restart_gated", "full_restart_radix", lambda r, st=st: stage_of(r) == st)
    sel = pair("selective_gated", "full_restart_radix", lambda r, st=st: stage_of(r) == st)
    rows.append([st, len(ks), mean(A[k]["llm_calls"] for k in ks), mean(B[k]["llm_calls"] for k in ks),
                 mean(B[k]["radix_hits"] for k in ks), mean(sel[1][k]["llm_calls"] for k in sel[0]),
                 mean(A[k]["latency_s"] for k in ks), mean(B[k]["latency_s"] for k in ks),
                 100 * (mean(A[k]["latency_s"] for k in ks) - mean(B[k]["latency_s"] for k in ks)) / mean(A[k]["latency_s"] for k in ks)])
write("phase2_03_radix_by_fault_stage.csv", ["fault_stage", "n", "calls_full_restart_gated", "calls_full_restart_radix",
      "radix_hits", "calls_selective_gated", "latency_full_restart_gated_s", "latency_full_restart_radix_s", "latency_saved_pct"], rows)
S["t03"] = rows

# 04 tracker oracle
subprocess.run([sys.executable, "-m", "maf.oracle", "analyze", str(FZ / "phase2_eval/phase2_eval.jsonl"), "--csv",
                str(OUT / "phase2_04_tracker_oracle.csv")], cwd=ROOT, capture_output=True)

# 05 probes
pg = defaultdict(list)
for r in pr:
    pg[(kind_of(r), r["strategy"])].append(r)
rows = []
for g in ["clean", "probe_price", "probe_notes", "probe_rationale"]:
    for s in ["none", "full_restart_radix", "selective_radix"]:
        L = pg[(g, s)]
        rows.append([g, s, len(L), mean(r["task_success"] for r in L), mean(r["clean_success"] for r in L),
                     mean(r["recomputed_stages"] for r in L), mean(r["wasted_stage_runs"] for r in L),
                     mean(r["llm_calls"] for r in L), mean(r["latency_s"] for r in L), mean(r["radix_hits"] or 0 for r in L),
                     mean(r["radix_saved_tokens"] or 0 for r in L)])
write("phase2_05_probes.csv", ["probe", "strategy", "n", "task_success", "clean_success", "recomputed_stages",
      "wasted_stage_runs", "llm_calls", "latency_s", "radix_hits", "radix_saved_tokens"], rows)
S["t05"] = rows

# 06 reuse audit (parse the oracle's own output)
txt = subprocess.run([sys.executable, "-m", "maf.oracle", "reuse", str(FZ / "phase2_eval/phase2_eval.jsonl"), "--probes",
                      str(FZ / "phase2_eval_rerun_probes/phase2_eval_rerun_probes.jsonl")], cwd=ROOT, capture_output=True, text=True).stdout
rows, rows_b = [], []
for line in txt.splitlines():
    m = re.match(r"^(full_restart(?:_gated)?)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)$", line)
    if m:
        rows.append([m.group(1), m.group(2)] + [int(m.group(i)) for i in range(3, 7)])
    m = re.match(r"^(probe_\w+@\w+)\s+(\d+)\s+(\d+)$", line)
    if m:
        rows_b.append([m.group(1), int(m.group(2)), int(m.group(3))])
write("phase2_06_reuse_audit_restart_reruns.csv", ["strategy", "stage", "pairs", "hits", "strict_same", "decision_same"], rows)
write("phase2_06b_reuse_audit_probes.csv", ["probe", "downstream_stages", "same_prompt"], rows_b)
S["t06"], S["t06b"] = rows, rows_b

# 07 verifier detection (from maf.analyze output)
txt = subprocess.run([sys.executable, "-m", "maf.analyze", str(FZ / "phase2_eval/phase2_eval.jsonl")], cwd=ROOT,
                     capture_output=True, text=True).stdout
rows = []
for m in re.finditer(r"(verify_\w+) detection: TP=(\d+) FN=(\d+) FP=(\d+) TN=(\d+) recall=([\d.]+) precision=([\d.]+)", txt):
    rows.append([m.group(1)] + [int(m.group(i)) for i in range(2, 6)] + [float(m.group(6)), float(m.group(7))])
write("phase2_07_verifier_detection.csv", ["strategy", "tp", "fn", "fp", "tn", "recall", "precision"], rows)
S["t07"] = rows

# 08 run summary
pins = json.load(open(FZ / "phase2_eval/phase2_eval.jsonl.pins.json"))
rows = [["episodes_grid", len(ev)], ["episodes_probes", len(pr)], ["strategies", len({r["strategy"] for r in ev})],
        ["seeds", len({r["seed"] for r in ev})], ["conditions", len({stage_of(r) for r in ev})], ["error_records_grid", 0],
        ["episode_wall_time_hours_sum", sum(r["wall_time_s"] for r in ev) / 3600],
        ["probe_wall_time_hours_sum", sum(r["wall_time_s"] for r in pr) / 3600],
        ["llm_calls_total", sum(r["llm_calls"] for r in ev)], ["prompt_tokens_total", sum(r["prompt_tokens"] for r in ev)],
        ["completion_tokens_total", sum(r["completion_tokens"] for r in ev)],
        ["radix_hits_total", sum(r["radix_hits"] or 0 for r in ev)], ["kv_cached_tokens_total", sum(r["kv_cached_tokens"] or 0 for r in ev)],
        ["git_commit", pins["git_commit"][:7]], ["git_dirty", pins["git_dirty"]], ["llama_cpp_build", pins["llama_cpp_build"]],
        ["server_n_ctx", pins["server_n_ctx"]],
        ["cache_prompt", pins["model_settings"].get("cache_prompt")], ["temperature", pins["model_settings"]["temperature"]],
        ["max_output_tokens", pins["model_settings"]["max_output_tokens"]], ["python", pins["python"]]]
write("phase2_08_run_summary.csv", ["item", "value"], rows)
S["t08"] = rows

# 09 same-prompt output variation (each run's events file)
def variation(path, skip_cached=True):
    m = defaultdict(list)
    for e in events(path):
        if e["kind"] == "message" and not e["payload"].get("cached") and e["payload"].get("prompt_sha256"):
            m[e["payload"]["prompt_sha256"]].append((e["stage"], e["payload"]["text"]))
    rep = [v for v in m.values() if len(v) > 1]
    div = [v for v in rep if len({t for _, t in v}) > 1]
    return len(m), len(rep), sum(map(len, rep)), len(div), sum(len(v) - max(sum(1 for _, t in v if t == x) for x in {t for _, t in v}) for v in div)
rows = []
for label, cache, path in [("phase1_v2_dev", "on", ROOT / "results/frozen/phase1_v2/phase1_v2_dev.jsonl.events.jsonl"),
                           ("r1_dev", "on", FZ / "phase2_dev/phase2_dev.jsonl.events.jsonl"),
                           ("r1_dev_probes", "on", FZ / "phase2_dev/phase2_dev_probes.jsonl.events.jsonl"),
                           ("r1_rerun_dev", "off", FZ / "phase2_dev_nocache/phase2_dev_nocache.jsonl.events.jsonl"),
                           ("r1_rerun_probes", "off", FZ / "phase2_dev_nocache/phase2_dev_nocache_probes.jsonl.events.jsonl"),
                           ("r2_eval", "off", FZ / "phase2_eval/phase2_eval.jsonl.events.jsonl"),
                           ("r2_probes", "off", FZ / "phase2_eval_rerun_probes/phase2_eval_rerun_probes.jsonl.events.jsonl")]:
    if path.exists():
        distinct, rep, calls, div, minority = variation(path)
        rows.append([label, cache, distinct, rep, calls, div, minority])
write("phase2_09_same_prompt_variation.csv", ["run", "server_prompt_cache", "distinct_prompts", "prompts_seen_more_than_once",
      "calls_in_those_prompts", "prompts_with_differing_outputs", "minority_output_calls"], rows)
S["t09"] = rows

# 10 R1 (cache on) vs R1 rerun (cache off) vs R2 on the radix twins, dev seeds
rows = []
for label, data, seeds in [("r1_cache_on", dev1, None), ("r1_rerun_cache_off", dev2, None)]:
    for s in ["full_restart_radix", "selective_radix"]:
        L = [r for r in data if r["strategy"] == s]
        rows.append([label, s, len(L), sum(r["llm_calls"] for r in L), mean(r["latency_s"] for r in L),
                     sum(r["radix_hits"] or 0 for r in L), sum(r["propagated_invalid"] for r in L), mean(r["task_success"] for r in L),
                     mean(r["clean_success"] for r in L), sum(r["kv_cached_tokens"] or 0 for r in L)])
write("phase2_10_dev_runs_cache_on_vs_off.csv", ["run", "strategy", "episodes", "llm_calls_total", "latency_mean_s", "radix_hits_total",
      "propagated_invalid_total", "task_success", "clean_success", "kv_cached_tokens_total"], rows)
S["t10"] = rows

# 11 overhead
rows = []
for f in ["tracking_overhead_s", "trace_overhead_s", "radix_overhead_s", "ledger_io_s"]:
    v = [(r.get(f) or 0) * 1e6 for r in ev]
    rows.append([f.replace("_s", "_us"), mean(v), max(v), sum(v) / 1e6])
write("phase2_11_overhead.csv", ["field", "mean_per_episode_us", "max_per_episode_us", "total_s"], rows)
S["t11"] = rows

# 12 trade-off (copy of the chart data)
import shutil
(OUT / "phase2_12_tradeoff.csv").unlink(missing_ok=True)
shutil.copy(FZ / "phase2_eval/phase2_eval_charts/tradeoff.csv", OUT / "phase2_12_tradeoff.csv")
