"""Radix prompt-and-result cache (D39-D41) and the reuse audit (D42, D47)."""
import os
import tempfile
import unittest

from maf import oracle
from maf.experiment import episode_key, run_episode
from maf.faults import FAULT_STAGES, FaultSpec
from maf.llm import MockLLM
from maf.radix import RadixCache
from maf.workflow import Config

LLM = MockLLM(obey_prob=1.0)    # copy_error 0: mock output depends only on the prompt, so a hit equals a fresh call
OUTCOME = ["task_success", "clean_success", "wrong_irreversible", "duplicate_irreversible", "unauthorized_final",
           "released_effects", "dropped_effects", "idempotent_skips"]


def run(seed, strategy, kind=None, stage=None, events_path=None):
    fault = FaultSpec(kind, stage) if kind else None
    return run_episode(LLM, "mock", seed, fault, strategy, Config(), events_path=events_path)[0]


class TreeTests(unittest.TestCase):
    def test_match_insert_evict(self):
        c = RadixCache()
        c.insert("abcdef", "T1", "r1")
        c.insert("abcxyz", "T2", "r2")
        c.insert("abc", "T3", "r3")
        self.assertEqual(c.match("abcdef"), (6, ("T1", "r1", 0, 0)))
        self.assertEqual(c.match("abcxy"), (5, None))          # ends inside an edge: shared prefix only
        self.assertEqual(c.match("abc")[1][0], "T3")           # inner node with its own entry
        self.assertEqual(c.match("abq"), (2, None))
        self.assertEqual(c.match(""), (0, None))
        c.evict(["r1"])
        self.assertEqual(c.match("abcdef"), (3, None))         # leaf pruned
        self.assertEqual(c.match("abcxyz")[1][0], "T2")
        c.evict(["r2", "r3"])
        self.assertEqual(c.root.edges, {})


class StrategyTests(unittest.TestCase):
    def test_full_restart_radix_costs_like_selective_and_ends_like_gated_restart(self):
        for seed in (0, 1):
            for kind, stages in FAULT_STAGES.items():
                for stage in stages:
                    r = run(seed, "full_restart_radix", kind, stage)
                    g = run(seed, "full_restart_gated", kind, stage)
                    s = run(seed, "selective_gated", kind, stage)
                    self.assertEqual({k: r[k] for k in OUTCOME}, {k: g[k] for k in OUTCOME}, (seed, kind, stage))
                    self.assertEqual(r["llm_calls"], s["llm_calls"], (seed, kind, stage))
                    self.assertEqual(r["radix_hits"] + r["llm_calls"], g["llm_calls"], (seed, kind, stage))

    def test_faulty_entry_is_evicted(self):
        # a plan fault: research stages hit, plan must be a fresh call even though its prompt is unchanged
        r = run(0, "full_restart_radix", "wrong_result", "plan")
        self.assertEqual(r["radix_hits"], 2)
        self.assertTrue(r["task_success"])

    def test_selective_radix_never_hits(self):
        for kind, stages in FAULT_STAGES.items():
            for stage in stages:
                r = run(0, "selective_radix", kind, stage)
                s = run(0, "selective_gated", kind, stage)
                self.assertEqual(r["radix_hits"], 0)
                self.assertEqual(r["llm_calls"], s["llm_calls"])
                self.assertEqual({k: r[k] for k in OUTCOME}, {k: s[k] for k in OUTCOME})

    def test_clean_run_has_no_hits_and_no_cache_on_other_strategies(self):
        self.assertEqual(run(0, "full_restart_radix")["radix_hits"], 0)
        self.assertEqual(run(0, "full_restart_gated", "wrong_result", "plan")["radix_hits"], 0)


class ReuseAuditTests(unittest.TestCase):
    def test_restart_pairs_and_probe_would_hit(self):
        with tempfile.TemporaryDirectory() as d:
            ev = os.path.join(d, "x.jsonl.events.jsonl")
            run(0, "full_restart_gated", "wrong_result", "plan", events_path=ev)
            run(0, "none", events_path=ev)
            run(0, "none", "probe_rationale", "plan", events_path=ev)
            eps, _ = oracle.load_episodes(ev)
        rows = oracle.reuse_pairs(eps)
        # research_pricing, research_policy and plan rerun with the same prompt; plan is the evicted faulty run
        self.assertTrue(all(r[5] == "full_restart_gated" for r in rows))
        self.assertEqual(sorted((r[1], r[2]) for r in rows),
                         [("plan", False), ("research_policy", True), ("research_pricing", True)])
        self.assertTrue(all(r[3] and r[4] for r in rows))     # the mock is deterministic: outputs identical
        probe = oracle.probe_would_hit(eps)
        self.assertEqual({r[1] for r in probe}, {"execute", "notify"})
        self.assertTrue(all(not r[2] for r in probe))          # the rationale text is in both prompts


if __name__ == "__main__":
    unittest.main()
