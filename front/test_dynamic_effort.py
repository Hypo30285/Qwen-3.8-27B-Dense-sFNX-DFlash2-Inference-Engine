import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(ROOT / "bench"))

from front.server import (
    ChatTemplate,
    Service,
    check_config,
    classify_reasoning_effort,
    clean_shared_defaults,
    read_config,
    sampling_defaults_from_config,
)
from front.test_server import ByteTokenizer, CTX, MockEngine
import accuracy_harness


class ClassifyReasoningEffortTests(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(
            classify_reasoning_effort([{"role": "user", "content": "What is 2 + 2?"}], 24576),
            ("low", 4096),
        )
        self.assertEqual(
            classify_reasoning_effort(
                [{"role": "user", "content": "Explain the trade-offs between hash tables and balanced binary search trees in production backend systems across cache locality, resizing latency, and ordering."}],
                24576,
            ),
            ("medium", 16384),
        )
        self.assertEqual(
            classify_reasoning_effort(
                [{"role": "user", "content": "### Question:\nFind the minimum modulo 10^9 + 7 with constraints N <= 10^5."}],
                24576,
            ),
            ("high", 24576),
        )
        long_code = "def solve(arr):\n" + ("    x = 1\n" * 100)
        self.assertEqual(
            classify_reasoning_effort([{"role": "user", "content": long_code}], 24576),
            ("high", 24576),
        )


class DynamicEffortRoutingTests(unittest.TestCase):
    def _svc(self, effort="auto", budget=24576, shared=None):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate(ROOT / "front/chat_template.jinja"))
        svc.config_effort = effort
        svc.reasoning_budget_tokens = budget
        svc.shared = dict(shared or {})
        return svc

    def test_config_auto_routes_and_preserves_overrides(self):
        svc = self._svc("auto", 24576)

        low_req = svc.with_shared({"messages": [{"role": "user", "content": "Hi"}]}, "openai")
        self.assertEqual(low_req["reasoning_effort"], "low")
        self.assertEqual(low_req["reasoning_budget_tokens"], 4096)

        high_req = svc.with_shared(
            {"messages": [{"role": "user", "content": "Prove the theorem and put the answer in \\boxed{}."}]},
            "openai",
        )
        self.assertEqual(high_req["reasoning_effort"], "high")
        self.assertEqual(high_req["reasoning_budget_tokens"], 24576)

        explicit = svc.with_shared(
            {
                "messages": [{"role": "user", "content": "Prove the theorem"}],
                "reasoning_effort": "low",
                "reasoning_budget_tokens": 1024,
            },
            "openai",
        )
        self.assertEqual(explicit["reasoning_effort"], "low")
        self.assertEqual(explicit["reasoning_budget_tokens"], 1024)

    def test_request_auto_with_no_config_effort(self):
        svc = self._svc(effort=None, budget=24576)
        req = svc.with_shared(
            {"messages": [{"role": "user", "content": "Fix the bug in traceback below."}], "reasoning_effort": "auto"},
            "openai",
        )
        self.assertEqual(req["reasoning_effort"], "high")
        self.assertEqual(req["reasoning_budget_tokens"], 24576)

        ant = svc.with_shared(
            {"messages": [{"role": "user", "content": "Ping"}], "output_config": {"effort": "auto"}},
            "anthropic",
        )
        self.assertEqual(ant["output_config"], {"effort": "low"})
        self.assertEqual(ant["reasoning_budget_tokens"], 4096)

    def test_serve_config_and_shared_validation(self):
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "auto"}), {"reasoning_effort": "auto"})
        cfg_path = ROOT / "serve/sfnx-27b-dflash2-z420.json"
        cfg = read_config(cfg_path)
        self.assertEqual(cfg.get("reasoning_effort"), "auto")
        self.assertEqual(cfg.get("reasoning_budget_tokens"), 24576)
        defaults = sampling_defaults_from_config(cfg)
        self.assertEqual(defaults.get("think_temperature"), 0.9)
        self.assertEqual(defaults.get("temperature"), 0.6)
        check_config(cfg_path)


class AccuracyHarnessTests(unittest.TestCase):
    def test_verified_code_loop_early_exit_and_repair(self):
        calls = []

        def fake_early_pass(base_url, messages, model, seed=42, **kwargs):
            calls.append(seed)
            return {"content": "ok1", "completion_tokens": 10, "tg_tps": 60.0, "wall_s": 0.5}

        res1 = accuracy_harness.run_verified_code_loop(
            "http://unused",
            "m",
            [{"role": "user", "content": "q"}],
            lambda c: (True, None),
            lambda prev, meta: [{"role": "user", "content": "repair"}],
            max_retries=2,
            completion_fn=fake_early_pass,
        )
        self.assertTrue(res1["passed"])
        self.assertTrue(res1["pass_at_1"])
        self.assertEqual(res1["attempts_used"], 1)
        self.assertEqual(calls, [42])

        outputs = iter(["bad1", "bad2", "good3"])
        res2 = accuracy_harness.run_verified_code_loop(
            "http://unused",
            "m",
            [{"role": "user", "content": "q"}],
            lambda c: (c == "good3", {"error_code": -2}),
            lambda prev, meta: [{"role": "user", "content": f"fix {prev}"}],
            max_retries=2,
            completion_fn=lambda *a, **kw: {"content": next(outputs), "completion_tokens": 5, "tg_tps": 50.0, "wall_s": 0.2},
        )
        self.assertTrue(res2["passed"])
        self.assertFalse(res2["pass_at_1"])
        self.assertFalse(res2["pass_after_repair_1"])
        self.assertTrue(res2["pass_after_repair_2"])
        self.assertEqual(res2["attempts_used"], 3)


if __name__ == "__main__":
    unittest.main()
