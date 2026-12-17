"""Arithmetic fixtures only. None of these times are GPU measurements."""

import json
import subprocess
import sys
import unittest

import budget


def fixture():
    run = dict(process_ms=899_000, non_sampling_ms=86_692, startup_ms=2_000,
               first_weights_ms=5_000, reload_ms=0, layers_ms=800_000,
               attention_ms=400_000)
    return dict(source="unit test only", matched_to_2750=True, error_basis="boundary test",
                error_ms=1_000, rows=23525, mode="bf16-wmma", tile=4096, keep=50,
                runs=[dict(run, run_id="a"), dict(run, run_id="b")])


class MemoryTest(unittest.TestCase):
    def test_matches_host_workspace_bytes(self):
        for rows, full, compact in (
            (23525, 4_483_244_032, [2_519_314_432, 2_284_433_408, 2_463_862_784, 2_181_672_960]),
            (15797, 3_185_659_392, [1_980_053_248, 1_753_429_760, 1_865_623_296, 1_753_429_760]),
        ):
            self.assertEqual(len(compact), len(budget.MODES))
            for mode, expected in zip(budget.MODES, compact):
                p = budget.choose(rows, mode, 16205, 1536)
                self.assertEqual(p, budget.Plan(4096, expected, 50))
                self.assertEqual(p.reloads, 0)
                self.assertEqual(budget.choose(rows, mode, 16205, 0, full=True).working, full)

    def test_ck_guard_and_native_workspace_floor(self):
        for rows, smallest in [(23525, 2_040_431_840), (15797, 1_554_965_600)]:
            mode = "ck-int8-tiled"
            self.assertEqual(budget.working_bytes(rows, mode, 1024), smallest)
            minimum = 2048 + 1536 + 196 + (smallest + budget.MIB - 1) // budget.MIB
            self.assertIsNone(budget.choose(rows, mode, minimum - 1, 1536))
            plan = budget.choose(rows, mode, minimum, 1536)
            self.assertEqual((plan.tile, plan.keep, plan.reloads), (1024, 0, 250))
            data = dict(fixture(), mode=mode, rows=rows)
            self.assertEqual(budget.verdict(data, 16205, 1536)[0], 0)
            data["error_ms"] += 1
            self.assertEqual(budget.verdict(data, 16205, 1536)[0], 1)
            data["runs"] = []
            self.assertEqual(budget.verdict(data, 16205, 1536)[0], 2)
        plan = budget.choose(23525, mode, 16205, 2560)
        self.assertEqual(plan, budget.Plan(2048, 2_067_305_696, 48))
        self.assertEqual(plan.reloads, 10)

    def test_guard_and_partial_transfers(self):
        full = budget.choose(23525, "bf16", 16205, 1536, full=True)
        self.assertEqual((full.keep, full.reloads), (41, 45))
        self.assertEqual(budget.choose(23525, "bf16", 16205, 2048).tile, 2048)
        p = budget.choose(23525, "bf16", 4402, 0)
        self.assertEqual((p.keep, p.tile, p.reloads), (0, 1024, 250))
        self.assertIsNone(budget.choose(23525, "bf16", 4401, 0))
        self.assertIsNone(budget.choose(15797, "int8", 0, 0))
        with self.assertRaises(ValueError):
            budget.choose(23525, "bf16", 16205, -1)


class BudgetTest(unittest.TestCase):
    def test_baseline_over_900(self):
        self.assertEqual(budget.NON_SAMPLE_MS, 86_692)
        self.assertEqual(budget.BUDGET_MS, 813_308)
        self.assertGreater(budget.PROCESS_MS, budget.TARGET_MS)
        self.assertAlmostEqual(budget.BUDGET_MS / 300, 2711.026667, places=5)

    def test_exactly_900_after_error(self):
        data = fixture()
        low, high, shares = budget.interval(data, 16205, 0)
        self.assertEqual((low, high), (898_000, 900_000))
        self.assertEqual(shares[0][0], 0.5)
        self.assertAlmostEqual(shares[0][2], 400_000 / 812_308)
        self.assertEqual(budget.verdict(data)[0], 0)

    def test_one_ms_over_and_raw_900_fail(self):
        data = fixture()
        for process in [899_001, 900_000, 900_001]:
            data["runs"][1]["process_ms"] = process
            self.assertEqual(budget.verdict(data)[0], 1)

    def test_component_spread_and_unattributed_time(self):
        data = fixture()
        data["runs"][1]["non_sampling_ms"] += 1200
        self.assertEqual(budget.interval(data, 16205, 0)[:2], (896_800, 901_200))
        self.assertEqual(budget.verdict(data)[0], 1)

    def test_missing_or_unmatched_evidence_never_clears(self):
        for key in fixture():
            data = fixture()
            del data[key]
            self.assertEqual(budget.verdict(data)[0], 2, key)
        for key in fixture()["runs"][0]:
            data = fixture()
            del data["runs"][0][key]
            self.assertEqual(budget.verdict(data)[0], 2, key)
        for key, value in [("mode", "ck-sol-tiled"), ("rows", 35437), ("error_ms", 0),
                           ("matched_to_2750", False), ("error_ms", True), ("tile", 1024),
                           ("keep", 49), ("source", " "), ("runs", fixture()["runs"][:1])]:
            data = fixture()
            data[key] = value
            self.assertEqual(budget.verdict(data)[0], 2, key)
        with self.assertRaises(ValueError):
            json.loads('{"error_ms":10000,"error_ms":1}', object_pairs_hook=budget.unique_fields)

    def test_inconsistent_or_duplicate_runs(self):
        for key, value in [("run_id", "a"), ("reload_ms", 10), ("attention_ms", 800_001),
                           ("first_weights_ms", -1), ("process_ms", 800_000),
                           ("startup_ms", 0), ("non_sampling_ms", float("nan"))]:
            data = fixture()
            data["runs"][1][key] = value
            self.assertEqual(budget.verdict(data)[0], 2, key)

    def test_cli_exit_codes(self):
        for evidence, expected in [(fixture(), 0), (dict(fixture(), error_ms=1001), 1), ({}, 2)]:
            result = subprocess.run(
                [sys.executable, "-B", budget.__file__, "--evidence", "-"],
                input=json.dumps(evidence), text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, expected, result.stderr)
            if expected:
                self.assertNotIn("WITHIN", result.stdout)

    def test_partial_residency_requires_reload_cost(self):
        data = fixture()
        plan = budget.choose(23525, data["mode"], 13000, 0)
        self.assertLess(plan.keep, 50)
        data.update(tile=plan.tile, keep=plan.keep)
        self.assertEqual(budget.verdict(data, 13000)[0], 2)
        for run in data["runs"]:
            run["reload_ms"] = 10_000
            run["process_ms"] += 10_000
        self.assertEqual(budget.verdict(data, 13000)[0], 1)


if __name__ == "__main__":
    unittest.main()
