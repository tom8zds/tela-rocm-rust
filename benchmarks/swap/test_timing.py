"""Shared Rust serialization fixture and synthetic boundary cases only."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import budget
from test_budget import fixture as full_evidence


FIXTURE = Path(__file__).with_name("timing_fixture.json")


def report():
    return json.loads(FIXTURE.read_text(encoding="utf-8"), object_pairs_hook=budget.unique_fields)


class TimingTest(unittest.TestCase):
    def test_rust_report_and_no_double_counting(self):
        data = report()
        expected = (530_308_000, budget.Plan(4096, 2_181_672_960, 50), [])
        self.assertEqual(budget.timing_budget(data), expected)
        first = data["steps"][0]
        first["hip_sample"]["attention_ms"][0] *= 1.5
        first["load_host_us"] *= 10
        first["forward_host_us"] *= 90
        data["init_host_us"] += 1000
        self.assertEqual(budget.timing_budget(data), expected)
        self.assertEqual(budget.timing_verdict(data)[0], 2)

    def test_small_guide_and_standard_bf16(self):
        data = report()
        config = data["config"]
        config["layout"].update(guide_rows=3588, guide_size=[416, 736], joint_rows=15797)
        config["memory"].update(scratch_bytes=1_022_246_912, working_bytes=1_753_429_760)
        self.assertEqual(budget.timing_budget(data)[1].keep, 50)
        config.update(attention="bf16", ck_packing="separate", video_rope="split", reuse_v=False)
        config["memory"].update(policy="standard", reserve_bytes=2048 * budget.MIB,
                                tile_rows=15808, working_bytes=3_185_659_392,
                                scratch_bytes=3_185_659_392 - (1_753_429_760 - 1_022_246_912))
        self.assertEqual(budget.timing_budget(data)[1].tile, 15808)

    def test_partial_residency_reload_and_exact_free_bytes(self):
        data = report()
        memory = data["config"]["memory"]
        memory.update(keep=48, reserve_bytes=4608 * budget.MIB, tile_rows=2048,
                      working_bytes=2_067_305_696, scratch_bytes=2_067_305_696 - 826_372_096,
                      reload_payload_bytes_per_step=2 * budget.PAYLOAD)
        with self.assertRaises(ValueError):
            budget.timing_budget(data)
        data["steps"][1].update(hits=48, loads=2, reloads=2, load_host_us=200000)
        self.assertIn("8 further reloads", budget.timing_verdict(data)[1])
        memory["free_bytes"] = memory["reserve_bytes"] + memory["working_bytes"] + 49 * budget.SLOT
        self.assertEqual(budget.timing_budget(data)[1].keep, 48)
        memory["free_bytes"] -= 1
        with self.assertRaises(ValueError):
            budget.timing_budget(data)

    def test_missing_observations_are_unknown(self):
        data = report()
        data["steps"][0].update(hip_sample=None, vram_after=None, load_host_us=None, forward_host_us=None)
        remaining, _, missing = budget.timing_budget(data)
        self.assertEqual((remaining, len(missing)), (530_308_000, 4))
        code, text = budget.timing_verdict(data)
        self.assertEqual(code, 2)
        self.assertIn("Missing", text)
        for key in ("wall_us", "step", "loads", "hip_sample", "vram_after"):
            data = report()
            del data["steps"][1][key]
            with self.assertRaises(ValueError):
                budget.timing_budget(data)

    def test_reject_mixed_and_duplicate_reports(self):
        for bad in [full_evidence(), dict(report(), runs=[]), [report(), report()]]:
            with self.assertRaises(ValueError):
                budget.timing_budget(bad)
        full = full_evidence()
        for data in [report(), dict(full, **report()), dict(full, timing=report())]:
            self.assertEqual(budget.verdict(data)[0], 2)
        full["runs"][0].update(report())
        self.assertEqual(budget.verdict(full)[0], 2)
        steps = report()["steps"]
        for bad in [[], steps[:1], steps[::-1], steps * 2, [steps[0]] * 2]:
            with self.assertRaises(ValueError):
                budget.timing_budget(dict(report(), steps=bad))

    def test_reject_configuration_and_counter_conflicts(self):
        for path, value in [
            ("type", "render"), ("stage", "check"), ("video_render", 0), ("evaluations", 6),
            ("full_evaluations", 2), ("blocks_per_step", 49), ("config.seed", 1), ("config.cfg", True),
            ("config.forced_audio", False), ("config.knots", [1., .5, 0.]), ("config.video_rope", "split"),
            ("config.ck_packing", "separate"), ("config.reuse_v", False), ("config.attention", "ck-sol"),
            ("config.layout.joint_rows", 15797), ("config.layout.audio_samples", 51999),
            ("config.layout.sheet_rows", [712, 1]), ("config.layout.guide_size", [416, 736]),
            ("config.memory.reserve_bytes", 0), ("config.memory.free_bytes", -1),
            ("config.memory.scratch_bytes", 1), ("config.memory.tile_rows", 2048), ("config.memory.keep", 48),
            ("config.memory.reload_payload_bytes_per_step", 1), ("config.memory.first_payload_bytes", 999),
            ("steps.0.hits", 1), ("steps.0.blocks", 49), ("steps.1.loads", 1), ("steps.1.reloads", 1),
            ("steps.1.load_host_us", 0), ("steps.0.vram_after.free_bytes", 17 << 30),
            ("steps.1.vram_after.total_bytes", 18 << 30), ("steps.1.hip_sample.layers", [0, 24, 24]),
            ("steps.1.hip_sample.step", 1), ("steps.0.hip_sample.base_ms", [2000., 1000., 900.]),
            ("steps.0.hip_sample.layer_ms", [100000.] * 3), ("steps.0.forward_host_us", 150_000_000),
            ("prefix_wall_us", 281_999_999), ("steps.1.wall_us", None), ("init_host_us", -1),
        ]:
            data = report()
            node = data
            *parents, key = path.split(".")
            for part in parents:
                node = node[int(part) if part.isdigit() else part]
            node[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                budget.timing_budget(data)

    def test_invalid_times_and_nested_samples(self):
        for value in [float("nan"), float("inf"), -1, 0, True, "1", None]:
            data = report()
            data["steps"][0]["hip_sample"]["attention_ms"][0] = value
            with self.assertRaises(ValueError):
                budget.timing_budget(data)
            with self.assertRaises(ValueError):
                budget.timing_budget(dict(report(), prefix_wall_us=value))

    def test_no_clearance_even_at_900_seconds(self):
        for delta in [-1, 0, 1]:
            data = dict(report(), prefix_wall_us=budget.BUDGET_MS * 1000 + delta)
            self.assertEqual(budget.timing_budget(data)[0], -delta)
            self.assertEqual(budget.timing_verdict(data)[0], 2)
            self.assertNotIn("WITHIN", budget.timing_verdict(data)[1])

    def test_cli_reads_fixture_and_rejects_ambiguous_sources(self):
        text = FIXTURE.read_text(encoding="utf-8")
        for args, source, valid in [
            (["--timing", str(FIXTURE)], "", True), (["--timing", "-"], text, True),
            (["--timing", "-"], text.replace('"hits": 0', '"hits": 0, "hits": 0'), False),
            (["--evidence", "-"], text, False), (["--timing", "-"], json.dumps(full_evidence()), False),
            (["--timing", "-", "--evidence", "-"], text, False),
            (["--timing", "-", "--timing", "-"], text, False),
            (["--timing", "-", "--free-mib", "16205"], text, False),
        ]:
            result = subprocess.run([sys.executable, "-B", budget.__file__, *args], input=source,
                                    text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual("530308000 us left" in result.stdout, valid)
            self.assertNotIn("WITHIN", result.stdout)


if __name__ == "__main__":
    unittest.main()
