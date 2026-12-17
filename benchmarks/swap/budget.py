"""Offline Swap planning and a conservative, evidence-only process time gate."""

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1 << 20
SLOT = 196 * MIB
PAYLOAD = 205_220_352  # group 256, rank 32 fixture, not inferred from the slot
STEPS, LAYERS = 6, 50
ROWS = (23_525, 15_797)
MODES = ("bf16", "bf16-wmma", "int8", "ck-int8-tiled")
TARGET_MS = 900_000
PROCESS_MS, SAMPLE_MS = 3_174_010, 3_087_318  # baseline
NON_SAMPLE_MS = PROCESS_MS - SAMPLE_MS
BUDGET_MS = TARGET_MS - NON_SAMPLE_MS


@dataclass(frozen=True)
class Plan:
    tile: int
    working: int
    keep: int

    @property
    def reloads(self):
        return (LAYERS - self.keep) * (STEPS - 1)


def working_bytes(rows, mode, tile, *, standard=False, wmma_reuse=True, panels=False):
    """Independent replication of the dense SwapPlan with gfx1100 WMMA V reuse."""
    padded = (rows + 63) // 64 * 64
    query_pad = (rows + 127) // 128 * 128
    buffers = {
        "bf16": 0,
        "bf16-wmma": (rows + 31) // 32 * 32 * 7168 * 2,
        "int8": 56 * (3 * padded * 128 + 8 * (padded + 128)),
        # video_kitchen.hip DensePlan, D128, Packing::Kv. Q has unpadded
        # rows, K and V borrow both halves of the BF16 query buffer.
        "ck-int8-tiled": 56 * (rows * 128 + 4 * (query_pad + padded // 16 + 128 + 1)),
    }
    packed = buffers[mode]
    if standard and mode != "ck-int8-tiled":
        packed = max(packed, buffers["int8"])
    shared = max(tile * 2 * 14336 * 2, packed, 28672 * 5376 // 2 if panels else 0)
    reuse = tile < padded and (mode in ("ck-int8-tiled", "int8") or (mode == "bf16-wmma" and wmma_reuse))
    q = max(padded * 7168, tile * 14336) * 2
    scratch = (3 - reuse) * padded * 7168 * 2 + q + shared
    scratch += tile * (5376 * 2 + 14336 + (14336 // 64 + 64 + 1) * 4)
    return scratch + padded * (5376 * 2 + 2 * 48 * 4 + 4 + 3 * 96 * 4) + 512 * MIB


def choose(rows, mode, free_mib, extra_mib, full=False):
    if rows not in ROWS or mode not in MODES or min(free_mib, extra_mib) < 0:
        raise ValueError("unsupported dense case or negative capacity")
    cap = (free_mib - 2048 - extra_mib) * MIB
    tiles = [(rows + 63) // 64 * 64] if full else [4096, 2048, 1024]
    best = None
    for tile in tiles:
        work = working_bytes(rows, mode, tile)
        slots = (cap - work) // SLOT
        if slots < 1:
            continue
        keep = LAYERS if slots >= LAYERS else slots - 1
        if best is None or keep > best.keep:
            best = Plan(tile, work, keep)
    return best


def comparison(free_mib, extra_mib):
    affected = 1 - BUDGET_MS / SAMPLE_MS
    print(f"baseline {PROCESS_MS/1000:.3f}s = {NON_SAMPLE_MS/1000:.3f}s non-sampling "
          f"+ {SAMPLE_MS/1000:.3f}s sampling: OVER")
    print(f"900s at equal non-sampling: {BUDGET_MS/1000:.3f}s sampling, "
          f"{BUDGET_MS/STEPS/1000:.3f}s/step, {BUDGET_MS/STEPS/LAYERS:.3f}ms/layer "
          f"all-in, {SAMPLE_MS/BUDGET_MS:.4f}x required before error")
    print(f"Attention/layer and layers/sampling unknown. Operator alone must cover "
          f">{affected:.3%} of sampling for finite speedup ({affected/0.75:.3%} at 4x).")
    print(f"free={free_mib} MiB reserve={2048 + extra_mib} MiB. "
          "H2D GiB assumes uniform group=256 rank=32. No candidate timings.")
    print("rows  attention  policy    tile work_MiB keep loads cold_GiB reload_GiB time")
    for rows in ROWS:
        for mode in MODES:
            for full in (True, False):
                label = 'full' if full else 'compact'
                prefix = f"{rows} {mode:13} {label:8}"
                p = choose(rows, mode, free_mib, extra_mib, full)
                if p is None:
                    print(prefix, "NO CAPACITY")
                    continue
                print(f"{prefix} {p.tile:5} {p.working/MIB:8.2f} {p.keep:4} "
                      f"{LAYERS+p.reloads:5} {LAYERS*PAYLOAD/2**30:8.3f} "
                      f"{p.reloads*PAYLOAD/2**30:10.3f} UNKNOWN")
    print("ck-int8-tiled: dense gfx1100, Wave RoPE, kv. SOL unavailable in Swap.")
    print("synthetic baseline only (rows, WMMA / CK INT8 Tiled / SOL Tiled ms): "
          "36413 1054.5807/701.9106/165.8606, 35437 995.1666/662.9799/159.8257")


# Each row is one cold process. Durations are integer milliseconds. Attention
# is a subset of layer forwards, never a separate addend. Keep the residual.
PHASES = ("non_sampling_ms", "startup_ms", "first_weights_ms", "reload_ms", "layers_ms")


def positive(record, key, *, zero=False):
    value = record.get(key)
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"missing or invalid integer {key}")
    return value


def fields(record, names):
    if not isinstance(record, dict) or record.keys() != set(names.split()):
        raise ValueError(f"expected exactly these fields: {names}")


def interval(data, free_mib, extra_mib):
    fields(data, "source error_basis mode matched_to_2750 rows tile keep error_ms runs")
    for key in ("source", "error_basis", "mode"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"missing {key}")
    if data.get("matched_to_2750") is not True:
        raise ValueError("missing confirmation of paired Swap configuration")
    plan = choose(positive(data, "rows"), data["mode"], free_mib, extra_mib)
    if not plan or (positive(data, "tile"), positive(data, "keep", zero=True)) != (plan.tile, plan.keep):
        raise ValueError("compact plan or residency mismatch")
    error = positive(data, "error_ms")
    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("need repeated matched cold runs")
    samples, shares, seen = [], [], set()
    for run in runs:
        fields(run, "run_id process_ms attention_ms " + " ".join(PHASES))
        run_id = run.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip() or run_id.strip() in seen:
            raise ValueError("missing or duplicate cold run ID")
        seen.add(run_id.strip())
        process = positive(run, "process_ms")
        phases = [positive(run, k, zero=k == "reload_ms") for k in PHASES]
        if bool(run["reload_ms"]) != bool(plan.reloads):
            raise ValueError("reload time inconsistent with residency")
        attention = positive(run, "attention_ms")
        layers = run["layers_ms"]
        residual = process - sum(phases)
        if residual < 0 or attention > layers:
            raise ValueError("inconsistent process, layer or attention time")
        samples.append((*phases, residual))
        sampling = process - run["non_sampling_ms"]
        shares.append((attention / layers, layers / sampling, attention / sampling))
    # Envelope of non-overlapping phases, allowing worst phases to coincide.
    lower = max(0, sum(map(min, zip(*samples))) - error)
    upper = sum(map(max, zip(*samples))) + error
    return lower, upper, shares


def verdict(data, free_mib=16205, extra_mib=0):
    try:
        low, high, shares = interval(data, free_mib, extra_mib)
    except ValueError as exc:
        return 2, f"UNKNOWN, no clearance: {exc}"
    ratios = " ".join(f"{name}={min(series):.2%}..{max(series):.2%}"
                      for name, series in zip(("attn/layers", "layers/sample", "attn/sample"), zip(*shares)))
    passed = high <= TARGET_MS
    status = "WITHIN" if passed else "OVER BUDGET OR UNCERTAIN"
    return (0 if passed else 1), f"{status}: [{low}, {high}] ms incl. error. {ratios}"


# The sampler serializes the f32 knots through serde_json::Value (f64).
KNOTS = list(struct.unpack("<7f", struct.pack("<7f", 1, .990476, .965243, .923077, .8, .631579, 0)))


def expect(actual, expected, label):
    # Reject bools in integer slots even inside arrays (True == 1 in Python).
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"inconsistent {label}")
    if isinstance(expected, list):
        for a, b in zip(actual, expected):
            expect(a, b, label)


def fixed(record, **values):
    for key, expected in values.items():
        expect(record[key], expected, key)


def timing_memory(config, rows):
    m = config["memory"]
    fields(m, "policy auto_chunk tile_rows keep free_bytes reserve_bytes slot_bytes working_bytes "
           "scratch_bytes first_payload_bytes reload_payload_bytes_per_step")
    for key in m.keys() - {"policy", "auto_chunk"}:
        positive(m, key, zero=key in ("keep", "reload_payload_bytes_per_step"))
    standard = m["policy"] == "standard"
    guard = m["reserve_bytes"]
    if (m["policy"] not in ("standard", "swap_compact") or guard < 2048 * MIB or guard % MIB
            or (standard and guard != 2048 * MIB) or type(m["auto_chunk"]) is not bool):
        raise ValueError("invalid Swap memory policy or reserve")
    padded = (rows + 63) // 64 * 64
    mode, tile, keep = config["attention"], m["tile_rows"], m["keep"]
    if tile % 64 or tile > padded or m["slot_bytes"] != SLOT:
        raise ValueError("unsupported tile or baseline slot size")
    reuse = config["reuse_v"]
    optional = mode == "bf16-wmma" and tile < padded
    required = mode in ("int8", "ck-int8-tiled") and tile < padded
    if type(reuse) is not bool or (not optional and reuse != required):
        raise ValueError("inconsistent V reuse")
    # Recompute admission in bytes. The log's integer MiB display is truncated.
    tiles = [padded, 16384, 8192, 4096, 2048, 1024] if standard else [4096, 2048, 1024]
    best = None
    if not m["auto_chunk"]:
        tiles = [tile]
    for n in tiles:
        if n > padded:
            continue
        work = working_bytes(rows, mode, n, standard=standard, wmma_reuse=reuse,
                             panels=config["video_gemm"] in ("Panels", "PanelsQS"))
        slots = (m["free_bytes"] - guard - work) // SLOT
        if slots < 1:
            continue
        count = LAYERS if slots >= LAYERS else slots - 1
        # Standard compact CK also breaks ties on working size down to 4096.
        if (best is None or count > best.keep or
                (standard and mode == "ck-int8-tiled" and n >= 4096 and count == best.keep and work < best.working)):
            best = Plan(n, work, count)
    if best != Plan(tile, m["working_bytes"], keep):
        raise ValueError("tile, workspace or residency mismatch")
    overhead = padded * (5376 * 2 + 2 * 48 * 4 + 4 + 3 * 96 * 4) + 512 * MIB
    fixed(m, scratch_bytes=best.working - overhead)
    tail = m["reload_payload_bytes_per_step"]
    # INT4 matrices alone give a floor even with nonuniform scales/ranks.
    matrices = (21504 * 5376 + 5376 * 7168 + 28672 * 5376 + 5376 * 14336) // 2
    for blocks, size in [(LAYERS - keep, tail), (keep, m["first_payload_bytes"] - tail)]:
        if not blocks * matrices <= size <= blocks * SLOT or size % 2:
            raise ValueError("payload inconsistent with resident prefix")
    return best


def timing_config(config):
    fields(config, "arch dit text_encoder seed cfg sampler knots forced_audio attention video_rope "
           "video_gemm ck_packing reuse_v layout memory")
    fixed(config, arch="gfx1100", dit="viggle-remake-swap-int4", text_encoder="qwen-int8",
          seed=12345, cfg=1, sampler="euler", knots=KNOTS, forced_audio=True)
    ck = config["attention"] == "ck-int8-tiled"
    if (config["attention"] not in MODES or config["video_rope"] not in ("split", "wave")
            or config["video_gemm"] not in ("Wmma", "Scalar", "Wide", "Vector", "Rank4x4", "Panels", "PanelsQS", "Pipeline")):
        raise ValueError("unsupported dense execution")
    fixed(config, ck_packing="kv" if ck else "separate")
    if ck:
        fixed(config, video_rope="wave")
    layout = config["layout"]
    fields(layout, "target_size frames sampling_frames fps audio_ticks encoder_steps audio_samples "
           "target_rows text_rows guide_size guide_rows sheet_rows joint_rows")
    rows = positive(layout, "joint_rows")
    if rows not in ROWS:
        raise ValueError("unsupported baseline row layout")
    fixed(layout, target_size=[736, 1312], frames=39, sampling_frames=39, fps=24, audio_ticks=65,
          encoder_steps=67, audio_samples=52000, target_rows=11446, text_rows=50, sheet_rows=[713],
          guide_size=[736, 1312] if rows == ROWS[0] else [416, 736], guide_rows=rows - 11446 - 50 - 713)
    return timing_memory(config, rows)


def check_hip(sample, number, wall_us):
    fields(sample, "step layers layer_ms base_ms attention_ms")
    fixed(sample, step=number, layers=[0, 24, 49])
    for key in ("layer_ms", "base_ms", "attention_ms"):
        values = sample[key]
        if not isinstance(values, list) or len(values) != 3 or any(
                type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"invalid sampled {key}")
    # Same clock tolerance as video_timing::consistent. No extrapolation.
    if sum(sample["layer_ms"]) > wall_us / 1000 * 1.01 + .5 or any(
            b + a > layer * 1.01 + .1 for b, a, layer in zip(
                sample["base_ms"], sample["attention_ms"], sample["layer_ms"])):
        raise ValueError("inconsistent nested HIP intervals")


def timing_budget(data):
    fields(data, "type stage video_render evaluations full_evaluations blocks_per_step config "
           "init_host_us prefix_wall_us steps")
    fixed(data, type="remake-swap-timing-v1", stage="timing", video_render=False,
          evaluations=2, full_evaluations=STEPS, blocks_per_step=LAYERS)
    plan = timing_config(data["config"])
    prefix = positive(data, "prefix_wall_us")
    observed = positive(data, "init_host_us")
    if not isinstance(data["steps"], list) or len(data["steps"]) != 2:
        raise ValueError("need exactly two ordered steps")
    missing = []
    total = None
    for number, step in enumerate(data["steps"], 1):
        fields(step, "step blocks loads hits reloads wall_us load_host_us forward_host_us hip_sample vram_after")
        hits = 0 if number == 1 else plan.keep
        loads = LAYERS - hits
        fixed(step, step=number, blocks=LAYERS, hits=hits, loads=loads, reloads=0 if number == 1 else loads)
        wall = positive(step, "wall_us")
        observed += wall
        if not loads and step["load_host_us"] is not None:
            raise ValueError("load time without loads")
        host = 0
        for key in ("load_host_us", "forward_host_us"):
            if step[key] is not None:
                host += positive(step, key)
            elif key != "load_host_us" or loads:
                missing.append(f"step {number} {key}")
        if host > wall:
            raise ValueError("host intervals exceed step")
        if step["hip_sample"] is None:
            missing.append(f"step {number} HIP")
        else:
            check_hip(step["hip_sample"], number, wall)
        vram = step["vram_after"]
        if vram is None:
            missing.append(f"step {number} VRAM")
        else:
            fields(vram, "free_bytes total_bytes")
            capacity = positive(vram, "total_bytes")
            if (capacity < max(positive(vram, "free_bytes", zero=True), data["config"]["memory"]["free_bytes"])
                    or total is not None and total != capacity):
                raise ValueError("inconsistent VRAM snapshots")
            total = capacity
    if observed > prefix:
        raise ValueError("initialization and step walls exceed prefix")
    # Only this inclusive wall is charged. Initialization and first traversal
    # stay in it exactly once. The second step already includes streamed loads.
    remaining = BUDGET_MS * 1000 - prefix
    return remaining, plan, missing


def timing_verdict(data):
    try:
        remaining, plan, missing = timing_budget(data)
    except (ValueError, OverflowError) as exc:
        return 2, f"UNKNOWN, no clearance: {exc}"
    details = " Missing: " + ", ".join(missing) + "." if missing else ""
    return 2, (f"UNKNOWN, no clearance. Two-step diagnostic only. Assuming baseline non-sampling "
               f"{NON_SAMPLE_MS} ms, {remaining} us left for four unobserved steps, sampling tail "
               f"and error (900 s target). At unchanged residency {plan.keep}/50, "
               f"{4 * (LAYERS - plan.keep)} further reloads. Cold start, actual non-sampling including "
               f"delivery, VRAM pressure and measurement error are unbounded.{details}")


def unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate evidence field")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-mib", type=int)
    parser.add_argument("--extra-mib", type=int)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--evidence", type=Path, action="append", help="matched compact candidate JSON or - for stdin")
    inputs.add_argument("--timing", type=Path, action="append", help="one Swap timing report or - for stdin, never clears")
    args = parser.parse_args()
    if args.timing and (args.free_mib is not None or args.extra_mib is not None):
        parser.error("timing uses only the reported memory configuration")
    free = 16205 if args.free_mib is None else args.free_mib
    extra = 0 if args.extra_mib is None else args.extra_mib
    if min(free, extra) < 0:
        parser.error("capacities must be nonnegative")
    source = args.timing or args.evidence
    if source is None:
        comparison(free, extra)
        print("Report only. No candidate cleared.")
        return 0
    if len(source) != 1:
        parser.error("provide one report only")
    source = source[0]
    try:
        text = sys.stdin.read() if str(source) == "-" else source.read_text(encoding="utf-8")
        data = json.loads(text, object_pairs_hook=unique_fields)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    code, text = timing_verdict(data) if args.timing else verdict(data, free, extra)
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
