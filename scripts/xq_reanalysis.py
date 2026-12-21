import json
from pathlib import Path

ROOT = Path("outputs/eval/intermediate")
B = "Qwen2.5-1.5B"
SEEDS = ["s1234", "s42", "s2026"]


def three(prefix, tag_s1234, tag_other):
    return [f"Student_{prefix}_{B}_{t}.json" for t in [tag_s1234] + [f"{tag_other}_{s}" for s in SEEDS[1:]]]


def new(prefix, tag):
    return [f"Student_{prefix}_{B}_{tag}_{s}.json" for s in SEEDS]


ARMS = {
    "orig_old_bf16": three("original", "base_v2_verified", "base_bf16"),
    "orig_rk_bf16": three("original", "rk_bf16", "rk_bf16"),
    "kd_old_bf16": three("distilled", "base_v2_verified", "base_bf16"),
    "kd_rk_bf16": three("distilled", "rk_bf16", "rk_bf16"),
    "ce_old_bf16": new("distilled", "sft_bf16"),
    "ce_rk_bf16": new("distilled", "sft_rk_bf16"),
    "orig_old_w4": three("original", "ladder_w4g128", "ladder_w4g128"),
    "kd_old_w4": three("distilled", "ladder_w4g128", "ladder_w4g128"),
    "ce_old_w4": new("distilled", "sft_w4g128"),
    "orig_rk_gptq": new("original", "gq_w4"),
    "kd_rk_gptq": new("distilled", "gq_w4"),
}

cache = {}


def load(f):
    if f not in cache:
        cache[f] = json.loads((ROOT / f).read_text())
    return cache[f]


def arm_stats(files):
    first = dict(n=0, empty=0, trunc=0, passed=0, total=0, solved=0)
    allx = dict(n=0, empty=0, trunc=0)
    fails = {}
    per_problem_solved = []
    for f in files:
        j = load(f)
        solved = {}
        for r in j["per_problem"]:
            s0 = r["samples"][0]
            first["n"] += 1
            first["empty"] += not (s0.get("code") or "").strip()
            first["trunc"] += bool(s0.get("truncated"))
            first["passed"] += r["passed"]
            first["total"] += r["total"]
            first["solved"] += bool(r["solved"])
            solved[r["idx"]] = bool(r["solved"])
            for s in r["samples"]:
                allx["n"] += 1
                allx["empty"] += not (s.get("code") or "").strip()
                allx["trunc"] += bool(s.get("truncated"))
        per_problem_solved.append(solved)
        for k, v in (j.get("failure_counts") or {}).items():
            fails[k] = fails.get(k, 0) + v
    tests_all = sum(sum(s["total"] for s in r["samples"]) for f in files for r in load(f)["per_problem"])
    passed_all = sum(sum(s["passed"] for s in r["samples"]) for f in files for r in load(f)["per_problem"])
    out = {
        "first_rate": 100 * first["passed"] / first["total"],
        "first_empty_pct": 100 * first["empty"] / first["n"],
        "first_trunc_pct": 100 * first["trunc"] / first["n"],
        "all_empty_pct": 100 * allx["empty"] / allx["n"],
        "all_trunc_pct": 100 * allx["trunc"] / allx["n"],
        "solved_mean": first["solved"] / len(files),
        "exec_shares_pct": {k: 100 * v / first["total"] for k, v in fails.items()}, "exec_pass_first_pct": 100 * first["passed"] / first["total"],
        "exec_pass_pct": 100 * passed_all / tests_all,
    }
    return out, per_problem_solved


res = {}
solved_sets = {}
for name, files in ARMS.items():
    res[name], solved_sets[name] = arm_stats(files)
    s = res[name]
    ex = " ".join(f"{k[:4]}={v:.1f}" for k, v in s["exec_shares_pct"].items())
    print(f"{name:<14} rate {s['first_rate']:5.2f} solved {s['solved_mean']:5.1f} empty1 {s['first_empty_pct']:4.1f}% "
          f"trunc1 {s['first_trunc_pct']:4.1f}% emptyAll {s['all_empty_pct']:4.1f}% truncAll {s['all_trunc_pct']:4.1f}% "
          f"| pass {s['exec_pass_pct']:.1f} {ex}")

print("engine flips (solved, per draw, old->rk):")
res["engine_flips_solved"] = {}
for arm in ("orig", "kd", "ce"):
    a, b = solved_sets[f"{arm}_old_bf16"], solved_sets[f"{arm}_rk_bf16"]
    for i, seed in enumerate(SEEDS):
        gained = sum(1 for k in a[i] if b[i][k] and not a[i][k])
        lost = sum(1 for k in a[i] if a[i][k] and not b[i][k])
        print(f"  {arm} {seed}: +{gained} -{lost}")
        res["engine_flips_solved"][f"{arm}_{seed}"] = {"gained": gained, "lost": lost}
res["engine_shift_pts"] = {arm: res[f"{arm}_rk_bf16"]["first_rate"] - res[f"{arm}_old_bf16"]["first_rate"]
                           for arm in ("orig", "kd", "ce")}
print("engine shift (rk - old, first-sample rate):", {k: round(v, 2) for k, v in res["engine_shift_pts"].items()})
Path("logs/revision_xq_cpu.json").write_text(json.dumps(res, indent=2))
