import argparse
import json
import math
import random
import sys
from pathlib import Path

B = 20000
RNG_SEED = 12345


def load(path: Path) -> dict:
    j = json.loads(path.read_text())
    out = {}
    for r in j["per_problem"]:
        samples = r.get("samples") or []
        out[r["idx"]] = {
            "first": r["passed"],
            "total": r["total"],
            "solved": bool(r["solved"]),
            "n": r.get("num_samples", len(samples) or 1),
            "c": r.get("num_passing", int(bool(r["solved"]))),
            "all_passed": sum(s["passed"] for s in samples) if samples else r["passed"],
            "all_total": sum(s["total"] for s in samples) if samples else r["total"],
        }
    return {"meta": j, "rows": out}


def resample_indices(n: int) -> list:
    rng = random.Random(RNG_SEED)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(B)]


def percentile(sorted_vals: list, q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


class Cell:
    def __init__(self, name: str, draws: list, root: Path):
        self.name = name
        self.draws = [(load(root / o), load(root / d), o, d) for o, d in draws]
        keys = set(self.draws[0][0]["rows"])
        for o, d, _, _ in self.draws:
            keys &= set(o["rows"]) & set(d["rows"])
        self.keys = sorted(keys)
        for o, d, on, dn in self.draws:
            for rec, fname in ((o, on), (d, dn)):
                if len(rec["rows"]) != 228:
                    raise SystemExit(f"{fname}: {len(rec['rows'])} problems, expected a complete 228-problem record")
                short = [k for k in self.keys if rec["rows"][k]["n"] != 5]
                if short:
                    raise SystemExit(f"{fname}: {len(short)} problems without five samples, e.g. {short[:3]}")
        self.total = [self.draws[0][0]["rows"][k]["total"] for k in self.keys]
        for o, d, on, dn in self.draws:
            for rec, fname in ((o, on), (d, dn)):
                if [rec["rows"][k]["total"] for k in self.keys] != self.total:
                    raise SystemExit(f"{fname}: test counts differ from {self.draws[0][2]}")
        D = len(self.draws)
        self.diff = [
            sum(d["rows"][k]["first"] - o["rows"][k]["first"] for o, d, _, _ in self.draws) / D
            for k in self.keys
        ]
        self.diff_solved = [
            sum(int(d["rows"][k]["solved"]) - int(o["rows"][k]["solved"]) for o, d, _, _ in self.draws) / D
            for k in self.keys
        ]

    def gap(self, idx: list) -> float:
        num = sum(self.diff[i] for i in idx)
        den = sum(self.total[i] for i in idx)
        return 100.0 * num / den if den else float("nan")

    def gap_solved(self, idx: list) -> float:
        return sum(self.diff_solved[i] for i in idx)

    def point(self) -> float:
        return self.gap(range(len(self.keys)))

    def point_solved(self) -> float:
        return self.gap_solved(range(len(self.keys)))

    def summary(self) -> dict:
        per_draw = []
        for o, d, on, dn in self.draws:
            b = sum(1 for k in self.keys if o["rows"][k]["solved"] and not d["rows"][k]["solved"])
            c = sum(1 for k in self.keys if d["rows"][k]["solved"] and not o["rows"][k]["solved"])
            per_draw.append({
                "original_file": on, "distilled_file": dn,
                "seed": d["meta"].get("seed"),
                "solved_original": sum(o["rows"][k]["solved"] for k in self.keys),
                "solved_distilled": sum(d["rows"][k]["solved"] for k in self.keys),
                "only_original": b, "only_distilled": c, "mcnemar_p": mcnemar(b, c),
            })
        pooled = {}
        for arm, pos in (("original", 0), ("distilled", 1)):
            p1 = p5 = 0.0
            ap = at = 0
            for k in self.keys:
                n = sum(dr[pos]["rows"][k]["n"] for dr in self.draws)
                c = sum(dr[pos]["rows"][k]["c"] for dr in self.draws)
                p1 += c / n
                p5 += pass_at_k(n, c, 5)
                ap += sum(dr[pos]["rows"][k]["all_passed"] for dr in self.draws)
                at += sum(dr[pos]["rows"][k]["all_total"] for dr in self.draws)
            m = len(self.keys)
            pooled[arm] = {"pass_at_1": p1 / m, "pass_at_5": p5 / m, "test_rate_all_samples": ap / at}
        return {"draws": per_draw, "pooled": pooled}


def interval(vals: list) -> tuple:
    s = sorted(vals)
    return percentile(s, 0.025), percentile(s, 0.975)


def label(lo: float, hi: float) -> str:
    if lo > 0:
        return "present"
    if hi < 0:
        return "reversed"
    return "not detected"


def bracket(widths: list, labels: list) -> dict:
    present = [lab == "present" for lab in labels]
    for i in range(len(widths)):
        for j in range(i + 1, len(widths)):
            if present[i] and not present[j]:
                return {"monotone": False}
    lower = [w for i, w in enumerate(widths) if not any(present[: i + 1])]
    upper = [w for i, w in enumerate(widths) if all(present[i:])]
    return {"monotone": True, "lower": max(lower) if lower else None, "upper": min(upper) if upper else None}


def analyse(spec: dict, root: Path) -> dict:
    cells = {name: Cell(name, c["draws"], root) for name, c in spec["cells"].items()}
    first = next(iter(cells.values()))
    for c in cells.values():
        if c.keys != first.keys:
            raise SystemExit(f"{c.name}: problem set differs from {first.name}")
    idxs = resample_indices(len(first.keys))
    boots = {name: [c.gap(ix) for ix in idxs] for name, c in cells.items()}
    boots_solved = {name: [c.gap_solved(ix) for ix in idxs] for name, c in cells.items()}
    out = {"bootstrap": {"resamples": B, "rng_seed": RNG_SEED, "unit": "problem", "interval": "percentile 95%"},
           "cells": {}}
    for name, c in cells.items():
        lo, hi = interval(boots[name])
        slo, shi = interval(boots_solved[name])
        out["cells"][name] = {"gap_test_rate_pts": c.point(), "ci": [lo, hi], "label": label(lo, hi),
                              "gap_solved_problems": c.point_solved(), "ci_solved": [slo, shi],
                              "label_solved": label(slo, shi),
                              "n_draws": len(c.draws), **c.summary()}
    ref = spec.get("reference")
    if ref:
        rb = boots[ref]
        for name in spec.get("interaction", []):
            diffs = [r - x for r, x in zip(rb, boots[name])]
            lo, hi = interval(diffs)
            out["cells"][name]["interaction"] = {
                "reference_minus_cell": cells[ref].point() - cells[name].point(), "ci": [lo, hi],
                "label": "reduced" if lo > 0 else "not distinguishable from the reference gain"}
        for name in spec.get("retention", []):
            vals = list(zip(boots[name], rb))
            def p95(f):
                return percentile(sorted(g - f * r for g, r in vals), 0.95)
            at_half = p95(0.5)
            fstar = next((f / 1000 for f in range(0, 1001) if p95(f / 1000) < 0), None)
            rb_out = {"p95_gap_minus_half_reference": at_half, "smallest_fraction_excluded": fstar}
            if out["cells"][name]["label"] == "not detected":
                rb_out["label"] = ("not detected; under half the reference gain" if at_half < 0
                                   else "not detected; half the reference gain not excluded")
            out["cells"][name]["retention_bound"] = rb_out
    ladder = spec.get("ladder")
    if ladder:
        widths = [w for w, _ in ladder]
        names = [n for _, n in ladder]
        mw = sum(widths) / len(widths)
        sxx = sum((w - mw) ** 2 for w in widths)
        def slope(gs):
            mg = sum(gs) / len(gs)
            return sum((w - mw) * (g - mg) for w, g in zip(widths, gs)) / sxx
        slopes = [slope([boots[n][r] for n in names]) for r in range(B)]
        lo, hi = interval(slopes)
        out["trend"] = {"slope_pts_per_bit": slope([cells[n].point() for n in names]), "ci": [lo, hi],
                        "cells": names}
        out["bracket"] = bracket(widths, [out["cells"][n]["label"] for n in names])
    return out


PAPER = {
    "w4_s1234": ("Student_original_Qwen2.5-1.5B_ladder_w4g128.json", "Student_distilled_Qwen2.5-1.5B_ladder_w4g128.json", -2.7, -5.7, 0.1),
    "w5_s1234": ("Student_original_Qwen2.5-1.5B_ladder_w5g128.json", "Student_distilled_Qwen2.5-1.5B_ladder_w5g128.json", 5.7, 1.9, 9.6),
    "w5_s42": ("Student_original_Qwen2.5-1.5B_ladder_w5g128_s42.json", "Student_distilled_Qwen2.5-1.5B_ladder_w5g128_s42.json", 9.2, 6.1, 12.5),
    "w6_s1234": ("Student_original_Qwen2.5-1.5B_ladder_w6g128.json", "Student_distilled_Qwen2.5-1.5B_ladder_w6g128.json", 6.5, 2.5, 10.4),
    "w7_s1234": ("Student_original_Qwen2.5-1.5B_ladder_w7g128.json", "Student_distilled_Qwen2.5-1.5B_ladder_w7g128.json", 9.6, 5.1, 14.2),
    "w8_s1234": ("Student_original_Qwen2.5-1.5B_ladder_w8g128.json", "Student_distilled_Qwen2.5-1.5B_ladder_w8g128.json", 13.1, 9.1, 17.4),
}


CORRECTED = {"w5_s42": "first submission printed [+5.2, +13.4]; recomputed from the record, point estimate unchanged"}


def self_check(root: Path) -> None:
    spec = {"cells": {k: {"draws": [[o, d]]} for k, (o, d, *_rest) in PAPER.items()}}
    res = analyse(spec, root)
    bad = 0
    for k, (_, _, pt, lo, hi) in PAPER.items():
        got = res["cells"][k]
        ok = (abs(got["gap_test_rate_pts"] - pt) <= 0.06 and abs(got["ci"][0] - lo) <= 0.3
              and abs(got["ci"][1] - hi) <= 0.3)
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {k}: {got['gap_test_rate_pts']:+.2f} [{got['ci'][0]:+.2f}, {got['ci'][1]:+.2f}]"
              f"  paper {pt:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (f"  ({CORRECTED[k]})" if k in CORRECTED else ""))
    assert bracket([4, 5, 6], ["not detected", "present", "present"]) == {"monotone": True, "lower": 4, "upper": 5}
    assert bracket([4, 5, 6], ["present", "not detected", "present"]) == {"monotone": False}
    assert abs(mcnemar(3, 19) - 0.00086) < 1e-4 and mcnemar(2, 3) == 1.0
    assert abs(pass_at_k(5, 1, 5) - 1.0) < 1e-12 and abs(pass_at_k(15, 1, 5) - 1 / 3) < 1e-12
    if bad:
        raise SystemExit(f"self-check failed on {bad} cells")
    print("self-check passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Revision analysis fixed by experiments/addendum_revision.md.")
    ap.add_argument("--records", default="outputs/eval/intermediate")
    ap.add_argument("--spec", help="JSON file naming cells, draws, reference, interaction, retention and ladder.")
    ap.add_argument("--out")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    root = Path(args.records)
    if args.self_check:
        self_check(root)
        return
    if not args.spec or not args.out:
        sys.exit("--spec and --out are required unless --self-check is given")
    res = analyse(json.loads(Path(args.spec).read_text()), root)
    Path(args.out).write_text(json.dumps(res, indent=2))
    for name, c in res["cells"].items():
        print(f"{name:<14} test {c['gap_test_rate_pts']:+6.2f} [{c['ci'][0]:+6.2f}, {c['ci'][1]:+6.2f}] {c['label']:<13}"
              f" solved {c['gap_solved_problems']:+6.2f} [{c['ci_solved'][0]:+6.2f}, {c['ci_solved'][1]:+6.2f}] {c['label_solved']}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
