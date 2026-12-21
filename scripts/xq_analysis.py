import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import revision_analysis as ra

ROOT = Path("outputs/eval/intermediate")
LOGS = Path("logs")
B = "Qwen2.5-1.5B"
I = "Qwen2.5-Coder-1.5B-Instruct"
SEEDS = ["s1234", "s42", "s2026"]


def three(prefix, model, tag_s1234, tag_other):
    return [f"Student_{prefix}_{model}_{t}.json" for t in [tag_s1234] + [f"{tag_other}_{s}" for s in SEEDS[1:]]]


def new(prefix, model, tag):
    return [f"Student_{prefix}_{model}_{tag}_{s}.json" for s in SEEDS]


F = {
    "orig_bf16": three("original", B, "base_v2_verified", "base_bf16"),
    "kd_bf16": three("distilled", B, "base_v2_verified", "base_bf16"),
    "orig_w4": three("original", B, "ladder_w4g128", "ladder_w4g128"),
    "kd_w4": three("distilled", B, "ladder_w4g128", "ladder_w4g128"),
    "orig_rk": three("original", B, "rk_bf16", "rk_bf16"),
    "kd_rk": three("distilled", B, "rk_bf16", "rk_bf16"),
    "orig_rkw4": three("original", B, "rk_w4g128", "rk_w4g128"),
    "kd_rkw4": three("distilled", B, "rk_w4g128", "rk_w4g128"),
    "sft_bf16": new("distilled", B, "sft_bf16"),
    "sft_w4": new("distilled", B, "sft_w4g128"),
    "sft_rk": new("distilled", B, "sft_rk_bf16"),
    "gq_orig": new("original", B, "gq_w4"),
    "gq_dist": new("distilled", B, "gq_w4"),
    "iorig_rk": three("original", I, "rk_ins_bf16", "rk_ins_bf16"),
    "idist_rk": three("distilled", I, "rk_ins_bf16", "rk_ins_bf16"),
    "iorig_rkw4": three("original", I, "rk_ins_w4g128", "rk_ins_w4g128"),
    "idist_rkw4": three("distilled", I, "rk_ins_w4g128", "rk_ins_w4g128"),
    "gqi_orig": new("original", I, "gq_ins_w4"),
    "gqi_dist": new("distilled", I, "gq_ins_w4"),
}


def pair(a, b):
    return {"draws": [list(x) for x in zip(F[a], F[b])]}


SPECS = {
    "sft": {
        "cells": {"sft_bf16": pair("orig_bf16", "sft_bf16"), "sft_w4g128": pair("orig_w4", "sft_w4")},
        "reference": "sft_bf16", "interaction": ["sft_w4g128"], "retention": ["sft_w4g128"],
    },
    "sft_contrast": {
        "cells": {"kd_minus_ce_bf16": pair("sft_bf16", "kd_bf16"), "kd_minus_ce_w4g128": pair("sft_w4", "kd_w4")},
        "reference": "kd_minus_ce_bf16", "interaction": ["kd_minus_ce_w4g128"], "retention": [],
    },
    "sft_rk": {
        "cells": {"kd_minus_ce_rk_bf16": pair("sft_rk", "kd_rk"), "ce_rk_bf16": pair("orig_rk", "sft_rk"),
                  "kd_rk_bf16": pair("orig_rk", "kd_rk")},
    },
    "gptq_base": {
        "cells": {"rk_bf16": pair("orig_rk", "kd_rk"), "gq_w4": pair("gq_orig", "gq_dist"),
                  "rk_w4g128": pair("orig_rkw4", "kd_rkw4")},
        "reference": "rk_bf16", "interaction": ["gq_w4", "rk_w4g128"], "retention": ["gq_w4"],
    },
    "gptq_ins": {
        "cells": {"rk_ins_bf16": pair("iorig_rk", "idist_rk"), "gq_ins_w4": pair("gqi_orig", "gqi_dist"),
                  "rk_ins_w4g128": pair("iorig_rkw4", "idist_rkw4")},
        "reference": "rk_ins_bf16", "interaction": ["gq_ins_w4", "rk_ins_w4g128"], "retention": ["gq_ins_w4"],
    },
    "gptq_gate": {
        "cells": {"gate_base_gptq_minus_rtn_orig": pair("orig_rkw4", "gq_orig"),
                  "gate_ins_gptq_minus_rtn_orig": pair("iorig_rkw4", "gqi_orig"),
                  "base_gptq_minus_rtn_dist": pair("kd_rkw4", "gq_dist"),
                  "ins_gptq_minus_rtn_dist": pair("idist_rkw4", "gqi_dist")},
    },
}


def macro_diff(cell):
    rows = []
    for k in cell.keys:
        v = 0.0
        for o, d, _, _ in cell.draws:
            ro, rd = o["rows"][k], d["rows"][k]
            v += rd["all_passed"] / rd["all_total"] - ro["all_passed"] / ro["all_total"]
        rows.append(v / len(cell.draws))
    return rows


def arm_rate(cell, pos, idx):
    num = sum(sum(dr[pos]["rows"][cell.keys[i]]["first"] for dr in cell.draws) for i in idx)
    den = sum(cell.total[i] * len(cell.draws) for i in idx)
    return 100 * num / den


report = {}
for name, spec in SPECS.items():
    (LOGS / f"revision_spec_{name}.json").write_text(json.dumps(spec, indent=1))
    res = ra.analyse(spec, ROOT)
    cells = {n: ra.Cell(n, c["draws"], ROOT) for n, c in spec["cells"].items()}
    idxs = ra.resample_indices(len(next(iter(cells.values())).keys))
    boots = {n: [c.gap(ix) for ix in idxs] for n, c in cells.items()}
    for n, c in cells.items():
        out = res["cells"][n]
        se = statistics.pstdev(boots[n])
        out["bootstrap_se"] = se
        out["mde_2p8se"] = 2.8 * se
        md = macro_diff(c)
        mb = sorted(100 * sum(md[i] for i in ix) / len(ix) for ix in idxs)
        mlo, mhi = ra.percentile(mb, 0.025), ra.percentile(mb, 0.975)
        out["macro_all_samples"] = {"gap_pts": 100 * sum(md) / len(md), "ci": [mlo, mhi], "label": ra.label(mlo, mhi)}
        rng = range(len(c.keys))
        out["arm_first_sample_rate"] = {"original_slot": arm_rate(c, 0, rng), "distilled_slot": arm_rate(c, 1, rng)}
        orate = sorted(arm_rate(c, 0, ix) for ix in idxs)
        out["original_slot_rate_ci"] = [ra.percentile(orate, 0.025), ra.percentile(orate, 0.975)]
    ref = spec.get("reference")
    for n in spec.get("interaction", []):
        diffs = [r - x for r, x in zip(boots[ref], boots[n])]
        se = statistics.pstdev(diffs)
        res["cells"][n]["interaction"]["bootstrap_se"] = se
        res["cells"][n]["interaction"]["mde_2p8se"] = 2.8 * se
    (LOGS / f"revision_{name}.json").write_text(json.dumps(res, indent=2))
    report[name] = res
    print(f"=== {name}")
    for n, c in res["cells"].items():
        m = c["macro_all_samples"]
        a = c["arm_first_sample_rate"]
        print(f"  {n:<32} {c['gap_test_rate_pts']:+6.2f} [{c['ci'][0]:+6.2f}, {c['ci'][1]:+6.2f}] {c['label']:<12}"
              f" MDE {c['mde_2p8se']:.2f} | solved {c['gap_solved_problems']:+.2f} [{c['ci_solved'][0]:+.2f}, {c['ci_solved'][1]:+.2f}]"
              f" | macro {m['gap_pts']:+.2f} [{m['ci'][0]:+.2f}, {m['ci'][1]:+.2f}] {m['label']}"
              f" | arms {a['original_slot']:.2f} -> {a['distilled_slot']:.2f} (orig CI {c['original_slot_rate_ci'][0]:.2f}-{c['original_slot_rate_ci'][1]:.2f})")
        p = c["pooled"]
        print(f"  {'':<32} pass@1 {p['original']['pass_at_1']:.4f}->{p['distilled']['pass_at_1']:.4f}"
              f" pass@5 {p['original']['pass_at_5']:.4f}->{p['distilled']['pass_at_5']:.4f}"
              f" allrate {p['original']['test_rate_all_samples']:.4f}->{p['distilled']['test_rate_all_samples']:.4f}")
        if "interaction" in c:
            it = c["interaction"]
            print(f"    interaction ref-cell {it['reference_minus_cell']:+.2f} [{it['ci'][0]:+.2f}, {it['ci'][1]:+.2f}]"
                  f" {it['label']} MDE {it['mde_2p8se']:.2f}")
        if "retention_bound" in c:
            print(f"    retention {c['retention_bound']}")
