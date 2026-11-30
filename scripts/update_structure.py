import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from analyze_weight_quant import linear_weights, load_tensor, resolve, tensor_index

RANKS = (8, 16, 32, 64)
SPARSE = (0.01, 0.05, 0.10)


def layer_stats(delta: torch.Tensor, base_norm: float) -> dict:
    m, n = delta.shape
    total = delta.pow(2).sum().item()
    sv2 = torch.linalg.svdvals(delta).pow(2)
    cum = torch.cumsum(sv2, 0)
    rank = {r: (cum[min(r, len(cum)) - 1].item() / total if total > 0 else float("nan")) for r in RANKS}
    flat = delta.reshape(-1).pow(2)
    srt = torch.sort(flat, descending=True).values
    csum = torch.cumsum(srt, 0)
    sparse = {}
    for f in SPARSE:
        k = max(1, int(round(f * flat.numel())))
        sparse[f] = csum[k - 1].item() / total if total > 0 else float("nan")
    return {
        "shape": [m, n],
        "update_rel": math.sqrt(total) / base_norm if base_norm > 0 else float("nan"),
        "full_rank_energy": cum[-1].item() / total if total > 0 else float("nan"),
        "rank_energy": rank,
        "rank_bits_per_weight": {r: 16.0 * r * (m + n) / (m * n) for r in RANKS},
        "sparse_energy": sparse,
        "sparse_bits_per_weight": {f: f * (16 + math.ceil(math.log2(m * n))) for f in SPARSE},
    }


def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def weighted(layers, key_fn):
    w = [l["shape"][0] * l["shape"][1] for l in layers]
    return sum(a * b for a, b in zip(w, (key_fn(l) for l in layers))) / sum(w)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="How much of a fine-tuning update a low-rank or sparse residual would carry, and at what "
                    "cost in bits per weight, over all projection weights of a base/fine-tuned pair.")
    ap.add_argument("--original", required=True)
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--expect", default=None,
                    help="analyze_weight_quant.py JSON for the same pair; fail if the mean update size differs.")
    args = ap.parse_args()

    oidx, didx = tensor_index(resolve(args.original)), tensor_index(resolve(args.distilled))
    names = linear_weights(oidx)
    if args.max_layers:
        names = names[: args.max_layers]
    layers = []
    for i, name in enumerate(names):
        wo = load_tensor(oidx[name], name).float()
        wd = load_tensor(didx[name], name).float()
        rec = layer_stats(wd - wo, wo.pow(2).sum().sqrt().item())
        rec["name"] = name
        layers.append(rec)
        if (i + 1) % 28 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)

    for l in layers:
        assert abs(l["full_rank_energy"] - 1.0) < 1e-3, l["name"]

    summary = {
        "n_layers": len(layers),
        "update_rel_mean": mean([l["update_rel"] for l in layers]),
        "rank_energy_weighted": {r: weighted(layers, lambda l, r=r: l["rank_energy"][r]) for r in RANKS},
        "rank_bits_per_weight_weighted": {r: weighted(layers, lambda l, r=r: l["rank_bits_per_weight"][r]) for r in RANKS},
        "sparse_energy_weighted": {f: weighted(layers, lambda l, f=f: l["sparse_energy"][f]) for f in SPARSE},
        "sparse_bits_per_weight_weighted": {f: weighted(layers, lambda l, f=f: l["sparse_bits_per_weight"][f]) for f in SPARSE},
        "note": "energy = share of the squared Frobenius norm of the update; weighted means use parameter counts; "
                "bits per weight count a bf16 residual (rank-r factors, or values plus indices) per weight of the layer",
    }
    if args.expect:
        ref = json.loads(Path(args.expect).read_text())["summary"]["means"]["kd_delta_rel"]
        if not math.isclose(summary["update_rel_mean"], ref, rel_tol=1e-4):
            raise SystemExit(f"MISMATCH update_rel_mean {summary['update_rel_mean']} vs {ref}")
        print(f"update size matches {args.expect}")
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"original": args.original, "distilled": args.distilled,
                                          "summary": summary, "layers": layers}, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
