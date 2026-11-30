import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analyze_weight_quant import PROJ_TYPES, load_tensor, quant_survival

SQRT12 = math.sqrt(12.0)


def weight_map(repo: str) -> dict:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        index = hf_hub_download(repo, "model.safetensors.index.json")
        return json.loads(Path(index).read_text())["weight_map"]
    except EntryNotFoundError:
        from safetensors import safe_open
        single = hf_hub_download(repo, "model.safetensors")
        with safe_open(single, framework="pt") as f:
            return {name: "model.safetensors" for name in f.keys()}


def projection_names(wmap: dict) -> list:
    names = [
        n for n in wmap
        if n.startswith("model.layers.") and n.endswith(".weight") and n.split(".")[-2] in PROJ_TYPES
    ]
    return sorted(names, key=lambda n: (int(n.split(".")[2]), n.split(".")[-2]))


class ShardCache:
    def __init__(self, repo: str, wmap: dict, names: list, keep: bool):
        self.repo, self.wmap, self.keep = repo, wmap, keep
        self.remaining = {}
        for n in names:
            self.remaining[wmap[n]] = self.remaining.get(wmap[n], 0) + 1
        self.paths, self.fresh = {}, set()

    def path(self, name: str) -> Path:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache

        shard = self.wmap[name]
        if shard not in self.paths:
            cached = try_to_load_from_cache(self.repo, shard)
            p = hf_hub_download(self.repo, shard)
            if not isinstance(cached, str):
                self.fresh.add(shard)
            self.paths[shard] = Path(p)
        return self.paths[shard]

    def done(self, name: str) -> None:
        shard = self.wmap[name]
        self.remaining[shard] -= 1
        if self.remaining[shard] == 0 and not self.keep and shard in self.fresh:
            blob = self.paths[shard].resolve()
            os.remove(blob)
            self.paths[shard].unlink(missing_ok=True)


def mean(v: list) -> float:
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def summarise(acc: dict, bits: list) -> dict:
    kd_rel = mean(acc["kd_delta_rel"])
    out = {"n_layers": len(acc["kd_delta_rel"]), "kd_delta_rel": kd_rel}
    for b in bits:
        noise = mean(acc[b]["noise_rel"])
        out[f"w{b}"] = {
            "noise_rel": noise,
            "kd_cos": mean(acc[b]["kd_cos"]),
            "frac_erased": mean(acc[b]["frac_erased"]),
            "step_fraction": kd_rel / (SQRT12 * noise) if noise > 0 else float("nan"),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Update size against quantization step for a public base/distilled pair, "
                    "streamed shard by shard so models larger than the free disk can be measured. "
                    "Same quantizer and per-layer quantities as analyze_weight_quant.py and cos_ladder.py.")
    ap.add_argument("--original", required=True)
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--keep", action="store_true", help="Keep downloaded shards instead of deleting them.")
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--expect", default=None,
                    help="JSON file from analyze_weight_quant.py for the same pair; fail if the means differ.")
    args = ap.parse_args()

    omap, dmap = weight_map(args.original), weight_map(args.distilled)
    names = projection_names(omap)
    missing = [n for n in names if n not in dmap]
    if missing:
        raise SystemExit(f"{len(missing)} tensors missing from --distilled, e.g. {missing[:3]}")
    if args.max_layers:
        names = names[: args.max_layers]

    ocache = ShardCache(args.original, omap, names, args.keep)
    dcache = ShardCache(args.distilled, dmap, names, args.keep)
    acc = {"kd_delta_rel": []}
    for b in args.bits:
        acc[b] = {"noise_rel": [], "kd_cos": [], "frac_erased": []}

    print(f"{args.original} -> {args.distilled}: {len(names)} projection weights, group-{args.group_size}", flush=True)
    for i, name in enumerate(names):
        wo = load_tensor(ocache.path(name), name).float()
        wd = load_tensor(dcache.path(name), name).float()
        if wo.shape != wd.shape:
            raise SystemExit(f"shape mismatch on {name}: {tuple(wo.shape)} vs {tuple(wd.shape)}")
        base = wo.pow(2).sum().sqrt().item()
        acc["kd_delta_rel"].append((wd - wo).pow(2).sum().sqrt().item() / base if base > 0 else float("nan"))
        for b in args.bits:
            g = args.group_size if args.group_size else (128 if b == 4 else 0)
            s = quant_survival(wo, wd, b, g)
            for k in acc[b]:
                acc[b][k].append(s.get(k, float("nan")))
        del wo, wd
        ocache.done(name)
        dcache.done(name)
        if (i + 1) % 28 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)

    summary = summarise(acc, args.bits)
    print(json.dumps(summary, indent=2))

    if args.expect:
        ref = json.loads(Path(args.expect).read_text())["summary"]["means"]
        checks = [("kd_delta_rel", summary["kd_delta_rel"], ref["kd_delta_rel"])]
        if 4 in args.bits and args.group_size == 128:
            checks += [("w4_noise_rel", summary["w4"]["noise_rel"], ref["w4_noise_rel"]),
                       ("w4_kd_cos", summary["w4"]["kd_cos"], ref["w4_kd_cos"])]
        for label, got, want in checks:
            if not math.isclose(got, want, rel_tol=1e-4):
                raise SystemExit(f"MISMATCH {label}: got {got}, reference {want}")
        print(f"matches {args.expect} on {', '.join(c[0] for c in checks)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "original": args.original, "distilled": args.distilled,
        "group_size": args.group_size, "summary": summary,
    }, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
