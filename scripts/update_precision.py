import argparse
import glob
import json
import os

import torch
from safetensors import safe_open


def shard_paths(model):
    if os.path.isdir(model):
        root = model
    else:
        cache = os.path.expanduser("~/.cache/huggingface/hub")
        snaps = glob.glob(os.path.join(cache, "models--" + model.replace("/", "--"), "snapshots", "*"))
        if not snaps:
            snaps = glob.glob(os.path.join("/root/.cache/huggingface/hub", "models--" + model.replace("/", "--"), "snapshots", "*"))
        root = sorted(snaps)[-1]
    return sorted(glob.glob(os.path.join(root, "*.safetensors")))


def tensors(model):
    out = {}
    for path in shard_paths(model):
        handle = safe_open(path, framework="pt")
        for name in handle.keys():
            if name.endswith("proj.weight"):
                out[name] = (path, name)
    return out


def load(ref):
    path, name = ref
    with safe_open(path, framework="pt") as handle:
        return handle.get_tensor(name)


def main():
    ap = argparse.ArgumentParser(description="How much of a bf16-trained update is exactly zero, by weight magnitude.")
    ap.add_argument("--original", required=True)
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    orig, dist = tensors(args.original), tensors(args.distilled)
    names = sorted(set(orig) & set(dist))
    edges = [0.0, 2 ** -12, 2 ** -10, 2 ** -8, 2 ** -6, 2 ** -4, float("inf")]
    bins = [{"lo": edges[i], "hi": edges[i + 1], "count": 0, "unchanged": 0} for i in range(len(edges) - 1)]
    total = unchanged = 0
    for name in names:
        w = load(orig[name]).float()
        d = load(dist[name]).float()
        same = d == w
        mag = w.abs()
        total += w.numel()
        unchanged += int(same.sum())
        for b in bins:
            sel = (mag >= b["lo"]) & (mag < b["hi"])
            b["count"] += int(sel.sum())
            b["unchanged"] += int((same & sel).sum())
    for b in bins:
        b["fraction_unchanged"] = b["unchanged"] / b["count"] if b["count"] else None
        b["share_of_weights"] = b["count"] / total
    result = {"layers": len(names), "weights": total, "fraction_unchanged": unchanged / total, "by_magnitude": bins}
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps({"layers": len(names), "fraction_unchanged": result["fraction_unchanged"]}))
    for b in bins:
        print("|w| in [%.2e, %.2e): %5.1f%% of weights, %5.1f%% unchanged" % (b["lo"], b["hi"], 100 * b["share_of_weights"], 100 * (b["fraction_unchanged"] or 0)))


if __name__ == "__main__":
    main()
