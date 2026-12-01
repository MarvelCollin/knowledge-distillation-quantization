import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from analyze_weight_quant import load_tensor, resolve, tensor_index
from quantize_int8 import int_roundtrip_

PARAM_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point", "weight_g_idx")
COPY = ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "tokenizer.model", "vocab.json", "merges.txt", "special_tokens_map.json")


def unpack(packed: torch.Tensor, bits: int, shape: list) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    return unpack_from_int32(packed, bits, torch.Size(shape)).to(torch.int32)


def quantile(sorted_vals: torch.Tensor, q: float) -> float:
    return sorted_vals[min(int(q * (len(sorted_vals) - 1)), len(sorted_vals) - 1)].item()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare a compressed-tensors round-to-nearest checkpoint with the simulated quantizer "
                    "of quantize_int8.py on the same source weights, and optionally write the "
                    "checkpoint's dequantized bf16 twin.")
    ap.add_argument("--source", required=True, help="bf16 checkpoint the compressed one was made from")
    ap.add_argument("--compressed", required=True, help="compressed-tensors pack-quantized checkpoint dir")
    ap.add_argument("--twin-out", default=None, help="write the dequantized bf16 twin here")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    comp = Path(args.compressed)
    cfg = json.loads((comp / "config.json").read_text())
    wcfg = cfg["quantization_config"]["config_groups"]["group_0"]["weights"]
    bits = wcfg["num_bits"]
    if not (wcfg["symmetric"] and wcfg["strategy"] in ("group", "channel")):
        raise SystemExit(f"expected a symmetric group or channel scheme, got {wcfg}")
    group = wcfg["group_size"] if wcfg["strategy"] == "group" else 0
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    levels = qmax - qmin + 1

    src = tensor_index(resolve(args.source))
    cidx = tensor_index(comp)
    names = sorted(k[: -len("weight_packed")] for k in cidx if k.endswith("weight_packed"))
    if not names:
        raise SystemExit(f"{comp}: no packed weights found")

    w2 = err_real = err_sim = diff = 0.0
    n = same = 0
    ratios = []
    hist_real = torch.zeros(levels, dtype=torch.long)
    hist_sim = torch.zeros(levels, dtype=torch.long)
    twin = {}
    for name in names:
        shard = cidx[name + "weight_packed"]
        out_f, in_f = load_tensor(shard, name + "weight_shape").tolist()
        q = unpack(load_tensor(shard, name + "weight_packed"), bits, [out_f, in_f])
        if q.min().item() < qmin or q.max().item() > qmax:
            raise SystemExit(f"{name}: codes outside [{qmin}, {qmax}]")
        g = group or in_f
        scale = load_tensor(cidx[name + "weight_scale"], name + "weight_scale").float().reshape(out_f, in_f // g)
        real = (q.reshape(out_f, in_f // g, g).float() * scale.unsqueeze(-1)).reshape(out_f, in_f)
        real = real.to(torch.bfloat16)
        w = load_tensor(src[name + "weight"], name + "weight").float()
        sim = int_roundtrip_(w.clone(), bits, group).to(torch.bfloat16).float()
        wg = w.reshape(out_f, in_f // g, g)
        sim_scale = wg.abs().amax(dim=2).clamp(min=1e-8) / qmax
        sim_codes = (wg / sim_scale.unsqueeze(-1)).round().clamp(qmin, qmax).long()
        rf = real.float()
        w2 += w.pow(2).sum().item()
        err_real += (rf - w).pow(2).sum().item()
        err_sim += (sim - w).pow(2).sum().item()
        diff += (rf - sim).pow(2).sum().item()
        n += w.numel()
        same += (rf == sim).sum().item()
        ratios.append((scale / sim_scale).flatten())
        hist_real += torch.bincount((q - qmin).flatten().long(), minlength=levels)
        hist_sim += torch.bincount((sim_codes - qmin).flatten(), minlength=levels)
        if args.twin_out:
            twin[name + "weight"] = real

    r = torch.sort(torch.cat(ratios)).values
    res = {
        "source": args.source, "compressed": str(comp), "bits": bits, "group_size": group,
        "linear_layers": len(names), "weights": n,
        "rel_err_real": math.sqrt(err_real / w2), "rel_err_sim": math.sqrt(err_sim / w2),
        "rel_diff_real_vs_sim": math.sqrt(diff / w2), "frac_identical": same / n,
        "scale_ratio_real_over_sim": {"p05": quantile(r, 0.05), "median": quantile(r, 0.5),
                                      "p95": quantile(r, 0.95)},
        "code_min": qmin, "code_hist_real": hist_real.tolist(), "code_hist_sim": hist_sim.tolist(),
        "levels_used_real": int((hist_real > 0).sum()), "levels_used_sim": int((hist_sim > 0).sum()),
    }
    if not res["rel_err_real"] < 2 * res["rel_err_sim"] + 1e-3:
        raise SystemExit(f"real error far above simulated error, unpacking is suspect: {res}")

    if args.twin_out:
        from safetensors import safe_open
        from safetensors.torch import save_file
        out = Path(args.twin_out)
        out.mkdir(parents=True, exist_ok=True)
        for k, shard in cidx.items():
            if k.split(".")[-1] in PARAM_SUFFIXES:
                continue
            with safe_open(shard, framework="pt") as f:
                twin[k] = f.get_tensor(k)
        save_file(twin, str(out / "model.safetensors"), metadata={"format": "pt"})
        tcfg = dict(cfg)
        tcfg.pop("quantization_config")
        (out / "config.json").write_text(json.dumps(tcfg, indent=2))
        for fname in COPY:
            if (comp / fname).exists():
                shutil.copy(comp / fname, out / fname)
        res["twin"] = str(out)

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("code_hist")}, indent=2))


if __name__ == "__main__":
    main()
