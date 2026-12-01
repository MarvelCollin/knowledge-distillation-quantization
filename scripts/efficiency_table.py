import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time

PROMPTS = [
    "Write a Python function that returns the nth Fibonacci number using dynamic programming.",
    "Write a Python function that checks whether a given string is a valid palindrome, "
    "ignoring non-alphanumeric characters.",
    "Write a Python function that finds the longest common subsequence of two strings.",
    "Write a Python function that merges two sorted linked lists into one sorted linked list.",
] * 6

def dir_size_gb(path):
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / 1024 ** 3
    total = sum(f.stat().st_size for f in p.rglob("*.safetensors"))
    return total / 1024 ** 3

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--num-prompts", type=int, default=len(PROMPTS),
                    help="1 measures single-request latency; the default is the batch profile")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    prompts = PROMPTS[: args.num_prompts]

    from vllm import LLM, SamplingParams

    disk_gb = dir_size_gb(args.model)

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.85, trust_remote_code=True)

    params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.max_new_tokens,
                            ignore_eos=True, seed=1234)
    llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=32, ignore_eos=True),
                 use_tqdm=False)
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        times.append(time.perf_counter() - t0)
    elapsed = sorted(times)[len(times) // 2]

    n_out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    toks_per_sec = n_out_tokens / elapsed

    print()
    print(f"=== efficiency: {args.tag} ({args.model}) ===")
    print(f"  on-disk safetensors size        : {disk_gb:.2f} GB")
    print(f"  weights VRAM                    : see the model loading line in the vLLM log above")
    print(f"  batch: {len(prompts)} prompts, {n_out_tokens} output tokens, median {elapsed:.2f}s "
          f"of {args.repeats} runs after warmup ({', '.join(f'{t:.2f}' for t in times)})")
    print(f"  per-request decode speed       : {n_out_tokens / len(prompts) / elapsed:.1f} tok/s")
    print(f"  aggregate throughput             : {toks_per_sec:.0f} tok/s")

if __name__ == "__main__":
    main()
