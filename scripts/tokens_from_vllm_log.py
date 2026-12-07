import re
import sys

pat = re.compile(r"Processed prompts: 100%\|[^|]*\| (\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<[^,]*, [^,]*, est\. speed input: ([\d.]+) toks/s, output: ([\d.]+) toks/s\]")
for path in sys.argv[1:]:
    text = open(path, errors="replace").read().replace("\r", "\n")
    calls = {}
    for m in pat.finditer(text):
        if m.group(1) != m.group(2):
            continue
        h, mi, se = int(m.group(3) or 0), int(m.group(4)), int(m.group(5))
        secs = h * 3600 + mi * 60 + se
        calls[(secs, m.group(6), m.group(7))] = float(m.group(7)) * secs
    prompts = 1140
    print(path.split("/")[-1].ljust(36), "calls", len(calls), "tokens_per_sample %.0f" % (sum(calls.values()) / prompts))
