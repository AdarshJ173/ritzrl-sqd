"""Rebuild a results file from the '@@TAG i/n chunk' lines that run_matrix.py prints to a pod log.

  python scripts/decode_dump.py TAG log.txt out.json
"""
import sys, re, gzip, base64

tag, log, out = sys.argv[1:4]
parts, total = {}, None
for line in open(log):
    m = re.search(rf"@@{tag} (\d+)/(\d+) (\S+)", line)
    if m:
        parts[int(m[1])] = m[3]; total = int(m[2])
if total is None or len(parts) != total:
    sys.exit(f"incomplete: {len(parts)} of {total} chunks")
open(out, "wb").write(gzip.decompress(base64.b64decode("".join(parts[i] for i in range(total)))))
print(f"wrote {out} from {total} chunks")
