#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ -n "${PYTHONOPTIMIZE:-}" ]; then
  echo "Refusing to run with PYTHONOPTIMIZE=${PYTHONOPTIMIZE}" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Verify -O refusal explicitly
set +e
python3 -O scripts/verify_consistency.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/verify_consistency.py >/dev/null 2>&1
RC_OPT=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_OPT" -ne 2 ]; then
  echo "Optimization refusal gate failed: RC_O=$RC_O RC_OPT=$RC_OPT" >&2
  exit 1
fi

echo "=== 1. Running Theorems 1-4 and Theorem 5 dynamic literature audit ==="
python3 scripts/prove_theorem_1.py
python3 scripts/prove_theorem_2.py
python3 scripts/prove_theorem_3.py
python3 scripts/prove_theorem_4.py
python3 scripts/audit_literature.py

echo "=== 2. Compiling and running zero-warning ISO C++17 cross-check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/verify_pc2346 cpp/verify_pc2346.cpp -lm
./cpp/verify_pc2346

echo "=== 3. Running master consistency checker ==="
python3 scripts/verify_consistency.py

echo "=== 4. Running manifest SHA-256 verification ==="
python3 - <<'EOF'
import hashlib, json, os, sys
with open("manifest.json") as f:
    m = json.load(f)
files = m["files"]
assert len(files) >= 10, "Manifest unexpectedly small"
for rel, exp in sorted(files.items()):
    if not os.path.isfile(rel):
        sys.stderr.write(f"Missing manifest file: {rel}\n")
        sys.exit(1)
    h = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    if h != exp:
        sys.stderr.write(f"SHA-256 mismatch for {rel}: {h} != {exp}\n")
        sys.exit(1)
print(f"MANIFEST PASS: {len(files)} files verified.")
EOF

echo "=== 5. Running 35-test adversarial tamper suite ==="
python3 tests/test_tamper.py

echo "=== 6. Bytecode & leak hygiene check ==="
PYC_COUNT=$(python3 -c '
import os
c = 0
for r, ds, fs in os.walk("."):
    if ".git" in r.split(os.sep):
        continue
    for f in fs:
        if f.endswith(".pyc") or f.endswith(".pyo"):
            c += 1
    if "__pycache__" in ds:
        c += 1
print(c)
')
echo "PYC_COUNT=$PYC_COUNT"
test "$PYC_COUNT" -eq 0

LEAK_HITS=$(python3 -c '
import os, re
pats = [r"answer_keys", r"/global/homes/", r"/pscratch/sd/", r"OPENPHYSICS-BENCH CANARY", r"BEGIN .*PRIVATE KEY", r"ghp_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}"]
rx = re.compile("|".join(pats))
hits = 0
for r, ds, fs in os.walk("."):
    if ".git" in r.split(os.sep):
        continue
    for f in fs:
        if f.endswith((".pdf", ".tex", ".png", ".jpg")):
            print("FORBIDDEN_BINARY:", os.path.join(r, f))
            hits += 1
            continue
        p = os.path.join(r, f)
        if f == "verify_pc2346" or f == "verify.sh":
            continue
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        for m in rx.finditer(txt):
            print("LEAK:", p, m.group(0))
            hits += 1
print(hits)
' | tail -n 1)
echo "LEAK_HITS=$LEAK_HITS"
test "$LEAK_HITS" -eq 0

echo "ALL GATES PASS (PC-2346)."
