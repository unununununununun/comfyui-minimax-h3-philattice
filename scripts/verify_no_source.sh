#!/bin/bash
# Verify that this checkout ships no decoder source and that the compiled decoders contain no source-like strings.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FAIL=0
echo "== source files that must not exist =="
bad=$(find "$ROOT" -path "$ROOT/.git" -prune -o \( -name "*.cpp" -o -name "*.cc" -o -name "*.metal" -o -name "*.mm" -o -name "*.hpp" -o -name "decoder_build" -o -name "build_scales*" -o -name "build_lowbit*" -o -name "*quantiz*" -o -name "*encoder_pack*" \) -print)
if [ -n "$bad" ]; then echo "$bad"; echo "FAIL: source/private files present"; FAIL=1; else echo "none"; fi
echo "== strings inside the compiled decoders =="
for D in "$ROOT/h3mlx/_decoder" "$ROOT/h3mlx/_decoder_lb"; do
  [ -d "$D" ] || { echo "missing $D"; FAIL=1; continue; }
  for pat in gecko cashback phi-lattice phi_lattice hadamard codebook stream1 stream2 bf16_rne "clamp(rint" "cb1\[" "16.0f \* ws"; do
    n=$( { strings -n 4 "$D"/*.metallib; strings -n 4 "$D"/*.so; } | grep -c -- "$pat" || true )
    [ "$n" -gt 0 ] && { printf "%s: %-16s hits=%s\n" "$(basename "$D")" "$pat" "$n"; FAIL=1; }
  done
  if strings -n 8 "$D"/*.metallib | grep -iE "kernel void|device const|for *\(|float v\[|= as_type" | head -3 | grep -q .; then
    echo "$(basename "$D"): readable Metal source lines found"; FAIL=1
  fi
done
[ "$FAIL" -eq 0 ] && echo "PASS: no decoder source found" || { echo "FAIL"; exit 1; }
