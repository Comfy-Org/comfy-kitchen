#!/usr/bin/env bash
# Build the halo wheel: upstream source, pip ROCm 10.3 SDK, gfx1150/1151/1152.
#
# Upstream's CI compiles the HIP kernels with the ROCm named in
# .github/workflows/build-wheels.yml (7.2.4 as of v0.2.44); its register
# allocator spills sol_exact_kernel on gfx1100/1101/1151 and that costs ~37%
# of a sol_attn call on Strix Halo. The same sources compiled with the 10.3
# SDK ship zero spills. See FORK.md; gate every build with tools/wheel_spill_check.py.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=${VENV:-../.venv}
SDK_VERSION=${SDK_VERSION:-10.3.0rc0}
SDK_INDEX=${SDK_INDEX:-https://rc.repo.amd.com/rocm/whl-next/}
TN=${TN:-tn1}                       # fork revision label; bump per published wheel
# Consumers get upstream's full list from architectures.json (gfx1030..gfx1201).
# It must be passed explicitly: leaving --hip-archs unset makes the HIP CMake fall
# back to host-arch detection, which on a GPU-less build machine emits one gfx1150
# target and a deceptively green gate. Set ARCHS=gfx1151;... for a quick dev build.
ARCHS=${ARCHS:-$("$VENV/bin/python" -c "import json;g=json.load(open('comfy_kitchen/backends/hip/architectures.json'));print(';'.join(sum(g.values(),[])))")}

command -v uv >/dev/null || { echo "uv required"; exit 1; }
# setup.py finds the toolchain through the rocm-sdk wheels of the running
# interpreter (python -m rocm_sdk path --root). That entry point lives in the
# pure-python `rocm` meta wheel, NOT in core/devel — all three are needed.
uv pip install --python "$VENV/bin/python" --no-deps \
  "rocm==$SDK_VERSION" "rocm-sdk-core==$SDK_VERSION" "rocm-sdk-devel==$SDK_VERSION" \
  --index-url "$SDK_INDEX" --prerelease=allow

COMFY_KITCHEN_LOCAL_VERSION="rocm10.3.0.$TN" \
  "$VENV/bin/python" setup.py bdist_wheel build_ext --no-cuda --hip "--hip-archs=$ARCHS"

wheel=$(ls -t dist/*+rocm10.3.0.*.whl | head -1)
echo "built: $wheel"
"$VENV/bin/python" tools/wheel_spill_check.py "$wheel" \
  --baseline tools/spill_baseline_0.2.42.json \
  --exceptions tools/spill_exceptions.json
