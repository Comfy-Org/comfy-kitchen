# comfy-kitchen — the `halo` build fork

This repository mirrors [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)
and ships rebuilt **HIP-only** wheels (Linux + Windows, upstream's full gfx list:
`gfx1030…gfx1201`) built with the pip ROCm SDK instead of the ROCm pinned in upstream CI.
It exists because the release wheels regress hard on RDNA3.5 and the fix is not a
source change; the same rebuild also lowers long-standing spills on the other gfx
targets, so the replacement is a net win fleet-wide.

## Why (2026-12, verified on 0.2.43/0.2.44)

Upstream CI compiles the HIP kernels with the ROCm pinned in
`.github/workflows/build-wheels.yml` (7.2.4 at v0.2.44). `sol_exact_kernel` (head_dim 128)
needs 238–249 of the 256 VGPR budget; the Spark-grouping rewrite (#367/#368, re-templatised
by #392/#398) spends the headroom, and the release allocator runs out on **gfx1100, gfx1101
and gfx1151 only**: the shipped wheels carry `vgpr=256, spill_v≈90–100` (≈350–430 B of
scratch per thread) there, zero spills everywhere else. On a 40-CU Halo part, where the
exact kernel runs at the memory budget, that is a uniform **1.37× slower `sol_attn`** at
every shape (measured 0.2.42 → 0.2.43: 254.7→348.9 ms at T=32256×56×128; ≈7% end-to-end on
a diffusion workload). The identical sources built with the pip ROCm 10.3 SDK (the wheel
torch itself ships) come out **zero spills on all gfx11 targets** and also clear most of
the long-standing spills in `int8_attention` (worst instantiation 708→98) and `int8_linear`
(fp8 variants).

## Branch model

- `main` — pure upstream mirror. Fast-forwarded to upstream tags, never carries a fork commit.
- `halo` — the fork mainline. Permanent patches, gfx115x work, and release points live here.
  Feature branches off `halo`, merge back by PR.
- Sync: merge `upstream/main` into `halo` at every release we adopt (`git merge`, never rebase
  commits that a published wheel was built from). Resolve by taking upstream; the fork deltas
  are listed in `git diff upstream/main..halo` and are meant to stay small.
- Releases: version label `+rocm10.3.0.tnN` (env `COMFY_KITCHEN_LOCAL_VERSION`, patch in
  `setup.py`), git tag `tnN` on the `halo` commit the wheel was built from.

## What the fork carries

1. `setup.py` — optional PEP 440 local version label (the only non-tool patch; 5 lines).
2. `tools/build_rocm103_wheel.sh` — local build with the pip SDK:
   `VENV=/path/to/venv tools/build_rocm103_wheel.sh`. Needs `uv`, fetches
   `rocm-sdk-{core,devel}==$SDK_VERSION` from the AMD next index, builds the full
   default gfx list (`ARCHS=gfx1151;…` narrows it for development), then runs the gate.
   `.github/workflows/build-halo-wheels.yml` is the CI form: tag `tnN` → Linux +
   Windows wheels → GitHub Release assets. Pull requests into `halo` build the same
   wheels as run artifacts (`wheels-linux`, `wheels-windows`; version label
   `+rocm10.3.0.g<sha>`): test those, not `build-wheels.yml`'s `*-cuda-hip` wheels,
   which upstream's pinned ROCm compiles. The gate is release-blocking on Linux only;
   on Windows it runs advisory (same device clang as Linux, host drift measured at
   +-2 SGPR) and its spill map is published as an artifact.
3. `tools/wheel_spill_check.py` + `tools/spill_baseline_0.2.42.json` +
   `tools/spill_exceptions.json` — the gate: reads VGPR/SGPR spill counts out of the built
   wheel's code objects and **fails if any kernel spills beyond the 0.2.42 floor plus
   documented exceptions**. This is what catches a future toolchain or upstream change doing
   to gfx1151 what 0.2.43 did; run it on every candidate wheel before publishing, and against
   new upstream wheels before adopting them. Spills are compared per kernel name as the
   minimum across code objects: `SOL_HEAD_DIM` is a macro, so the hd64/96/128/256 targets
   compile identical mangled names and the runtime dispatches one instance per head dim —
   a name passes as long as some instance is at least as clean as the floor (per-instance
   detail is in `--json`).
4. Future gfx115x work lands here as needed.

Accepted non-clean spots worth knowing: the head-dim **256** sol kernels (`sol_exact`,
`sol_token<2>`) spill on the Spark-group archs — a 0.2.44 addition that never existed at
the floor; hd64/96/128 instances are clean and hd128 is the only width consumers dispatch.

Known accepted deltas vs the floor (full text in `spill_exceptions.json`): `sol_route_kernel`
6v/15s (a 0.2 %-of-call kernel, upstream spills too); `EpiTensorwise` fp8 GEMM v233 — fp8 is
not dispatched on these parts and is being replaced by int8; `int8_attn_kernel` per-instance
drift within ±12 of the floor's own spills.

The wheel is **HIP-only** (`--no-cuda`); CUDA installs must keep using the upstream wheel.

## Consuming it

thenoise (and any ROCm consumer) installs the wheel from the GitHub Release URL on its ROCm
install path, e.g.

    uv pip install https://github.com/lemonade-sdk/comfy-kitchen/releases/download/tn1/comfy_kitchen-0.2.44+rocm10.3.0.tn1-<tags>.whl

and keeps `comfy-kitchen` pinned in pyproject as a floor, not an equality, so the fork wheel
wins at install time. A PEP 503 index (GitHub Pages) is the upgrade path if the URL string
becomes annoying across repos.
