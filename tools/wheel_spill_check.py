#!/usr/bin/env python
"""Register-allocation gate for a built wheel: no kernel may start spilling.

The reason this fork exists: upstream's CI wheels are compiled with the ROCm named
in build-wheels.yml, and a register allocator's luck per gfx target is worth up to
37 % of Strix Halo's sol_attn (see FORK.md). Source review cannot see that; the AMDGPU
metadata inside the code objects can. This script reads every kernel's VGPR/SGPR
spill counts out of a wheel (or a bare _C.abi3.so) and fails the build on kernels
that spill where the approved baseline did not — same-source rebuilds must not
regress, and upstream bumps get checked against the shipped floor.

    python tools/wheel_spill_check.py dist/comfy_kitchen-*.whl \
        --baseline tools/spill_baseline_0.2.42.json \
        --exceptions tools/spill_exceptions.json [--arch gfx1151] [--json out.json]

Needs llvm-readelf from the rocm-sdk wheel (the one torch ships); run it with the
same interpreter that builds.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ELF64 = re.compile(rb"\x7fELF\x02\x01\x01")
AMDGPU = b"\xe0\x00"  # e_machine == 224


def llvm_readelf() -> Path:
    hits = sorted(Path(sys.prefix).glob(
        "lib/python*/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-readelf"))
    if hits:
        return hits[-1]
    hits = sorted(Path(sys.prefix).glob("Lib/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-readelf.exe"))
    if hits:
        return hits[-1]
    raise SystemExit("llvm-readelf not found in this interpreter's rocm-sdk wheel")


def code_objects(wheel_or_so: Path):
    if wheel_or_so.suffix == ".whl":
        with zipfile.ZipFile(wheel_or_so) as zf:
            so = next(n for n in zf.namelist()
                      if re.search(r"backends/hip/_C\.abi3\.(so|pyd)$", n))
            data = zf.read(so)
    else:
        data = wheel_or_so.read_bytes()
    starts = [m.start() for m in ELF64.finditer(data)] + [len(data)]
    seen = set()
    for a, b in itertools.pairwise(starts):
        blob = data[a:b]
        if blob[18:20] != AMDGPU:
            continue
        h = hashlib.sha1(blob).hexdigest()
        if h not in seen:
            seen.add(h)
            yield blob


def spill_map(binary: Path, readelf: Path, tmp: Path) -> dict:
    """arch -> kernel name -> [vgpr_spill, sgpr_spill], only kernels that spill
    in *every* instance of that name.

    SOL_HEAD_DIM is a macro: the hd64/96/128/256 library targets compile the
    same sources with different -D, producing code objects whose kernels share
    one mangled name while the runtime dispatches a single instance per head
    dim. Fold with min across instances (zeroes included) so a head dim nobody
    dispatches cannot fail the gate for a clean one — full per-instance detail
    lives in the --json output.
    """
    out: dict[str, dict[str, list[int]]] = {}
    for blob in code_objects(binary):
        tmp.write_bytes(blob)
        head = subprocess.run([readelf, "-h", str(tmp)], capture_output=True, text=True).stdout
        m = re.search(r"gfx[0-9a-z]+", head)
        if not m:
            continue
        arch = m.group()
        notes = subprocess.run([readelf, "-n", str(tmp)], capture_output=True, text=True).stdout
        for ch in re.split(r"\n(?=  - \.args)", notes):
            nm = re.search(r"\.name:\s*(\S+)", ch)
            if not nm:
                continue
            v = int((re.search(r"\.vgpr_spill_count:\s*(\d+)", ch) or [0, "0"])[1])
            s = int((re.search(r"\.sgpr_spill_count:\s*(\d+)", ch) or [0, "0"])[1])
            per = out.setdefault(arch, {})
            cur = per.get(nm.group(1))
            per[nm.group(1)] = [v, s] if cur is None else [min(cur[0], v), min(cur[1], s)]
    for per in out.values():
        for name in [k for k, (v, s) in per.items() if not (v or s)]:
            del per[name]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wheel", type=Path)
    ap.add_argument("--baseline", type=Path, help="spill map of the approved floor (JSON)")
    ap.add_argument("--exceptions", type=Path, help="known-accepted spills with ceilings (JSON)")
    ap.add_argument("--arch", action="append", help="limit to these archs (default: baseline's)")
    ap.add_argument("--require-all-baseline-archs", action="store_true",
                    help="fail if the wheel contains no code objects for a baseline arch "
                         "(catches a build silently emitting fewer targets; CI mode)")
    ap.add_argument("--json", type=Path, help="also write the measured spill map here")
    a = ap.parse_args()

    readelf = llvm_readelf()
    tmp = Path(tempfile.gettempdir()) / "wheel_spill_check.elf"
    got = spill_map(a.wheel, readelf, tmp)
    if a.json:
        a.json.write_text(json.dumps(got, indent=2, sort_keys=True))
    if not a.baseline:
        for arch in sorted(got):
            print(f"{arch}: {len(got[arch])} spilling kernels")
        return

    base = json.loads(a.baseline.read_text())
    exc = json.loads(a.exceptions.read_text()) if a.exceptions else []
    if a.require_all_baseline_archs and not a.arch:
        missing = sorted(set(base) - set(got))
        if missing:
            raise SystemExit(f"wheel has no code objects for: {', '.join(missing)}")
    archs = a.arch or sorted(set(base) & set(got))
    failures = []
    for arch in archs:
        b, g = base.get(arch, {}), got.get(arch, {})
        for name, (v, s) in sorted(g.items()):
            cap = b.get(name, [0, 0])
            why = None
            for e in exc:
                if e["name_substr"] in name:
                    cap = [max(cap[0], e["max_v"]), max(cap[1], e["max_s"])]
                    why = e["reason"]
                    break
            if v > cap[0] or s > cap[1]:
                failures.append(f"{arch}: {name[:72]} spills v{v}/s{s}, allowed v{cap[0]}/s{cap[1]}"
                                + (f" (exception: {why})" if why else ""))
    if failures:
        print("\n".join(failures))
        raise SystemExit(f"spill gate FAILED: {len(failures)} kernel(s) above baseline")
    print(f"spill gate passed on {', '.join(archs)} "
          f"({sum(len(got.get(x, ())) for x in archs)} kernels spill within baseline+exceptions)")


if __name__ == "__main__":
    main()
