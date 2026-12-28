# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Optional Apple Silicon CPU/LLVM demo for Sionna RT.

Requires installing full ``sionna==2.2.1`` (not ``sionna-no-rt``) in a
separate environment so the main project install stays lightweight.
"""

from __future__ import annotations

import importlib.util
import sys


def main() -> int:
    if importlib.util.find_spec("sionna.rt") is None:
        print(
            "sionna.rt is not installed in this environment.\n"
            "To try CPU/LLVM ray tracing separately on macOS, create a scratch venv and run:\n"
            "  python3.12 -m venv .venv-rt && .venv-rt/bin/pip install 'sionna==2.2.1'\n"
            "  .venv-rt/bin/python experiments/sionna_rt_llvm_demo.py"
        )
        return 0

    import mitsuba as mi

    # Force Mitsuba/Dr.Jit onto the CPU LLVM backend instead of CUDA on macOS.
    mi.set_variant("llvm_ad_mono_polarized")
    from sionna.rt import PathSolver, Receiver, Transmitter, load_scene

    scene = load_scene()  # empty built-in scene for a fast smoke test
    scene.tx_array = scene.tx_array
    scene.rx_array = scene.rx_array
    scene.add(Transmitter(name="tx", position=[0.0, 0.0, 10.0]))
    scene.add(Receiver(name="rx", position=[20.0, 0.0, 1.5]))

    solver = PathSolver()
    paths = solver(scene, max_depth=1)
    print(f"LLVM RT smoke test complete on variant={mi.variant()} | paths={paths}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
