# Experiments

Standalone experiments kept separate from the lightweight `sionna-no-rt` core install:

- `sionna_rt_llvm_demo.py` — small Sionna RT smoke test using Mitsuba/Dr.Jit's CPU LLVM backend (`llvm_ad_mono_polarized`) on Apple Silicon. Run it in a separate virtual environment so the main `.venv` stays fast and minimal:

```bash
python3.12 -m venv .venv-rt
.venv-rt/bin/pip install 'sionna==2.2.1'
.venv-rt/bin/python experiments/sionna_rt_llvm_demo.py
```

For large ray-tracing scenes, use a CUDA-enabled NVIDIA GPU (or Google Colab) rather than local CPU LLVM.
