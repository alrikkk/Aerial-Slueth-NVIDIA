# Your first NVIDIA 6G project: a wireless link lab

**Verdict, 9 December 2026:** Build a **Sionna Link Lab**, a small local web app that runs reproducible wireless-link experiments and plots how bit-error rate changes as signal quality changes. The core Sionna PHY simulation **ran on your M5 Mac's CPU**. NVIDIA's CUDA-accelerated Aerial RAN stack and the Aerial Omniverse Digital Twin compute service are **not local Mac projects**: they need supported NVIDIA GPU/Linux environments. This is a simulation inspired by 5G/6G research, not a working cellular network or a claim of 6G performance.

## The project

Make a Python API that accepts a modulation, a range of Eb/N0 values (signal energy per bit relative to noise), a bit count, and a random seed. It runs a Sionna PHY link simulation, saves the configuration and results locally, and returns error-rate curves for a simple browser dashboard. Add an uncoded QPSK/AWGN baseline first; then add 16-QAM and, if time permits, a coded case. Plot the theoretical QPSK curve beside the Monte Carlo result, label sample counts, and warn when too few errors are observed to estimate very low error rates reliably. A simple Node.js frontend and a Python service play to your backend experience; SQLite or JSON is enough, with Supabase optional rather than a dependency.

**Demo:** choose 0–8 dB, run the experiment, show the curve dropping as signal quality improves, compare QPSK and 16-QAM under clearly stated assumptions, then reopen the saved run with its seed and package versions. Include pytest checks for input limits, repeatability, theoretical sanity bounds, and API output. Put a 60-second demo and an honest limitations section in the repository README. This demonstrates Python, API design, testing, data visualization, and domain learning without waiting for expensive hardware or cloud access.

### Three-week plan

1. **Week 1 — prove the physics:** learn bits, QPSK, AWGN, Eb/N0 and BER; reproduce the CPU test below; implement a seeded sweep and verify against theory with statistical tolerances. Deliver a CLI and a chart.
2. **Week 2 — ship the backend:** wrap experiments in a Python API; validate and bound input sizes; store parameters, version, seed, bit count and results in SQLite; write pytest coverage. Deliver repeatable local runs and a documented API.
3. **Week 3 — make it demoable:** add a lightweight Node.js/browser interface with parameter controls and curves, compare QPSK and 16-QAM at equal Eb/N0, include clear units and modeling limitations, and record a demo. Only stretch to 5G LDPC coding if the baseline is solid and labels distinguish coded from uncoded runs.

## What runs where

| Tool | Your M5 Mac | GPU / cloud reality |
|---|---|---|
| **Sionna PHY** | **CPU tested below.** Python 3.11+ and PyTorch 2.9+; Sionna recommends Ubuntu, so this is a tested example rather than an NVIDIA blanket support promise. | CUDA GPU speeds up heavier work. A free Colab notebook is an optional later route, not required for the project. |
| **Sionna SYS** | CPU may be possible via PyTorch; **not tested here**. | More complex system-level studies can benefit from a GPU. |
| **Sionna RT** | CPU is documented using Dr.Jit's LLVM backend; macOS setup and actual scenes **not tested here**. | NVIDIA GPU can accelerate ray tracing. Do not confuse Sionna RT with AODT. |
| **Aerial CUDA-Accelerated RAN, cuPHY/cuMAC and pyAerial** | No usable local CUDA stack; pyAerial is a Python interface to GPU-accelerated components, not a CPU substitute. | NVIDIA's 26-2 manifest qualifies Linux-based MGX ARC Pro, Grace Hopper and DGX Spark configurations for the gNB; complete over-the-air setups also need a suitable NIC, radio and timing infrastructure. |
| **Aerial Framework / Sionna Research Kit** | Not the recommended local starting point; real-time accelerated pieces require NVIDIA CUDA hardware. | Research Kit's documented quickstart is DGX Spark. NVIDIA says some other builds are possible, but channel emulation and some tutorials need CUDA. |
| **Aerial Omniverse Digital Twin (AODT)** | The open client is not the simulation service. The service is **not runnable on this Mac alone**. | NVIDIA's 1.4 tutorial requires an NVIDIA RTX GPU and AODT container access. Your welcome email says to set up NGC and select the appropriate organization. Access and hardware are separate hurdles. |

**No-cost cloud:** Google Colab offers free CPU and sometimes GPU notebooks, but GPU type, availability, quotas and session lifetime are not guaranteed. It is suitable for optional interactive Sionna experiments, not a guaranteed Aerial real-time testbed or a public web server; don't assume an AODT worker or supported Aerial NIC is included. The forum contains members asking about free Aerial GPUs, not an official confirmed entitlement. No cloud compute or paid credits were activated. If you later pursue AODT, check your existing NGC status and accept the NVIDIA invitation yourself only if still needed; this project needs neither NGC nor sign-in.

Sources: [Aerial repository and README](https://github.com/NVIDIA/aerial-cuda-accelerated-ran), [Aerial 26-2 software manifest](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/install_guide/software_manifest.html), [cuPHY limitations](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/limitations.html), [Sionna installation](https://nvlabs.github.io/sionna/installation.html), [AODT service tutorial](https://developer.nvidia.com/blog/simulate-an-accurate-radio-environment-using-nvidia-aerial-omniverse-digital-twin/), [Google Colab FAQ](https://research.google.com/colaboratory/faq.html), [NVIDIA welcome email](https://mail.google.com/mail/u/0/#inbox/1a256db7ac8abfe4).

## The actual CPU test

On this Mac: Apple M5, macOS arm64, Python **3.12.16**, `sionna-no-rt==2.2.1`, PyTorch **2.15.0**. A fresh virtual environment installed the no-ray-tracing package in **23.18 seconds** wall time; the test process took **1.43 seconds** wall time, including Python startup and imports (1.16 seconds measured inside the script). Network speed and caches affect install time. No GPU, cloud, account or payment was used.

The test transmitted 100,000 uncoded QPSK bits through Sionna's AWGN channel at each of two Eb/N0 values. Seed 42; error counts compared with the theoretical uncoded QPSK BER. Both results passed a five-standard-deviation sanity check and error rate decreased as expected:

| Eb/N0 | Observed BER | Theory |
|---|---:|---:|
| 0 dB | 0.079030 (7,903 errors) | 0.078650 |
| 6 dB | 0.002240 (224 errors) | 0.002388 |

This validates a **small PHY link**, not pyAerial, a 5G end-to-end system, or Sionna RT. It is one stochastic run, not a performance benchmark.

### Reproduce it

From a terminal with Python 3.12 installed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'sionna-no-rt==2.2.1'
cat > link_smoke.py <<'PY'
import math
import torch
from sionna.phy import config
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no

config.device = 'cpu'
config.seed = 42
bits = BinarySource(device='cpu')([1, 100000])
mapper = Mapper('qam', 2, device='cpu')
channel = AWGN(device='cpu')
demapper = Demapper('app', 'qam', 2, hard_out=True, device='cpu')
bers = []
for ebno_db in [0., 6.]:
    no = ebnodb2no(ebno_db, 2, 1., device='cpu')
    received = channel(mapper(bits), no)
    decoded = demapper(received, no)
    errors = int((bits != decoded).sum().item())
    ber = errors / bits.numel()
    theory = 0.5 * math.erfc(math.sqrt(10**(ebno_db/10)))
    sigma = math.sqrt(theory * (1-theory) / bits.numel())
    print(f'{ebno_db:g} dB: {errors} errors, BER {ber:.6f}, theory {theory:.6f}')
    assert abs(ber-theory) < 5*sigma
    bers.append(ber)
assert bers[1] < bers[0]
print('PASS')
PY
python link_smoke.py
```

Pip may resolve a newer compatible PyTorch version later; the exact test used 2.15.0, so pin `torch==2.15.0` as well for a closer reproduction. The old 2022 Sionna examples use TensorFlow; current Sionna 2.2 PHY uses PyTorch, so don't mix their APIs.

## What the community says

I inspected 20 public forum threads: the first 10 non-pinned threads in the latest-activity listing and the 10 highest-viewed non-pinned threads not already selected, as listed on 9 December 2026. For long topics the public topic response returned the first 20 posts, not necessarily every later reply. This is a snapshot, not a systematic survey of all users.

- A new member is starting with Python propagation fundamentals before Sionna. Another independently reports a Sionna-backed channel-estimator benchmark on an RTX 3050; that is Sionna, not proof that full ACAR or AODT runs on that GPU.
- On DGX Spark, a researcher reported a working Sionna LDPC tutorial and a 1,000-run ablation, but also documented version-specific TensorFlow/Mitsuba and early ACAR setup limitations. Those notes date from 2025 and are not a current support matrix.
- Access problems recur: AODT users hit unauthorized or `PAYMENT_REQUIRED` responses; one reported access after rejoining the right NGC organization. These errors can reflect entitlement configuration and are **not proof that payment is required**. Driver-install issues also appeared.
- Full RAN users encounter mismatched radio frequencies, L1/L2 timing, NIC firmware, DMA mapping and test-vector/configuration issues. A DGX Spark eCPRI parser fix required newer firmware; verify versions against current release notes rather than copying an old forum recipe.
- In a live cloud-resource request, members ask for no-cost hosted Aerial compute; a community reply says membership grants software access rather than compute, but I found no definitive NVIDIA confirmation of a free hosted lab. The local CPU plan avoids relying on one.

## Learning route

1. Start with the [Sionna PHY beginner tutorials](https://nvlabs.github.io/sionna/phy/tutorials/index.html), especially “Hello, world!” and “Getting Started”; they target the current library. [NVIDIA's Sionna overview](https://developer.nvidia.com/blog/powering-ai-native-6g-research-with-the-nvidia-sionna-research-kit/) explains the path from simulation toward real-world research.
2. Watch the [6G Developer Day playlist](https://www.nvidia.com/en-us/on-demand/playlist/playList-f1820163-d842-4b86-9c8c-9dcac06785f4/) for the broader AI-RAN and digital-twin picture. Availability or a viewing login may vary; no sign-in was attempted.
3. The [NVIDIA DLI self-paced catalog](https://www.nvidia.com/en-eu/training/online/) lists **An Even Easier Introduction to CUDA** as free and **Fundamentals of Accelerated Computing with CUDA Python** at $90. These are general CUDA courses, not prerequisites for the CPU project. I could not verify a currently available, free Aerial-specific DLI course or its lab access without signing in; do not assume a member benefit covers one.
4. For a later AODT project, start with the [NVIDIA AODT channel-model tutorial](https://developer.nvidia.com/blog/simulate-an-accurate-radio-environment-using-nvidia-aerial-omniverse-digital-twin/) and the [Aerial documentation hub](https://docs.nvidia.com/aerial/). Verify access and compatible compute first.

## Forum sample

**Recent activity**

- [New member exploring Sionna](https://forums.developer.nvidia.com/t/6g-developer-program-exploring-sionna-ai-ran-simulation/391621)
- [Request for GPU cloud resources](https://forums.developer.nvidia.com/t/request-for-gpu-cloud-resources-to-support-aerial-development-nvidia-6g-developer-program-member/391263)
- [Testbed 1.2 documentation](https://forums.developer.nvidia.com/t/documentation-atb-1-2-is-available-on-github-but-the-official-aerial-testbed-documentation-still-covers-1-1/388391)
- [Neural channel-estimator benchmark](https://forums.developer.nvidia.com/t/benchmarking-6g-neural-channel-estimators-on-consumer-gpus-rtx-3050-sm-86-3gpp-cdl-a-c-cuda-graphs-and-onnx-runtime/391293)
- [Beamforming in AODT](https://forums.developer.nvidia.com/t/could-i-insert-beamforming-ai-model-in-aodt-ran-sim/391092)
- [DGX Spark eCPRI firmware](https://forums.developer.nvidia.com/t/dgx-spark-status-of-cx7-firmware-fix-for-ecpri-parser-not-supported/385836)
- [6G Developer Coffee Chat](https://forums.developer.nvidia.com/t/gtc-dc-6g-developer-coffee-chat/390874)
- [ARC Pro multi-cell configuration](https://forums.developer.nvidia.com/t/aerial-26-2-arc-pro-4t4r-11-cell-test-case-and-tv-configuration/387059)
- [DGX Spark throughput question](https://forums.developer.nvidia.com/t/aerial-testbed-dgx-spark-peak-throughput/389160)
- [IGX Thor support question](https://forums.developer.nvidia.com/t/is-nvidia-igx-thor-t7000-rtx-pro-6000-on-the-aerial-cuda-accelerated-ran-support-roadmap/388509)

**Most viewed, excluding overlaps**

- [Foxconn radio integration](https://forums.developer.nvidia.com/t/aerial-arc-with-foxconn-rpqn-7800e-for-n78/305716)
- [AI-RAN on DGX Spark](https://forums.developer.nvidia.com/t/ai-ran-on-dgx-spark/354502)
- [Aerial hardware prerequisites](https://forums.developer.nvidia.com/t/prerequisites-for-aerial-cuda-accelerated-ran/291734)
- [Decoding FAPI captures](https://forums.developer.nvidia.com/t/how-to-get-fapi-message-from-nvipc-pcap-file/318567)
- [AODT unauthorized installation](https://forums.developer.nvidia.com/t/aodt-installation-issues-unauthorized/354772)
- [SDK container access](https://forums.developer.nvidia.com/t/how-to-proceed-with-installation-of-the-aerial-sdk-even-with-a-access-key-we-are-not-getting-access-to-pull-the-sdk/328688)
- [NIC DMA memory mapping](https://forums.developer.nvidia.com/t/mlx5-common-fail-to-create-mr-for-address-0x7ee1d4000000/358092)
- [Aerial L1 segmentation fault](https://forums.developer.nvidia.com/t/segmentation-fault-at-aerial-l1-while-running-with-oai-l2-l3/302751)
- [Future GPU support](https://forums.developer.nvidia.com/t/future-gpu-support-roadmap-for-nvidia-ai-aerial-grace-hopper-vs-grace-blackwell/358295)
- [Developer spotlight and early projects](https://forums.developer.nvidia.com/t/developer-spotlight-stories-share-your-highlights/365383)
