# Embodio · LingBot VLA 2 Challenge (PrismLingBot)

**Cross-stream Vision-Language-Action & World-Model integration (`LingBot VLA 2` + `PrismWAM`) for bimanual manipulation on RoboTwin 2 (ALOHA AgileX, 50 tasks).**

Developed by the **Embodio-NTU** team for the LingBot VLA 2 Challenge. Our final submission (**PrismLingBot V3 step500**) integrates LingBot VLA 2's visual-language prefix into PrismWAM-Star's three-stream world model via a gated rank-8 fusion adapter, reaching **92.4% clean**, **69.2% randomized**, and **80.8% overall** across all 50 RoboTwin 2 tasks.

---

## Architecture — PrismLingBot V3

```mermaid
flowchart LR
    L["LingBot VLA 2 — Step10500 VLM Prefix (RGB + Instruction)"] --> F["Fusion Adapter — Gated Image-Context Port (Rank-8 Residual)"]
    O["RoboTwin Observations — Causal RGB History + Depth"] --> RGB["Star RGB Stream (Visual Context)"]
    F --> D["Star Depth Stream (Depth Conditioning & Future-Depth Denoising)"]
    RGB --> D
    D --> A["Star Action Stream (Joint Denoising · H32 · Execute 24 · Flow 10)"]
```

---

## Benchmark Results (RoboTwin 2 · 50 Tasks)

### Final Round-One Package (`submission/embodio-round1-162500_500`)

| Model | Clean | Randomized | Overall | Budget |
| :--- | :---: | :---: | :---: | :---: |
| **PrismLingBot V3 step500** *(default)* | **92.4% (462 / 500)** | **69.2% (346 / 500)** | **80.8% (808 / 1000)** | 10 episodes / task / setting |
| Standalone LingBot D16250 *(fallback)* | 83.54% (4177 / 5000) | 52.22% (2611 / 5000) | 67.88% (6788 / 10000) | 100 episodes / task / setting |

<p align="center">
  <img src="docs/figures/round1-model-results.png" width="760" alt="Round-one RoboTwin 2 results comparing PrismLingBot V3 step500 and Standalone D16250" />
</p>
<p align="center"><em>Figure 1. Final Round-One RoboTwin 2 package performance across Clean, Randomized, and Overall evaluations.</em></p>

<p align="center">
  <img src="docs/figures/prism-lingbot-v3-step500-by-task.png" width="840" alt="Per-task success rate breakdown across all 50 RoboTwin 2 tasks for PrismLingBot V3 step500" />
</p>
<p align="center"><em>Figure 2. Per-task success rate breakdown across all 50 RoboTwin 2 manipulation tasks (Clean vs. Randomized).</em></p>

### Earlier Checkpoints & Ablation Progression

| Experiment | Clean | Randomized | Notes |
| :--- | :---: | :---: | :--- |
| LingBot 7k baseline (Oct 17) | 75.4% (377/500) | 34.2% (171/500) | Matched 3,000-episode paired eval |
| LingBot 8k baseline (Oct 17) | 79.0% (395/500) | 37.6% (188/500) | Strongest early standalone checkpoint |
| LingBot 9k baseline (Oct 17) | 75.0% (375/500) | 37.0% (185/500) | Paired delta analysis vs. 8k |
| PrismWAM-Star reproduction | 92.8% (464/500) | 76.2% (381/500) | Simulator GT depth reference |
| Calibrated step100 + PrismWAM-Star | 92.0% (138/150) | 81.3% (122/150) | 3-ep rapid gate check |

---

## Repository Layout

```text
.
├── Competition/     Official rules, base model & clean dataset manifests, pinned upstream code
├── Training/        Reproducible stage configs (baseline -> 10k -> 18k) & unified FSDP2/Muon launcher
├── Augmentation/    Visual & occlusion augmentation modules (V6/V7), distractor builder & tests
├── RTC/             Real-time chunking inference (combined fixed-noise crossfade & PiGDM RTC)
├── Results/         Ablations, evaluations, diagnostics, and 8xA100 smoke-test reports
└── docs/figures/    Benchmark visualizations
```

### Key Branches
- `main` — Reproducible training stages, V6/V7 visual augmentation, and RTC inference framework.
- `submission/embodio-round1-162500_500` — Final Round-One submission package (**PrismLingBot V3 step500** + D16250 fallback).
- `feature/prismwam-lingbot-vlm` — Gated VLM-to-depth fusion adapter & PrismWAM integration.
- `Deployment-pick-and-plug` — Real-robot UR5e + Sharpa hand pilot data contract and 8-GPU training resume path.

---

## Quick Start

1. Copy and configure external checkpoint/dataset paths from [`Training/paths.env.example`](Training/paths.env.example) (weights and datasets are stored externally).
2. Follow [`Training/README.md`](Training/README.md) to run baseline continuation or multi-stage fine-tuning (`8×A100` / `8×B300`, BF16, Muon / FSDP2).
3. Run inference and evaluation via [`RTC/README.md`](RTC/README.md):
   ```bash
   python -m RTC             # default: combined fixed-noise + overlap crossfade (k35)
   python -m RTC --mode rtc  # PiGDM-guided real-time chunking
   ```
4. See [`Augmentation/README.md`](Augmentation/README.md), [`Competition/README.md`](Competition/README.md), and [`Results/README.md`](Results/README.md) for detailed module documentation and experiment logs.
