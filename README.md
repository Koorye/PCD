<h1 align="center">Policy Contrastive Decoding</h1>
<p align="center"><strong>for Robotic Foundation Models</strong></p>
<p align="center"><strong>ICLR 2026</strong> · Training-free · Plug-and-play</p>

<p align="center">
  <a href="https://koorye.github.io/PCD/">Project page</a> ·
  <a href="https://arxiv.org/abs/2505.13255">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2505.13255">PDF</a> ·
  <a href="https://github.com/Koorye/PCD">Code</a> ·
  <a href="https://github.com/Koorye/PCD-real">PCD-real</a> ·
  <a href="https://github.com/Koorye/PCD-LeRobot">PCD-LeRobot</a>
</p>

<p align="center">
  <strong>Shihan Wu</strong> · First author (co-first with Xu Luo) ·
  <a href="https://koorye.github.io/home/">Homepage</a> ·
  <a href="https://scholar.google.com/citations?user=7VCaV5EAAAAJ">Google Scholar</a> ·
  <a href="https://orcid.org/0000-0002-3910-6318">ORCID</a>
</p>

> **My role.** I led the motivation, method, experiments, and all figures in this work.

| **+108%** | **0** | **15** | **+29.7%** |
|:---:|:---:|:---:|:---:|
| real-world success (π₀) | training steps | manipulation tasks | simulation gain (Octo) |
| π₀ · real world | test-time only | 9 simulated · 6 real | Octo · SIMPLER |

**Authors:** **Shihan Wu**¹\*, Xu Luo¹\*, Ji Zhang²†, Junlin Xie¹, Jingkuan Song³, Heng Tao Shen³, Lianli Gao¹<br>
¹University of Electronic Science and Technology of China · ²Southwest Jiaotong University · ³Tongji University<br>
\* Equal contribution. † Corresponding author.

## News

- **Jan 26, 2026** — PCD is accepted to **ICLR 2026**.
- **Oct 13, 2025** — Updated paper on arXiv.
- **May 20, 2025** — Code released; paper available on arXiv.

## Overview

Generalist robot policies are prone to spurious correlations learned from pre-training trajectories, which hurts their generalization at inference. **Policy Contrastive Decoding (PCD)** redirects a policy toward object-relevant visual evidence by contrasting the action distributions produced from the original and object-masked observations.

PCD is **training-free** and **plug-and-play**: it needs neither fine-tuning nor access to the model weights. It works on both autoregressive policies (OpenVLA) and diffusion-based policies (Octo, π₀).

<p align="center">
  <img src="examples/method.png" alt="Overview of Policy Contrastive Decoding" width="92%" />
</p>

### How it works

1. **Mask the target object.** Obtain an object mask from an off-the-shelf detector and segmenter.
2. **Score actions twice.** Run the policy on the original observation and on the object-masked observation.
3. **Contrast at test time.** Reweight the two action distributions so that object-relevant evidence is amplified — no training, no weight access.

## Results

PCD improves three policy backbones across nine simulated and six real-world manipulation tasks.

| SIMPLER | Real world |
|:---:|:---:|
| <img src="examples/simpler_results.png" alt="SIMPLER results" width="100%" /> | <img src="examples/real_results.png" alt="Real-world results" width="100%" /> |
| **+29.7%** with Octo | **+108%** with π₀ |

Highlights:

- **π₀:** +8% in simulation and +108% in the real world.
- **Octo:** +29.7% on SIMPLER.
- **OpenVLA:** consistently improved across tasks.
- Robust to distractors, brightness, spatial relations, and table textures.

<p align="center">
  <img src="examples/factors.png" alt="PCD robustness under different visual factors" width="92%" />
</p>

## Demos

| Real world · Pick Ball | Real world · Move Near |
|:---:|:---:|
| **Baseline**<br><img src="examples/videos/main/real/baseline/pick_ball.gif" width="100%" /> | **Baseline**<br><img src="examples/videos/main/real/baseline/move_near.gif" width="100%" /> |
| **+ PCD**<br><img src="examples/videos/main/real/pcd/pick_ball.gif" width="100%" /> | **+ PCD**<br><img src="examples/videos/main/real/pcd/move_near.gif" width="100%" /> |

| SIMPLER · Pick Coke Can | SIMPLER · Move Near |
|:---:|:---:|
| **Baseline**<br><img src="examples/videos/main/simpler/baseline/pick_coke_can.gif" width="100%" /> | **Baseline**<br><img src="examples/videos/main/simpler/baseline/move_near.gif" width="100%" /> |
| **+ PCD**<br><img src="examples/videos/main/simpler/pcd/cut_pick_coke_can.gif" width="100%" /> | **+ PCD**<br><img src="examples/videos/main/simpler/pcd/cut_move_near.gif" width="100%" /> |

All 16 paired demos are on the [project page](https://koorye.github.io/PCD/#demos).

## Quick start

```bash
git clone https://github.com/Koorye/PCD.git
cd PCD

conda create -n pcd python=3.10
conda activate pcd
bash scripts/install_dependencies.sh

# Some checkpoints must be downloaded manually; see the script for links.
bash scripts/download_pretrained_weights.sh

# Run evaluation on SIMPLER.
bash scripts/default/inference/run.sh
```

For the real-world code, see [PCD-real](https://github.com/Koorye/PCD-real). For the LeRobot integration, see [PCD-LeRobot](https://github.com/Koorye/PCD-LeRobot).

## Citation

```bibtex
@inproceedings{wu2026policy,
  title     = {Policy Contrastive Decoding for Robotic Foundation Models},
  author    = {Wu, Shihan and Luo, Xu and Zhang, Ji and Xie, Junlin
               and Song, Jingkuan and Shen, Heng Tao and Gao, Lianli},
  booktitle = {International Conference on Learning Representations},
  month     = {April},
  year      = {2026},
  pages     = {112486--112506}
}
```

## Acknowledgements

Our work is built upon [SimplerEnv](https://github.com/simpler-env/SimplerEnv), [OpenVLA](https://github.com/openvla/openvla), [Octo](https://github.com/octo-models/octo), [Open Pi-0](https://github.com/allenzren/open-pi-zero), [Grounded SAM2](https://github.com/IDEA-Research/Grounded-SAM-2), [YOLO World](https://github.com/AILab-CVC/YOLO-World), [SED](https://github.com/xb534/SED), and [Inpaint Anything](https://github.com/geekyutao/Inpaint-Anything). We thank the authors for releasing their code.

<p align="center"><sub>Project page and figures by <a href="https://koorye.github.io/home/">Shihan Wu</a>.</sub></p>
