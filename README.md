<h1 align="center">Policy Contrastive Decoding for Robotic Foundation Models</h1>
<p align="center"><strong>ICLR 2026</strong> · Training-free · Plug-and-play</p>

<p align="center">
  <a href="https://koorye.github.io/PCD/">Project page</a> ·
  <a href="https://arxiv.org/abs/2505.13255">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2505.13255">PDF</a> ·
  <a href="https://github.com/Koorye/PCD">Code</a> ·
  <a href="https://github.com/Koorye/PCD-real">PCD-real</a> ·
  <a href="https://github.com/Koorye/PCD-LeRobot">PCD-LeRobot</a>
</p>

<p align="center"><strong>First author &amp; lead developer:</strong> <a href="https://koorye.github.io/home/">Shihan Wu</a> (co-first with Xu Luo) · <a href="mailto:shihan.wu.koorye@outlook.com">Email</a></p>

<p align="center">Led the method, implementation, experiments, and figures. <strong>Code:</strong> PCD · PCD-real · PCD-LeRobot</p>

**TL;DR:** PCD improves three robot policies on nine simulated and six real-world tasks, with **+108%** real-world success on π₀ and **zero** training.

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

### SIMPLER

<p align="center">
  <img src="examples/simpler_results.png" alt="SIMPLER results" width="92%" />
</p>

PCD improves Octo by **+29.7%** on SIMPLER and also raises OpenVLA, with no training.

### Real world

<p align="center">
  <img src="examples/real_results.png" alt="Real-world results" width="92%" />
</p>

On π₀, PCD improves real-world success by **+108%** across six seen and unseen tasks.

## Robustness

<p align="center">
  <img src="examples/factors.png" alt="PCD robustness under different visual factors" width="92%" />
</p>

PCD remains effective under distractors, brightness changes, spatial relations and table textures.

## Demos

**Real world**

| Pick Ball · Baseline | Pick Ball · +PCD | Move Near · Baseline | Move Near · +PCD |
|:---:|:---:|:---:|:---:|
| <img src="examples/videos/main/real/baseline/pick_ball.gif" width="100%" /> | <img src="examples/videos/main/real/pcd/pick_ball.gif" width="100%" /> | <img src="examples/videos/main/real/baseline/move_near.gif" width="100%" /> | <img src="examples/videos/main/real/pcd/move_near.gif" width="100%" /> |

| Banana Plate · Baseline | Banana Plate · +PCD | Stack Cube · Baseline | Stack Cube · +PCD |
|:---:|:---:|:---:|:---:|
| <img src="examples/videos/main/real/baseline/banana_plate.gif" width="100%" /> | <img src="examples/videos/main/real/pcd/banana_plate.gif" width="100%" /> | <img src="examples/videos/main/real/baseline/stack_cube.gif" width="100%" /> | <img src="examples/videos/main/real/pcd/stack_cube.gif" width="100%" /> |

**SIMPLER**

| Pick Coke Can · Baseline | Pick Coke Can · +PCD | Move Near · Baseline | Move Near · +PCD |
|:---:|:---:|:---:|:---:|
| <img src="examples/videos/main/simpler/baseline/pick_coke_can.gif" width="100%" /> | <img src="examples/videos/main/simpler/pcd/cut_pick_coke_can.gif" width="100%" /> | <img src="examples/videos/main/simpler/baseline/move_near.gif" width="100%" /> | <img src="examples/videos/main/simpler/pcd/cut_move_near.gif" width="100%" /> |

| Carrot Plate · Baseline | Carrot Plate · +PCD | Eggplant Basket · Baseline | Eggplant Basket · +PCD |
|:---:|:---:|:---:|:---:|
| <img src="examples/videos/main/simpler/baseline/carrot_plate.gif" width="100%" /> | <img src="examples/videos/main/simpler/pcd/cut_carrot_plate.gif" width="100%" /> | <img src="examples/videos/main/simpler/baseline/eggplant_basket.gif" width="100%" /> | <img src="examples/videos/main/simpler/pcd/cut_eggplant_basket.gif" width="100%" /> |

All 16 paired demos, including distractors, brightness, spatial relations and texture shifts, are on the [project page](https://koorye.github.io/PCD/#demos).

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

## Credits

PCD was led by **Shihan Wu** (co-first author with Xu Luo):

- proposed the PCD formulation;
- implemented PCD, PCD-real and PCD-LeRobot;
- designed and ran the simulation and real-world experiments;
- produced all figures and the project page.

Maintained by [Shihan Wu](https://koorye.github.io/home/) · [shihan.wu.koorye@outlook.com](mailto:shihan.wu.koorye@outlook.com)

## Acknowledgements

Our work is built upon [SimplerEnv](https://github.com/simpler-env/SimplerEnv), [OpenVLA](https://github.com/openvla/openvla), [Octo](https://github.com/octo-models/octo), [Open Pi-0](https://github.com/allenzren/open-pi-zero), [Grounded SAM2](https://github.com/IDEA-Research/Grounded-SAM-2), [YOLO World](https://github.com/AILab-CVC/YOLO-World), [SED](https://github.com/xb534/SED), and [Inpaint Anything](https://github.com/geekyutao/Inpaint-Anything). We thank the authors for releasing their code.
