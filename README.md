<div align="center">

# Rules Add Up

### Factorized Diffusion Policies for Unseen Combinations of Contact-Rich Constraints

[**Project page**](https://radwamuhammad47.github.io/FactorDP/) ·
[**Videos**](https://radwamuhammad47.github.io/FactorDP/#results) ·
[**BibTeX**](#citation)

![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![PyTorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c)
![MuJoCo 3.3 · robosuite 1.5](https://img.shields.io/badge/sim-MuJoCo%203.3%20%C2%B7%20robosuite%201.5-4b8bbe)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

<a href="https://radwamuhammad47.github.io/FactorDP/"><img src="docs/static/images/hero.gif" width="720" alt="FactorDP on four unseen constraint combinations"></a>

*FactorDP, trained on single constraints only, on four constraint combinations it never saw.*

</div>

---

Industrial manipulation tasks come with rules: avoid this fixture, pass through that gap, keep the contact
force low, seat the part in a keyed fixture. Rules appear in combinations whose number grows exponentially,
so demonstrating every combination is impractical.

**FactorDP** is a diffusion policy whose noise prediction is the sum of a base expert and one expert per
active constraint. Each expert reads only its own constraint's state, expressed in that constraint's frame:

$$\epsilon_\theta(\mathbf{a}^k,k,o,S)=\epsilon_0\big(\mathbf{a}^k,k,\phi_0(o)\big)+\sum_{i\in S}\epsilon_i\big(\mathbf{a}^k,k,\phi_i(o)\big)$$

**WorkcellAssembly** is a simulated benchmark in which a Franka Panda seats a nut on a peg with 1.75 mm
clearance under any subset of six geometric and contact constraints: an obstacle post (O), a cable duct (L),
a narrow gap (G), a tilted peg (I), a keyed seat (Y) and a force limit (F).

## Highlights

| Trained on single constraints only (𝓕<sub>k0</sub>) | Singles | Unseen pairs | Unseen triples | Retention (pairs) |
|---|:-:|:-:|:-:|:-:|
| Diffusion Policy | .34 | .08 | .02 | .23 |
| DP + constraint-local features | .39 | .05 | .01 | .12 |
| DP, composed at inference time | .34 | .10 | .04 | – |
| Sparse Diffusion Policy | .55 | .11 | .02 | .19 |
| **FactorDP (ours)** | **.66** | **.33** | **.11** | **.51** |

Success rates are the mean over 3 training seeds, each at its final checkpoint. Triples come from a frozen
test set of expert-verified scenes. Further findings:

- **Composition needs locality.** The sum of experts composes only when each expert sees just its own
  constraint. Summing experts that read the full observation reaches 5% on unseen pairs, and a DP enlarged to
  11.4M parameters reaches 12%.
- **Constraints can be added without forgetting.** A new constraint is learned by training only its expert,
  and every old skill is left exactly unchanged. Fine-tuning Diffusion Policy on the new constraint drops its
  old skills to 0%.
- **Open problems.** Composition fails for the post with the gap (3%) and beyond three constraints, for every
  policy tested. See the [Stage 2 plan](https://radwamuhammad47.github.io/FactorDP/#stage2).

## Comparison videos

FactorDP, Diffusion Policy and Sparse Diffusion Policy, all trained on single constraints only (𝓕<sub>k0</sub>, seed 0), on the same unseen scene and with the same sampling seed. Click a frame to play the clip. Each clip shows one scene, so it illustrates behaviour; the success rates are in the table above.

| Unseen combination | FactorDP (ours) · Diffusion Policy · Sparse Diffusion Policy |
|---|---|
| post + duct | <a href="docs/static/videos/cmp_sdp_OL.mp4"><img src="docs/static/videos/cmp_sdp_OL.jpg" width="640" alt="post + duct"></a> |
| duct + gap | <a href="docs/static/videos/cmp_sdp_LG.mp4"><img src="docs/static/videos/cmp_sdp_LG.jpg" width="640" alt="duct + gap"></a> |
| duct + keyed seat | <a href="docs/static/videos/cmp_sdp_LY.mp4"><img src="docs/static/videos/cmp_sdp_LY.jpg" width="640" alt="duct + keyed seat"></a> |
| gap + force limit | <a href="docs/static/videos/cmp_sdp_GF.mp4"><img src="docs/static/videos/cmp_sdp_GF.jpg" width="640" alt="gap + force limit"></a> |
| post + duct + force limit | <a href="docs/static/videos/cmp_sdp_OLF.mp4"><img src="docs/static/videos/cmp_sdp_OLF.jpg" width="640" alt="post + duct + force limit"></a> |
| duct + gap + force limit | <a href="docs/static/videos/cmp_sdp_LGF.mp4"><img src="docs/static/videos/cmp_sdp_LGF.jpg" width="640" alt="duct + gap + force limit"></a> |
| post + duct + keyed seat | <a href="docs/static/videos/cmp_sdp_OLY.mp4"><img src="docs/static/videos/cmp_sdp_OLY.jpg" width="640" alt="post + duct + keyed seat"></a> |

Each scene is the first evaluation scene in which FactorDP succeeds; the two baselines are then run on that scene.

## Repository layout

```
compgen/
  rs/                 WorkcellAssembly benchmark and all policies (the code behind the paper)
    env.py            the robosuite environment: six constraints, success checks, scene sampling
    expert.py         scripted expert: planned grasp and transit, closed-loop insertion
    motion.py         collision-aware task-space planning (MuJoCo-checked RRT)
    control.py        differential-IK task-space controller shared by the expert and the policies
    obs.py, rules.py  the 59-D policy observation and constraint-local features
    collect.py        parallel demonstration collection
    testset.py        frozen test set: 42 subsets of 3-6 constraints, 20 expert-verified scenes each
    policy.py         networks: dp_unet, dp_unet_local, factorized_unet (FactorDP), ...
    train.py          DDPM training and closed-loop development evaluation
    test_eval.py      evaluation on the frozen test set
    composed_eval.py  inference-time composition baseline for a single Diffusion Policy
    vla.py, vla_data.py  SmolVLA baseline (run in a separate LeRobot environment)
    report.py, figures.py  results tables and paper figures
    video_policy.py   rollout videos for the project page
  models.py           DDPM and DDIM sampling
  ms/, env.py, ...    earlier prototypes (a planar toy and a ManiSkill version), kept for reference
method_figures/       method figures: TikZ sources, analysis scripts (expert influence, pair interaction)
results/rs/           evaluation results (JSON) for every trained model, test-set results, figures
data/rs/testset.json  the frozen test set (scene seeds)
docs/                 project page (GitHub Pages)
```

## Installation

```bash
git clone https://github.com/radwamuhammad47/FactorDP.git
cd FactorDP
python3.12 -m venv .venv_rs && source .venv_rs/bin/activate
pip install torch   # pick the build that matches your CUDA version
pip install -r requirements.txt
```

Headless rendering uses EGL (`MUJOCO_GL=egl`). Policy training uses one GPU. Evaluation and all analysis
scripts also run on the CPU (`CUDA_VISIBLE_DEVICES=`).

## Data

The datasets are attached to the [**Datasets v1** release](https://github.com/radwamuhammad47/FactorDP/releases/tag/datasets-v1).
They are too large for git.

| Archive | Size | Contents |
|---|:-:|---|
| `workcellassembly_demos.tar` | 820 MB | the paper's demonstrations: 400 per subset (no constraint, 6 singles, 15 pairs), with simulator states, 59-D observations, actions, scene seeds and the collection logs |
| `workcellassembly_demos_jointspace_legacy.tar` | 200 MB | an earlier version with joint-space actions (superseded) |
| `prototype_maniskill_demos.tar` | 590 MB | demonstrations of the ManiSkill prototype (`compgen/ms`) |
| `prototype_planar_toy_demos.tar` | 11 MB | demonstrations of the planar toy (`compgen/run.py`) |

```bash
gh release download datasets-v1 -R radwamuhammad47/FactorDP -p 'workcellassembly_demos.tar'
tar -xf workcellassembly_demos.tar -C data/        # -> data/rs/*.npz
```

The camera images used by the SmolVLA baseline are not included, because they are rendered from the stored
states (`python -m compgen.rs.vla_data`).

## Reproducing the results

**1. Demonstrations.** Download them (see [Data](#data)) or collect them again. Collecting gives 400
scripted demonstrations per training subset, about 1 GB in `data/rs/`:

```bash
MUJOCO_GL=egl python -m compgen.rs.collect --combos "" O L G I Y F --n 400 --procs 14             # F_k0
MUJOCO_GL=egl python -m compgen.rs.collect --combos OL OI OF LG LY GI GF IY YF --n 400 --procs 14 # + pairs for F_k9
```

**2. Test set.** `data/rs/testset.json` is included. It can be rebuilt with:

```bash
MUJOCO_GL=egl python -m compgen.rs.testset --n 20 --procs 14
```

**3. Training.** Use 200k steps, and seeds 0, 1 and 2 for every model. Training ends with a closed-loop
evaluation on the development scenes.

```bash
python -m compgen.rs.train --model factorized_unet --split k0 --seed 0 --steps 200000   # FactorDP
python -m compgen.rs.train --model dp_unet         --split k0 --seed 0 --steps 200000   # Diffusion Policy
python -m compgen.rs.train --model dp_unet_local   --split k0 --seed 0 --steps 200000   # DP + features
python -m compgen.rs.train --model dp_unet_large   --split k0 --seed 0 --steps 200000   # DP, 11.4M
python -m compgen.rs.train --model sdp             --split k0 --seed 0 --steps 200000   # Sparse Diffusion Policy, 12.9M
python -m compgen.rs.train --model dpt_dense       --split k0 --seed 0 --steps 200000   # its dense transformer backbone
# --split k9 adds the nine training pairs
```

SDP (`compgen/rs/sdp.py`) is a transformer Diffusion Policy with top-2-of-8 mixture-of-experts feed-forward
layers. It has one router for the task and one per constraint; the active constraints' router logits are
added, so an unseen combination is handled by routing to shared experts, where FactorDP sums expert outputs.

**4. Frozen test set and the composition baseline.**

```bash
MUJOCO_GL=egl python -m compgen.rs.test_eval results/rs/factorized_unet_k0_s0.pt --workers 8
python -m compgen.rs.composed_eval results/rs/dp_unet_k0_s0.pt --dev --test --workers 8
python -m compgen.rs.report      # Table II
python -m compgen.rs.figures     # pairs, retention and scaling figures
```

**5. Adding a constraint (H4).** First train without the keyed seat. Then train only the new expert
(`heads.4`) on Y, which freezes every other parameter:

```bash
python -m compgen.rs.train --model factorized_unet --split k0 --train_combos - O L G I F --seed 0 \
    --steps 200000 --tag factorized_unet_noY_s0
python -m compgen.rs.train --model factorized_unet --split k0 --train_combos Y --seed 0 --steps 50000 \
    --init results/rs/factorized_unet_noY_s0.pt --train_only heads.4 --tag factorized_unet_addY_s0
```

**6. Analyses and videos.**

```bash
python method_figures/scripts/expert_rollouts.py      # experts switched on and off (Fig. 4)
python method_figures/scripts/expert_influence.py --run
python method_figures/scripts/pair_interaction.py --run --ckpts 0 1 2   # pre-registered overlap test
python -m compgen.rs.video_policy rollout --workers 8                 # CPU
MUJOCO_GL=egl python -m compgen.rs.video_policy render                # project-page videos
```

Trained checkpoints are not included yet; they will be released with the final version of the paper.

## Project page

The page in [`docs/`](docs/) is static HTML. It has a light and a dark theme, and its videos are produced by
`compgen/rs/video_policy.py`. To preview it locally, run `python -m http.server -d docs 8000`.

## Citation

```bibtex
@inproceedings{factordp2027,
  title     = {Rules Add Up: Factorized Diffusion Policies for Unseen Combinations of Contact-Rich Constraints},
  author    = {Anonymous},
  booktitle = {Robotics: Science and Systems (RSS), under review},
  year      = {2027}
}
```

## License

Code is released under the [MIT License](LICENSE). WorkcellAssembly builds on
[robosuite](https://robosuite.ai) and [MuJoCo](https://mujoco.org).
