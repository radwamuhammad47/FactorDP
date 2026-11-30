# FactorDP method figures

Standalone figures about the method. They are not inserted in the manuscript.

- `pdf/` holds the vector files to `\includegraphics`.
- `png/` holds previews.
- `tikz/` holds the editable diagram sources.
- `scripts/` holds the code for the computed figures.

All numbers come from the trained models and code in this project. Everything was produced on the CPU.

| File | Width | Content | Status |
|---|---|---|---|
| fig1_architecture | 2-column | Full architecture: 59-D observation, base/constraint features, UNet experts, mask gates, sum, DDIM loop, action chunk | diagram (TikZ) |
| fig2_expert_unet | 2-column | Inside one expert: temporal 1-D UNet (channel x time shapes, skips) and the FiLM residual block | diagram (TikZ) |
| fig3_local_frames | 2-column | Constraint-local inputs: top view, side view, peg frame; (d) why locality matters | diagram (TikZ) |
| fig4_regimes | 2-column | Training on singles, zero-shot composition, adding a constraint (activation matrices) | diagram (TikZ) |
| fig6_expert_rollouts | 2-column | Real closed-loop rollouts with experts switched on and off (scene + 24-scene statistics) | **new result** |
| fig7_expert_influence | 2-column | How far each expert moves the planned motion, over time and against distance to each fixture | **new result** |
| fig5_toy_locality | 2-column | 2-D toy with trained diffusion models | illustration only (see notes) |

## Suggested captions

**Fig. 1.** FactorDP architecture. The 59-D observation is split into task features $\phi_0(o)$ (45-D, task frame) and one constraint-local feature vector $\phi_i(o)$ per constraint, holding the constraint's state in its own frame (16-D, zero-padded; dimensions used in brackets). Joint angles and the episode clock are zeroed before every network. Each feature vector conditions its own 1-D UNet: the base has 4.50M parameters and each expert 1.27M, for 12.1M in total. An expert is evaluated only when its constraint is active ($m_i=[i\in S]$). The noise prediction is $\epsilon_0+\sum_{i\in S}\epsilon_i$. Ten DDIM steps produce a 16-step chunk of absolute tool poses and gripper commands; the first 8 steps are executed before replanning.

**Fig. 2.** Each network is Diffusion Policy's conditional temporal UNet over the action chunk, shown in (a) as channels × time steps. The observation enters only through FiLM (b): every residual block scales and shifts its activations with $(\gamma,\beta)$ computed from the diffusion-step embedding concatenated with that network's own features. An expert therefore has no path to any other constraint's state.

**Fig. 3.** Constraint-local inputs.
- (a, b) The path experts read the tool, nut and peg relative to their own fixture: the post axis (O), the duct's normal and top (L), and the gap centre and width (G).
- (c) The tilted-peg (I), keyed-seat (Y) and force (F) experts read their state in the peg frame.
- (d) In an unseen pair, a full-observation network receives post and duct entries together, a joint input absent from training. Each local expert receives the same kind of input it was trained on.

**Fig. 4.**
- (a) On $\mathcal{F}_{k0}$, each sample trains the base and at most one expert, so the expert learns its constraint's correction to the unconstrained score.
- (b) At test time, active experts are summed, which approximately samples the product of experts.
- (c) A new constraint is added by training only its expert, on its own demonstrations. Behaviour on every subset without it is unchanged by construction.

**Fig. 6.** What each expert contributes. FactorDP, trained on single constraints only, runs in closed loop in post + duct scenes, with the mask overridden so that only some experts are summed.
- (a–d) Tool paths in one scene, top and side views, 6 sampling seeds per condition.
- With the base alone, the tool runs into the post or duct.
- Adding $\epsilon_{\rm O}$ detours around the post but hits the duct.
- Adding $\epsilon_{\rm L}$ lifts over the duct but hits the post.
- The sum of both avoids both.
- (e) Outcomes over 24 scenes × 2 seeds, by worst contact per episode. Success rates are 0%, 8%, 2% and 50% for the four conditions.

**Fig. 7.** Where in the motion each expert acts. At every replanning step of 24 post + duct rollouts, the chunk is re-sampled without $\epsilon_{\rm O}$ or without $\epsilon_{\rm L}$ from the same initial noise (DDIM is deterministic given it). The plot shows the mean shift of the planned tool positions.
- (a) One successful rollout over time.
- (b, c) The shift against how far the post or duct is still ahead of the tool (median, interquartile range).
- Both experts act only while the fixtures are ahead, and are silent during the grasp, after the fixtures are passed, and during insertion.

## Notes, read before using

- **Fig. 5 (toy) does not support locality.** I first trained 2-D diffusion models without fixture observations: the sum of experts and a single mask-conditioned network both composed (.76 vs .73 ± .06; true product .74). I then gave each fixture an observation that is zero when absent, as in the real task, with 3 seeds per model:

  | Model | Both constraints satisfied |
  |---|---|
  | One network, full observation | .81 |
  | Sum of experts, full observation | .90 |
  | Sum of experts, local inputs (FactorDP) | .88 |
  | True product | .86 |

  Every model composes, so low-dimensional networks extrapolate smoothly. The failure of monolithic and full-observation policies in WorkcellAssembly (Table III) is therefore a property of the high-dimensional real task, not of composition in general. Use Fig. 5 only to illustrate that summed corrections reproduce the product, or drop it. This is also a useful, honest point for the discussion.
- **Fig. 7 limits:** O and L act in the same transit phase, because the fixtures sit close together on the path in these scenes. The figure shows that the experts are silent outside their constraint's phase. It does not show that they separate from each other.
- **Fig. 6 and Fig. 7 setup:** both use the k0, seed-0 checkpoint (factorized_unet_k0_s0.pt) on development scenes 7000000–7000023, with combination O+L and 420 steps.
- **Fig. 6 (e):** "worst contact" is the fixture with the largest contact force in the episode. An episode may touch both.
- **Colours:** constraint colours are fixed across all figures (O blue, L orange, G aqua, I yellow, Y magenta, F green, base grey) and checked for colour-vision deficiency. Every coloured element also carries its letter.

## Using them in Overleaf

Upload `pdf/*.pdf` and use, for example:

    \begin{figure*}[t]\centering
      \includegraphics[width=\textwidth]{fig1_architecture.pdf}
      \caption{...}\label{fig:arch}
    \end{figure*}

To edit a diagram, upload `tikz/figstyle.tex` and the figure's `.tex`, and compile that file on its own: it is a standalone document. Alternatively, copy the `tikzpicture` into the paper together with the style lines. The paper already loads `tikz`; it would also need `bm`, `amssymb` and the TikZ libraries listed in figstyle.tex.

## Reproducing (CPU only)

    bash method_figures/build.sh                                              # TikZ -> pdf/png
    .venv_rs/bin/python method_figures/scripts/expert_rollouts.py --scene 7000004 --samples 6 --workers 8
    .venv_rs/bin/python method_figures/scripts/expert_rollouts.py --stats 24 --samples 2 --workers 8
    .venv_rs/bin/python method_figures/scripts/fig6_expert_rollouts.py
    .venv_rs/bin/python method_figures/scripts/expert_influence.py --run --scenes 24 --workers 8
    .venv_rs/bin/python method_figures/scripts/fig5_toy_locality.py           # about 15 min
