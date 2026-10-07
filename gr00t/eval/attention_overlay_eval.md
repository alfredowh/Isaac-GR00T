# `attention_overlay_eval.py` explained: what it is, what it's based on, and what it isn't

Companion doc to the script's own module docstring (`attention_overlay_eval.py:1-119`), written
to answer three questions that keep coming up when using it from
`data_processing/evaluation/attention_mass.ipynb`: *which paper is this from*, *what could I see
if self-attention / attention rollout were also wired up*, and *can I tell which modality (which
camera, or language) the action is drawing on at a given timestep*.

## 1. What the script computes, in one paragraph

GR00T N1.7's DiT (`AlternateVLDiT`, `gr00t/model/modules/dit.py`) interleaves 32 blocks: even
blocks cross-attend to either **image** or **text** tokens (which, depending on
`attend_text_every_n_blocks`), odd blocks are **self**-attention among the action/state tokens.
`attention_overlay_eval.py` offers two ways to visualize what drives a predicted action:

- `--saliency attention` (`AttentionBackend`): hooks the even/cross-attention blocks, recomputes
  `softmax(QKᵀ/√d)` from each block's own `to_q`/`to_k` (SDPA never materializes it), averages
  over heads, the action-chunk queries, and the 8 cross-attention layers of that type. Forward
  pass only, cheap, resolution = the 8x8 (or 16x16) vision-token grid.
- `--saliency gradcam` (`GradCAMBackend`): backpropagates `sum(action_pred**2)` through the
  denoising loop and the VLM into `pixel_values`. Needs a backward pass, resolution = the vision
  tower's input grid (typically 256x256, 32x the attention map's detail).

Both are **forward-allocation or local-sensitivity** measures, not causal-use measures — the
script's own docstring says this plainly ("Attention is not causation", "Gradients are not
importance either").

## 2. Which paper is this based on?

Short answer: **no single paper**. Each mechanism is a generic, textbook version of an idea with
a long citation trail, not a reproduction of one specific method. Breaking it down:

### `--saliency attention` (cross-attention)

This is the plain "recompute and average raw attention weights" approach — the same basic
operation popularized for visualizing where a Transformer's attention goes (attention-map
figures going back to Vaswani et al., 2017, "Attention Is All You Need", and tools like BertViz).
It is **not** anchored to a specific interpretability paper, and it inherits that line of work's
well-known weakness: raw attention weights have been shown to be an unreliable stand-in for
"importance":

- Jain & Wallace, 2019, *"Attention is not Explanation"*, NAACL — shows attention distributions
  can be adversarially perturbed without changing a model's output, so attention alone doesn't
  explain the decision.
- Serrano & Smith, 2019, *"Is Attention Interpretable?"*, ACL — shows the attended-to input isn't
  reliably the most "important" one by other measures (e.g. erasure tests).

The module docstring's "Attention is not causation" caveat is this literature's conclusion,
stated without citing it.

### `--saliency gradcam`

Named after Grad-CAM but **does not implement Grad-CAM**. The original method (Selvaraju et al.,
2017, *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"*,
ICCV) differentiates the target w.r.t. a **late convolutional feature map**, global-average-pools
the gradient per channel to get per-channel importance weights, then takes a ReLU'd weighted sum
of the feature maps. This script instead differentiates the predicted action chunk w.r.t.
**`pixel_values`** — the vision tower's raw *input*, not an intermediate feature map. That makes
it, depending on `--cam-method`:

- `grad` (default): plain gradient / **Saliency Map** (Simonyan, Vedaldi & Zisserman, 2013,
  *"Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency
  Maps"*, ICLR workshop).
- `gradxinput`: **Gradient × Input** (Shrikumar, Greenside, Shcherbina & Kundaje, 2016, *"Not
  Just a Black Box..."*; formalized as one of several gradient-based attribution variants in
  Ancona, Ceolini, Öztireli & Gross, 2018, *"Towards Better Understanding of Gradient-Based
  Attribution Methods for Deep Neural Networks"*, ICLR).

`--cam-level patch` pools each 16x16 vision patch to one value purely so the *resolution* looks
like classic Grad-CAM's feature-map coarseness — a cosmetic resemblance, not the same
computation (no feature map, no channel pooling, no ReLU). **If this gets revisited, renaming
`--saliency gradcam` to something like `--saliency gradient`/`saliency` would avoid misleading
readers who know the original Grad-CAM paper.**

### Net assessment

The script is an honest, ad hoc pair of standard "what did the model look at / respond to"
probes, built directly against this DiT's own module structure (hence why it needs a hand-rolled
softmax recompute — SDPA hides the probabilities). It is not a published method's
implementation, and its docstring is already candid about the resulting caveats; the gap is that
the *names* (`gradcam`) imply more fidelity to the literature than the math delivers, and nothing
here engages with the self-attention / rollout literature at all (next section).

## 3. Self-attention, cross-attention, attention rollout: what each shows, and which this script has

| mechanism | implemented here? | what it would/does show |
|---|---|---|
| **Cross-attention, image** | **Yes** — `ImageAttentionCapture` | Which image patches (an 8x8 or 16x16 grid per camera) the action-chunk queries draw from in each of the 8 image-cross-attention blocks, averaged over heads/queries/layers. Tells you *where the action allocated attention*, camera by camera. |
| **Cross-attention, language** | **Yes** — `TextAttentionCapture` (`capture_text=True`) | Same idea over the instruction + chat-template tokens: which words the action draws from. |
| **Self-attention** | **No** | Odd-index blocks mix the action-chunk/state tokens *among themselves* (and, inside the VLM backbone, image/text tokens mix among themselves before the DiT ever sees them). Never hooked. Would show, e.g., whether an early timestep's action token is leaning on a later one (temporal coupling within the predicted horizon), or whether the vision backbone has already blended context across the whole frame before cross-attention narrows in. Its absence is exactly why the docstring says "state is invisible in both modes — it enters the DiT as part of `hidden_states`/state tokens, not as anything either capture hooks." |
| **Attention rollout** | **No** | Abnar & Zuidema, 2020, *"Quantifying Attention Flow in Transformers"*, ACL: propagate attention matrices recursively through every layer (treating each layer's attention as a linear mixing of the residual stream) to get an *effective* input→output attention, rather than reading one layer's raw weights in isolation. Without it, a bright cross-attention cell could still be diluted, amplified, or redirected by the self-attention layers interleaved around it — invisible in the current flat per-layer average. |

### 3.1 Illustrations

Plain-text diagrams, so they render as-is in any Markdown viewer (GitHub, VS Code preview,
`cat` in a terminal) with no renderer/plugin and no LaTeX toolchain needed. Every label uses the
same symbols as the prose and the glue-function formulas above ($\alpha_{ij}$, $\bar\alpha$,
$A^{(l)}$, node names $q_i$/$v_j$/$a_i$) on purpose: each diagram below is a direct, 1:1 spec for
a TikZ figure (nodes → `\node`, edges → `\draw`, the strong/medium/weak legend → line
width/opacity) — ask to "turn this into LaTeX" for any of them and that mapping is what will get
built, no re-design needed.

**Block interleaving.** The DiT's 32 blocks alternate self-attention (never captured) with
cross-attention (captured), and among the cross-attention blocks, text and image alternate on a
period set by `attend_text_every_n_blocks` (default 2, so every 4th block is text, the rest of
the even blocks are image):

```
block  0  [ TEXT  cross-attn ]  ← captured (TextAttentionCapture)
             │
block  1  [ SELF-attn        ]  ← NOT captured
             │
block  2  [ IMAGE cross-attn ]  ← captured (ImageAttentionCapture)
             │
block  3  [ SELF-attn        ]  ← NOT captured
             │
             ⋮   (this 4-block unit repeats ×8 → 32 blocks total)
             │
block 28  [ TEXT  cross-attn ]  ← captured
block 29  [ SELF-attn        ]  ← NOT captured
block 30  [ IMAGE cross-attn ]  ← captured
block 31  [ SELF-attn        ]  ← NOT captured
```

**Cross-attention, image** (`ImageAttentionCapture`). Action-chunk queries ($q_i$, $T$ of them)
attend to flattened image-patch tokens ($v_j$, $S$ of them — one camera's 8×8 grid, truncated to
6 here); line style encodes the recomputed softmax score $\alpha_{ij}$:

```
  action-chunk queries (T)              image tokens (S), 8x8 grid / camera

  q1  ====0.85====> v2
      ----0.55----> v3
      ····0.25·····> v5

  q2  ====0.80====> v2
      ····0.25·····> v6

  q3  ----0.40----> v4

  q4  ====0.85====> v3
      ····0.30·····> v5

  legend:  ====  strong (alpha > 0.7)   ----  medium (0.3-0.7)   ····  weak (< 0.3)

  alpha_ij = softmax_j( Q K^T / sqrt(d) ), averaged over heads & queries i
  per-token score (what attention_mass_in_mask sums inside a mask) = mean_i alpha_ij
```

**Cross-attention, language** (`TextAttentionCapture`). Same mechanism, right side is the
non-image token *sequence* (chat-template tokens plus the instruction span
`locate_token_span` finds):

```
  action-chunk queries        non-image token sequence (chat template + instruction)

  q1  ----0.30----> <sys>
      ====0.80====> "up"      ┐
                               │  instruction span
  q2  ====0.60====> "pick"    │  (located by locate_token_span)
      ····0.25·····> <\usr>   │
                               ┘
  q3  ====0.60====> "cube"
      ----0.30----> <usr>

  token order:  <sys>  <usr>  [ pick   up   cube ]  <\usr>
                               └────── span ──────┘

  attention_mass_in_span = sum_{j in span} alpha_bar_j  /  sum_j alpha_bar_j
```

**Self-attention** (never hooked). Action-chunk tokens exchanging information with *each other*
inside the odd-index blocks — every pair, both directions, no query/key-value split between two
different modalities. Shown as an adjacency matrix rather than crossing lines, since "every pair
is connected" is exactly what a fully-filled off-diagonal means:

```
        a1   a2   a3   a4   a5
   a1    ·    x    x    x    x
   a2    x    ·    x    x    x
   a3    x    x    ·    x    x
   a4    x    x    x    ·    x
   a5    x    x    x    x    ·

   x = attention edge (both directions)   · = self (excluded)

   action-chunk tokens a_1..a_T attend to EACH OTHER inside the odd-index
   DiT blocks -- never hooked by attention_overlay_eval.py.
```

**Attention rollout vs. this script's flat average.** What the script does (average a handful of
cross-attention layers in isolation) against what Abnar & Zuidema (2020) actually propose
(compose *every* layer's matrix, self-attention included, through the residual stream):

```
  (a) THIS SCRIPT: flat average             (b) ATTENTION ROLLOUT (not implemented)

  [ cross-attn L2   alpha^(2) ]              [ cross-attn L2   A^(2) ]
             │                                          │
     ┊ (self-attn L3 SKIPPED) ┊                [ self-attn  L3   A^(3) ]
             │                                          │
  [ cross-attn L6   alpha^(6) ]              [ cross-attn L6   A^(6) ]
             ⋮                                          ⋮

  alpha_bar = (1/8) * sum_{l in {2,6,...,30}} alpha^(l)    A_tilde = A^(31) A^(30) ... A^(1) A^(0)

  (layers read independently, then            (every layer's matrix composed through the
   averaged -- self-attention layers            residual stream, self-attention included --
   never enter the computation at all)          an "effective" input-to-output attention)
```

The closest published method to "cross-attention *and* self-attention, properly combined" for a
model that interleaves both (exactly this DiT's structure) is:

- Chefer, Gur & Wolf, 2021, *"Generic Attention-model Explainability for Interpreting Bi-Modal
  and Encoder-Decoder Transformers"*, ICCV — relevance propagation through both self- and
  cross-attention layers, signed by gradients, specifically built for encoder-decoder /
  bi-modal architectures like this one.
- Its single-stream predecessor, Chefer, Gur & Wolf, 2021, *"Transformer Interpretability Beyond
  Attention Visualization"*, CVPR, for ViT/BERT-style self-attention-only models.

Neither is implemented here; both would be natural upgrades (see §5).

## 4. What `attention_mass.ipynb` actually uses from this script

Only the **cross-attention** path, both modalities, never the gradient path:

- **Vision**: `AttentionBackend(policy, layers=None, seed=0, capture_text=True)` →
  `ImageAttentionCapture` → `data_processing.utils.eval_metrics.attention_mass_in_mask` (fraction
  of one camera's image-cross-attention mass that falls inside a `MaskVolume.foreground()`
  object mask).
- **Language**: the same `AttentionBackend`'s `TextAttentionCapture` →
  `eval_metrics.attention_mass_in_span` (fraction of the non-image-cross-attention mass inside
  the instruction's own token span, located via `eval_metrics.locate_token_span`).

`GradCAMBackend` / `--saliency gradcam` is **never called** from the notebook — no gradient-based
saliency appears in `attention_mass.ipynb` at all. Self-attention and rollout, not being
implemented in the script, are absent from the notebook for the same reason.

Real numbers from the one live run so far
(`080926_GraspCube_Discrete_Clear_400/checkpoint-30000`, episode 0, `context_camera`): vision
attention mass in the object mask runs ~0.067 → ~0.085 across steps 0-11 (raw frames 0-17) —
i.e. the large majority of image cross-attention mass lands *outside* the annotated object mask
throughout, which, per the caveats above, should be read as "allocation", not "the policy failed
to look at the object" (an 8x8 cell is coarse, and cells straddling the object boundary count as
outside). Language attention mass in the instruction's own token span sits at ~0.23, essentially
flat across the same steps — about a quarter of the language-cross-attention mass lands on the
instruction's own words, the rest on the surrounding (unchanging) chat-template tokens.

## 5. Can I see which modality (camera 1/2/3/4, or language) the action draws on at a given timestep?

Partially, with what already exists — but the notebook currently only looks at one hardcoded
camera (`CAMERA = "context_camera"`), not all of them.

**Camera vs. camera — directly comparable today.**
`ImageAttentionCapture.per_camera_maps(scores, n_cameras)` already splits every inference step's
image-cross-attention scores into one 2-D grid **per camera**, in `video_keys` order (located via
`image_mask` + `image_grid_thw`). Because every camera's tokens pass through the *same*
cross-attention block and the *same* softmax (over all image tokens of all cameras combined),
`sum(maps[i])` for camera `i` is a direct, apples-to-apples share of that block's attention
budget — no mask needed. The notebook just never loops over more than one camera. A
`per_camera_attention_share(maps: list[np.ndarray]) -> dict[int, float]` helper (sum each map,
normalize by the grand total across all cameras) plus a per-step loop over `video_keys` instead
of the single `CAMERA` would give exactly "which camera is the action looking at, over time" —
no new theory, just wiring that already exists.

**Camera(s) vs. language — comparable only as parallel trends, not as one pie.**
Image-cross-attention blocks and text-cross-attention blocks are **separate blocks** with
independent softmaxes over disjoint key sets (`dit.py`'s even-index routing: a block either
cross-attends to image tokens or to text tokens, never both in the same softmax). There is no
layer where an action-chunk query distributes probability across both image and language tokens
at once, so "60% image / 40% language" is not a meaningful single distribution to report. The two
masses this notebook already produces (per-camera image mass, instruction-span language mass)
can only be read side by side as two parallel time series — e.g. "vision mass rose while language
mass stayed flat at step 9-11" — not combined into a normalized modality split. Flagging this so
a future stacked bar/pie chart doesn't silently imply a comparison the attention math doesn't
support.

## 6. Proposed extensions, each anchored to a specific prior work

1. **Attention rollout across the full 32-block stack** (Abnar & Zuidema, 2020). Would turn the
   current flat per-layer average into an *effective* input→output attention that accounts for
   how self-attention layers redistribute what the cross-attention layers pick up — directly
   answers the module docstring's own "averaging ... hides disagreement between [layers]" caveat,
   and would make the vision/language masses reported here more defensible as an "end-to-end"
   measure rather than a snapshot of 8 isolated layers.
2. **Bi-modal relevance propagation** (Chefer, Gur & Wolf, 2021, ICCV, "Generic Attention-model
   Explainability..."). The principled version of (1) for a model that mixes self- and
   cross-attention, using gradients to sign relevance (so attention that *suppresses* a token is
   distinguished from attention that *supports* it) — would also finally bring self-attention
   into the picture, closing the "state is invisible" gap the docstring names.
3. **True Grad-CAM at a late vision-tower feature map** (Selvaraju et al., 2017), rather than raw
   `pixel_values`. Sitting between the 8x8 attention grid and the 256x256 raw-gradient map in
   resolution, and — because it's computed on post-encoder features rather than raw pixels —
   likely less noisy than the current gradient backend (the docstring already notes the gradient
   maps are "markedly more scattered and harder to read than the attention maps").
4. **SmoothGrad** (Smilkov, Thorat, Kim, Viégas & Wattenberg, 2017, *"SmoothGrad: removing noise
   by adding noise"*) applied to the existing `GradCAMBackend`: average the gradient over several
   noised copies of `pixel_values` to denoise exactly the speckled-gradient problem `cam_smooth`'s
   Gaussian blur currently papers over post hoc.
5. **Integrated Gradients** (Sundararajan, Taly & Yan, 2017, *"Axiomatic Attribution for Deep
   Networks"*, ICML) as a principled alternative to the single-point gradient: satisfies
   completeness (attributions sum to the actual output difference from a baseline), which would
   give a theoretically grounded way to handle the heavy-tailed-gradient problem the docstring
   currently works around with an ad hoc 99th-percentile color-scale clip.
6. **Per-camera + per-modality temporal breakdown** — the direct implementation of §5's
   camera-vs-camera answer: loop `AttentionBackend.compute` over all `video_keys` (not one
   hardcoded `CAMERA`) each step, plot `per_camera_attention_share` as a multi-line/stacked-area
   chart alongside the existing language-mass-over-time line. Needs no new theory, just extending
   `attention_mass.ipynb`'s existing per-step loop.
7. **Per-layer / per-head disagreement** (Michel, Levy & Neubig, 2019, *"Are Sixteen Heads Really
   Better Than One?"*, NeurIPS; Voita, Talbot, Moiseev, Sennrich & Titov, 2019, *"Analyzing
   Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned"*,
   ACL). Instead of collapsing 8 layers × H heads into one mean (as `mean_scores` does today),
   report per-layer or per-head masses to check whether a handful of heads specialize on the
   task-relevant region while the rest stay diffuse — a direct test of the module docstring's own
   "averaging over 8 layers and all heads hides disagreement between them" caveat, and a cheap
   addition since `--layers` already exists as a CLI knob for restricting which layers are hooked.

None of the above are implemented yet; this section is a menu of options; happy to build out
whichever ones look valuable once you've picked a priority.
