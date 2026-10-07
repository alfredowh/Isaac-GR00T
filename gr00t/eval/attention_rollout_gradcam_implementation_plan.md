# Implementation plan: closing the gaps in `attention_overlay_eval.py`

Companion to `attention_overlay_eval.md` (which explains what the script does today and why
raw attention / raw gradients aren't "explanations"). That doc's §6 already lists candidate
extensions by paper; this doc goes one level further for each one: a **concrete existing
implementation** to adapt from, and a feasibility note anchored in this repo's actual DiT code
(`gr00t/model/modules/dit.py`), not a from-scratch design. **Nothing here is implemented yet** —
this is a menu to prioritize from.

## Implementation status (2026-10-07)

Implemented additively in `attention_overlay_eval.py` (section "Extended methods"; the existing
`AttentionBackend` / `GradCAMBackend` and their CLI modes are unchanged, verified bit-identical):

| plan item | class | CLI `--saliency` |
|---|---|---|
| #1 self-attention + state/action/padding row split | `ResolvedAttentionBackend` (`ResolvedAttention`, `QueryLayout`) | `resolved` |
| #5 timestep-resolved aggregation | same (`scores_per_step`, `scores_per_layer`) | `resolved` |
| #2 relevance propagation (Chefer et al. DETR rules) | `RelevanceBackend(mode="grad_attn" \| "attn")` | `relevance` |
| #3 real Grad-CAM at a vision block | `FeatureGradCAMBackend` | `feature_gradcam` |
| #4 Integrated Gradients (+ completeness check, zeros/blur baseline) | `IntegratedGradientsBackend` | `ig` |
| #6 erasure test | `OcclusionProbe` | — |

Showcase: `data_processing/evaluation/attention_methods.ipynb`. Cross-checkpoint
metrics: `data_processing/evaluation/attention_metrics.ipynb` (driving code in
`data_processing/utils/attribution.py`, metric math in `utils/eval_metrics.py`). SmoothGrad /
Expected Gradients were not implemented (same cost class as IG, see the tiering below).

Things the build turned up that refine the plan:

- **Padding rows.** This checkpoint has `action_horizon=40` but decodes 16 steps, so the query
  stream is 1 state + 16 decoded + 24 padding rows. The legacy average is over all 41; the new
  backends default to the 16 decoded rows (`rows="action"`), and the gradient target is
  `sum(action²)` over the decoded region only (`GradCAMBackend` differentiates the padding too).
- **The vision field of view.** The processor centre-crops 95% of each frame at eval time; masks
  must be cropped the same way before mass-in-mask (`eval_metrics.center_crop`).
- **The encoder side of the relevance chain** is `vl_self_attention` (4 self-attention layers
  over the backbone tokens), which sits between the VLM and the DiT — fact 3's "one shared source
  sequence" is mixed there before the DiT reads it.
- **IG does not converge on this policy.** Completeness error did not shrink with steps (up to
  256) in bf16, fp32, or fp32 without TF32; autograd matched finite differences where `f` is
  smooth, so the gradients are right, but `f` is rough along the interpolation path. IG maps are
  reported with their `rel_error` and are not used as a headline metric.

## Architecture facts that constrain every option below

Traced directly from `dit.py` and `attention_overlay_eval.py`, since they decide what's easy vs.
hard to adapt from published code:

1. **`attn1` is reused for both self- and cross-attention.** `BasicTransformerBlock.attn1` is the
   *same* `diffusers.models.attention.Attention` module whether the block is self-attention (odd
   index, `encoder_hidden_states=None`) or cross-attention (even index). `_AttentionScoreAccumulator
   ._make_hook` already hooks `attn1`'s forward and explicitly does `if hidden is None: return #
   self-attention call; nothing to do` (`attention_overlay_eval.py:166`). Capturing self-attention
   is therefore *not* new hook plumbing — it's registering that same hook on the odd-index blocks
   too, and replacing the early-return with the self-attention case: `k = attn.to_k(query_in)`
   instead of `attn.to_k(encoder_hidden_states)`.
2. **The DiT's cross-attention is one-directional.** `AlternateVLDiT.forward` only ever updates
   `hidden_states` (the action/state query stream, length T); `encoder_hidden_states` (the VLM
   backbone output, length S) is read from but never written to by any DiT block. There is no
   "image attends back to action" or "text attends back to action" direction to model. This is
   structurally DETR's decoder (object queries self-attend + cross-attend to one fixed encoder
   memory), **not** LXMERT/VisualBERT-style bidirectional co-attention — which simplifies which
   published method applies cleanly (see §2 below).
3. **Image and text tokens are one shared source sequence, not two.** `image_attention_mask` and
   `non_image_attention_mask` (`dit.py`, `AlternateVLDiT.forward`) are both masks over the *same*
   `encoder_hidden_states` tensor of length S. A relevance/rollout vector over "the source" is one
   S-length object with image/text as a label on each position, not two separate matrices to
   reconcile across blocks.
4. **The query stream is state+action concatenated, not action alone.** `gr00t_n1d7.py:248`:
   `sa_embs = torch.cat((state_features, action_features), dim=1)`, with
   `state_features` shaped `[B, 1, D]` (one token, row 0) and `action_features` shaped
   `[B, action_horizon, D]`. `sa_embs` *is* `hidden_states` — the query stream for both the
   self-attention blocks and the cross-attention blocks. So the state token already participates
   in every cross-attention block's softmax today (it's query row 0), but `_accumulate`'s
   `scores = probs.mean(dim=1).mean(dim=1)[0]` (`attention_overlay_eval.py:209-210`) averages over
   *all* T query rows together — state and action-chunk rows blended into one number, with state
   diluted to roughly `1/(1+action_horizon)` of the mean (~6% at a 16-step horizon). This means
   the **existing, shipped** image/language mass numbers already have a small, unseparated state
   contribution baked in — not literally invisible, just not reportable as its own signal. Fixing
   this needs no new hook, just splitting row 0 from rows 1..end *before* the query-axis mean, in
   both the new self-attention capture (§1 below) and the existing cross-attention capture — this
   is the only way to get "the state token's own attention to image/language/action" as a
   genuinely separate time series rather than a hidden ingredient in the current plots.
5. **Timestep accumulation already happens, just undifferentiated.** `_accumulate`'s hook fires
   once per denoising step (the Euler loop re-invokes each block every step) and every call
   increments the same running `_sum`/`_n` (`attention_overlay_eval.py:206-218`) — i.e. it already
   averages over denoising timesteps, exactly what DAAM does deliberately for Stable Diffusion,
   except here it's accidentally fused into the same mean as the layer/head average, so you can't
   currently ask "does early-step attention differ from late-step attention" (relevant since later
   denoising steps are closer to the final action and plausibly more decision-relevant).

## Candidate methods, each anchored to an existing implementation

### 1. Self-attention capture (prerequisite for #2)

- **What**: hook the odd-index `attn1` calls the same way image/text cross-attention is hooked
  (fact 1 above). Gives, per self-attention block, which action-chunk/state tokens mix with which.
- **Reference**: nothing to import — it's a ~10-line modification of the *existing*
  `_AttentionScoreAccumulator._accumulate` in this file, per fact 1. No external library has this
  pre-built because it's specific to this exact module reuse pattern.
- **Feasibility**: low effort, no new theory. This is the prerequisite every rollout/relevance
  method below needs, since none of them can compose across self+cross-attention blocks if
  self-attention was never captured in the first place.
- **Do this alongside it, not as a separate step**: per fact 4, split query row 0 (state) from
  rows 1..end (action-chunk) *before* averaging over the query axis — in this new self-attention
  hook and in the existing `ImageAttentionCapture`/`TextAttentionCapture`. Without that split,
  "self-attention capture" gives you the state↔action mixing matrix but the cross-attention
  numbers still silently blend state's contribution into the action-chunk's, which is the actual
  gap in the question "does this show state's attention to image/language" — the state token was
  always structurally in that computation, it just isn't separated out in what gets reported.

### 2. Attention rollout (Abnar & Zuidema, 2020) / gradient-weighted relevance (Chefer, Gur & Wolf, 2021)

Two existing, maintained reference implementations, at two different levels of fidelity:

- **Plain rollout** — `jacobgil/vit-explain`
  ([`vit_rollout.py`](https://github.com/jacobgil/vit-explain/blob/main/vit_rollout.py)). Algorithm,
  confirmed by reading the file: fuse heads (mean/max/min), **discard the bottom `discard_ratio`
  attention values** (keeps the map from being swamped by near-uniform low-attention noise — not
  in Abnar & Zuidema's original paper, a practical addition), add a `0.5·I` residual term,
  row-normalize, then `result = A_l @ result` recursively through the layers. This version
  self-attention-only (ViT) — doesn't by itself handle this DiT's interleaved cross-attention.
- **Gradient-weighted rollout** — same repo,
  [`vit_grad_rollout.py`](https://github.com/jacobgil/vit-explain/blob/main/vit_grad_rollout.py):
  identical recursion, but `attention_heads_fused = (attention * grad).mean(heads)` with negative
  values zeroed before the discard-and-rollout step — makes the result class/output-specific
  instead of generic, directly addressing the "attention is not explanation" critique by only
  rolling forward the attention that the gradient says actually mattered for *this* output.
- **The version that actually fits this architecture** — `hila-chefer/Transformer-MM-Explainability`
  ([`lxmert/lxmert/src/ExplanationGenerator.py`](https://github.com/hila-chefer/Transformer-MM-Explainability/blob/main/lxmert/lxmert/src/ExplanationGenerator.py)).
  Confirmed by reading the file: it maintains running relevance matrices (`R_t_t`, `R_i_i` for each
  modality's self-attention, `R_t_i`/`R_i_t` for cross-modal), updated layer by layer via two rules:
  - `apply_self_attention_rules` (their "rules 6+7") for self-attention blocks: `R_add =
    cam_self @ R`, where `cam_self = avg_heads(cam, grad)` is the gradient-weighted,
    negative-clamped attention (`cam.clamp(min=0)`), not the raw softmax.
  - `apply_mm_attention_rules` (their "rules 10+11") for cross-attention blocks, with a
    `handle_residual` normalization step (subtract and re-add identity before dividing by row sum)
    before composing the cross-modal relevance.
  LXMERT's version is bidirectional (both modalities attend to each other), more machinery than
  this DiT needs per fact 2 above. The **closer worked example in the same repo is `DETR.ipynb`**
  — DETR's decoder (object queries self-attend + cross-attend to one fixed encoder memory, no
  reverse direction) is the same shape as this DiT's query stream attending to image/text. Given
  fact 3 (image+text are one shared source), this reduces further than even DETR's case: one
  `R_aa` (action self-relevance, init identity) and one `R_as` (action→source relevance, init
  zero, S = combined image+text length), updated by rule 6+7 on odd blocks and rule 10+11 (with
  the image/text mask substituted for "which subset of S this block can see") on even blocks.
- **Feasibility**: medium. Needs #1 done first, needs gradients (so it's a backward pass, same
  `__wrapped__` bypass `GradCAMBackend` already solved for this model's `@torch.no_grad()`
  decorators), and needs the rule-6/7 + rule-10/11 update logic adapted from `ExplanationGenerator.py`
  to this DiT's one-directional, single-shared-source structure — not copy-paste, but a direct
  simplification of code that already exists and already handles self+cross-attention composition.
- **Does not replace #3/#4 (Grad-CAM/gradient saliency), only plain rollout.** The gradient here is
  taken only as far back as each layer's own `attn_probs` tensor — an intermediate node confined
  to the attention pathway — never all the way to `pixel_values`. The recursive product in
  `apply_self_attention_rules`/`apply_mm_attention_rules` only ever multiplies attention matrices
  together, so it is structurally blind to any contribution that reaches the output through the
  FFN sublayers, residual connections, or the state encoder's own processing — exactly the same
  blind spot plain rollout has, just with the attention side of the story filtered by gradient
  sign instead of taken raw. It also only ever reports at the attention-token grid resolution,
  never at pixel resolution. So this item upgrades/replaces plain Abnar & Zuidema rollout; it does
  not make #3/#4 redundant — those still answer a question this can't (is the output sensitive to
  a path that never went through attention at all). One efficiency note: both need a backward
  pass through the same scalar (`sum(action_pred**2)`), so the same `.backward()` call can feed
  both — read `pixel_values.grad` for #3/#4 and each layer's `attn_probs.grad` for this, off one
  graph, rather than running two separate backward passes.

### 3. Real Grad-CAM at a late vision-tower feature map (Selvaraju et al., 2017)

- **Reference**: `jacobgil/pytorch-grad-cam` — supports Vision Transformers via a
  `reshape_transform` argument that reshapes the flattened token sequence at a chosen layer back
  into a spatial `(H, W, C)` grid before the channel-wise gradient pooling. Alternatively,
  `captum.attr.LayerGradCam` (part of Meta's Captum library, `pip install captum`) implements the
  same rule generically for any named `nn.Module` layer: pick a late layer of the Qwen2/3VL vision
  tower, pass it as `layer=`, and Captum handles the channel-weighted-by-gradient pooling and
  ReLU automatically.
- **Feasibility**: medium. The backward-pass plumbing (`__wrapped__` bypass, seeded denoising)
  that `GradCAMBackend` already built is reusable as-is; what's missing is picking a specific late
  vision-tower layer to hook instead of differentiating straight to `pixel_values`, and handling
  the merge-aware patch reordering (already solved in `_grad_to_maps`) at that layer's coarser
  resolution instead of the pixel grid.

### 4. SmoothGrad / Integrated Gradients (already named in `attention_overlay_eval.md` §6.4-5)

- **Reference**: both are built into Captum off the shelf — `captum.attr.NoiseTunnel` wraps any
  existing attribution (including a hand-rolled one) to apply SmoothGrad averaging over noised
  inputs; `captum.attr.IntegratedGradients` is a direct drop-in needing only a baseline input (e.g.
  all-gray `pixel_values`) and the existing forward path.
- **Feasibility**: low-medium — mechanically these wrap the *existing* `GradCAMBackend` forward
  pass (seeded, `__wrapped__`-bypassed) multiple times; the hard part already built is reused
  verbatim, this just adds a loop and, for Integrated Gradients, a baseline choice.

### 5. DAAM-style timestep-resolved aggregation (Tang et al., 2023, *"What the DAAM"*)

- **Reference**: `castorini/daam` — for Stable Diffusion's U-Net, aggregates cross-attention
  across denoising timesteps *and* U-Net resolutions by upscaling each to a common grid before
  averaging, rather than flattening timestep into the same mean as everything else.
- **Feasibility**: low — per fact 5, the accumulation machinery already exists in
  `_AttentionScoreAccumulator`; this is "don't flatten `_n` across timesteps and layers into one
  scalar count," instead keep a per-timestep running sum so `mean_scores()` can report early- vs.
  late-denoising-step attention separately. Smallest change on this list with a direct, named
  precedent for exactly this architecture class (diffusion models with cross-attention).

### 6. Faithfulness validation (not a visualization method — a check on all of the above)

Per the earlier discussion: none of 1-5 are "explanations" until validated against a falsifiable
test. Two existing, ready-made options instead of hand-rolling one:
- **`captum.metrics.infidelity`** — measures expected mean-squared error between the attribution
  and the actual output change under a perturbation; works with any attribution function (Captum's
  own, or a wrapped call into this script's `AttentionBackend`/`GradCAMBackend`).
- **`captum.metrics.sensitivity_max`** — the robustness/fragility check (Ghorbani et al. 2019's
  concern): how much the attribution itself changes under small input perturbations.
- A simpler, no-dependency option that needs no library: a direct **erasure test** — occlude the
  region a method flags as important in `pixel_values`, rerun `policy.get_action`, compare the
  predicted action chunk's shift against occluding an equal-area random control region. This is
  buildable from pieces `GradCAMBackend` already has (the `__wrapped__` forward call, seeding) and
  gives a measured, falsifiable "did this region matter" answer instead of a plausible-looking map.

## Suggested priority order, retargeted for cross-checkpoint evaluation

The original priority order above was framed around explaining one rollout once. The actual use
case is evaluating a baseline checkpoint against other methods — i.e. running this across
**(checkpoints × episodes × frames)**, not once. That changes the deciding factor: cost per call
now multiplies, so the backward-pass-heavy options have to be reserved for a validation subset
rather than the full sweep. Retiered on that basis:

**Tier 1 — run on every checkpoint, every episode (forward-only, no backward pass):**
1. **#1 (self-attention capture + the state/action row split)** — no backward pass, one extra
   hook; gives state-vs-action-chunk attention as a comparable metric across methods.
2. **#5 (timestep-resolved aggregation)** — same hooks, just stop collapsing the denoising-step
   axis; lets you compare *when during denoising* each method's attention locks onto the object.
3. Per-camera breakdown (already mechanically present, `attention_overlay_eval.md` §5) — cheap,
   directly comparable across methods.

**Tier 2 — run on every checkpoint, a representative episode subset (one backward pass each, same
cost class as today's `GradCAMBackend`):**
4. **#2 (gradient-weighted relevance/rollout)** — a causally-filtered version of attention mass,
   same single-backward-pass cost as what's already run today.
5. **#3 (real Grad-CAM)** — an independent, non-attention importance signal at the same cost;
   the cross-check partner to attention mass.

**Tier 3 — spot-check only, a small fixed frame set per checkpoint, not a full sweep:**
6. **#4 (Integrated Gradients)** — 20-50x the cost of Tier 2, since each of the M steps re-runs
   the whole denoising loop; use it to validate Tier 1/2's conclusions on a given checkpoint
   aren't saturation artifacts, not as a per-episode metric. Skip SmoothGrad/Expected Gradients —
   same cost class as IG, and IG already gives the completeness-guaranteed version, so there's no
   reason to pay for both.
7. **#6 (faithfulness/erasure test)** — cheaper than IG (forward-only, no backward pass) but
   still extra `policy.get_action` calls per probed region; run periodically per checkpoint as an
   audit of whether the Tier 1/2 metrics are trustworthy for that checkpoint, rather than on every
   episode.

Nothing above is implemented yet. Flag which of these to prioritize and I'll scope the actual
diff against `attention_overlay_eval.py` for that one.

## Evaluation metrics for cross-checkpoint comparison (beyond attention mass)

Attention mass (fraction of attention/relevance inside the object mask or instruction span) is
the starting point already in `attention_mass.ipynb`, but comparing methods benefits from metrics
that catch different failure modes than mass alone:

- **The same "mass in mask" computation on the Tier-2 signals** — Grad-CAM mass and
  relevance/rollout mass in the object mask, run alongside attention mass. A method that scores
  higher on all three independent signals at once is a far stronger claim than any one alone (the
  complementary-signals point from earlier in this doc, turned into an actual comparison design).
- **Concentration/entropy of the distribution**, not just mass inside the mask. Shannon entropy
  of the per-patch attention (or relevance) distribution catches something mass-in-mask can't: a
  method can have decent mass-in-mask while still being diffuse everywhere else (barely above
  chance), versus another method sharply peaked on the object — two methods with identical
  mass-in-mask can have very different entropy.
- **State token's own attention share** (capturable via the row-split in #1/fact 4) — does the
  state token lean on image/language differently across methods — an axis mass-in-mask can't see
  at all today, since it currently blends state into the action-chunk average silently.
- **Per-camera attention share over time** — which camera each method actually relies on.
  Directly sim2real-relevant: a method trained with more domain randomization shifting reliance
  toward the wrist camera (plausibly more robust to background/lighting changes than a static
  scene camera) is a concrete, reportable difference mass-in-mask alone doesn't surface.
- **Stability across denoising steps / across the episode** — variance of attention-mass (or
  relevance-mass) across consecutive denoising steps within one inference call, or across
  consecutive timesteps in the episode. A jittery, unstable pattern plausibly correlates with
  brittleness; comparing stability across methods is a metric mass alone doesn't capture.
- **The erasure/faithfulness delta itself, as a scalar metric** — how much the predicted action
  changes when occluding the region a method flags as important, vs. occluding a random
  equal-area region, aggregated over episodes per checkpoint. The closest thing to a causally
  validated metric rather than a correlational one — plausibly the strongest single number for a
  paper claim, cost permitting on a subset.
- **Correlation with task success / sim2real gap**, tying back to the gap-metrics work already in
  this repo — does higher mass-in-object-mask (or higher relevance-mass, or a better erasure
  delta) actually correlate with lower sim2real gap or higher success rate across checkpoints?
  This is the metric that would turn "this method attends better" into "attending better is why
  this method transfers better."

## References

**Papers**

- Abnar, S. & Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. ACL.
  [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
- Chefer, H., Gur, S. & Wolf, L. (2021). *Generic Attention-model Explainability for Interpreting
  Bi-Modal and Encoder-Decoder Transformers*. ICCV (Oral).
  [arXiv:2103.15679](https://arxiv.org/abs/2103.15679)
- Chefer, H., Gur, S. & Wolf, L. (2021). *Transformer Interpretability Beyond Attention
  Visualization*. CVPR. [arXiv:2012.09838](https://arxiv.org/abs/2012.09838)
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. & Batra, D. (2017). *Grad-CAM:
  Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
  [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Simonyan, K., Vedaldi, A. & Zisserman, A. (2014). *Deep Inside Convolutional Networks:
  Visualising Image Classification Models and Saliency Maps*. ICLR Workshop.
  [arXiv:1312.6034](https://arxiv.org/abs/1312.6034)
- Shrikumar, A., Greenside, P., Shcherbina, A. & Kundaje, A. (2016/2017). *Not Just a Black Box:
  Learning Important Features Through Propagating Activation Differences* (Gradient×Input).
  [arXiv:1605.01713](https://arxiv.org/abs/1605.01713)
- Sundararajan, M., Taly, A. & Yan, Q. (2017). *Axiomatic Attribution for Deep Networks*
  (Integrated Gradients). ICML. [arXiv:1703.01365](https://arxiv.org/abs/1703.01365)
- Smilkov, D., Thorat, N., Kim, B., Viégas, F. & Wattenberg, M. (2017). *SmoothGrad: removing
  noise by adding noise*. [arXiv:1706.03825](https://arxiv.org/abs/1706.03825)
- Tang, R., Liu, L., Pandey, A., Jiang, Z., Yang, G., Kumar, K., Stenetorp, P., Lin, J. & Ture, F.
  (2023). *What the DAAM: Interpreting Stable Diffusion Using Cross Attention*. ACL.
  [arXiv:2210.04885](https://arxiv.org/abs/2210.04885)
- Jain, S. & Wallace, B. C. (2019). *Attention is not Explanation*. NAACL.
  [arXiv:1902.10186](https://arxiv.org/abs/1902.10186)
- Serrano, S. & Smith, N. A. (2019). *Is Attention Interpretable?*. ACL.
  [arXiv:1906.03731](https://arxiv.org/abs/1906.03731)
- Wiegreffe, S. & Pinter, Y. (2019). *Attention is not not Explanation*. EMNLP.
  [arXiv:1908.04626](https://arxiv.org/abs/1908.04626)
- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M. & Kim, B. (2018). *Sanity Checks
  for Saliency Maps*. NeurIPS. [arXiv:1810.03292](https://arxiv.org/abs/1810.03292)
- Ghorbani, A., Abid, A. & Zou, J. (2019). *Interpretation of Neural Networks is Fragile*. AAAI.
  [arXiv:1710.10547](https://arxiv.org/abs/1710.10547)
- Petsiuk, V., Das, A. & Saenko, K. (2018). *RISE: Randomized Input Sampling for Explanation of
  Black-box Models*. BMVC. [arXiv:1806.07421](https://arxiv.org/abs/1806.07421)
- Yeh, C.-K., Hsieh, C.-Y., Suggala, A., Inouye, D. I. & Ravikumar, P. (2019). *On the (In)fidelity
  and Sensitivity of Explanations*. NeurIPS. [arXiv:1901.09392](https://arxiv.org/abs/1901.09392)
- Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS.
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Kokhlikyan, N. et al. (2020). *Captum: A unified and generic model interpretability library for
  PyTorch*. [arXiv:2009.07896](https://arxiv.org/abs/2009.07896)

**Code**

- [jacobgil/vit-explain](https://github.com/jacobgil/vit-explain) — plain and gradient-weighted
  attention rollout (`vit_rollout.py`, `vit_grad_rollout.py`).
- [hila-chefer/Transformer-MM-Explainability](https://github.com/hila-chefer/Transformer-MM-Explainability)
  — bimodal/encoder-decoder relevance propagation (`lxmert/lxmert/src/ExplanationGenerator.py`,
  `DETR.ipynb`, `CLIP_explainability.ipynb`).
- [jacobgil/pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) — Grad-CAM family with
  Vision Transformer support via `reshape_transform`.
- [castorini/daam](https://github.com/castorini/daam) — diffusion attentive attribution maps,
  timestep- and resolution-aware cross-attention aggregation for diffusion models.
- [pytorch/captum](https://github.com/pytorch/captum) — `LayerGradCam`, `IntegratedGradients`,
  `NoiseTunnel`, `metrics.infidelity`, `metrics.sensitivity_max`.
