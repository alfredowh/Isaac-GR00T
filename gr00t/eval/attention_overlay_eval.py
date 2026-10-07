#!/usr/bin/env python3
"""Open-loop eval that renders *what the policy is responding to* over each camera frame.

Same replay loop as ``gr00t/eval/open_loop_eval.py`` (ground-truth states in, predicted
actions out, no robot), with a saliency heatmap painted over the input frames as a video.

Two modes, answering genuinely different questions — ``--saliency``:

    attention   Where the model LOOKED. DiT action->image cross-attention. Forward-only and
                cheap, but 8x8 per camera and attention is not causation.
    gradcam     What the output is SENSITIVE TO. Gradient of the predicted action chunk
                w.r.t. pixel_values. Needs a backward pass through the denoising loop and the
                VLM (much heavier), but resolves at the vision input grid — typically 256x256,
                32x the spatial detail.

Neither proves the model *used* a region correctly. Attention shows allocation, gradient shows
local sensitivity; a high gradient means the prediction moves when that pixel moves, which is
still not evidence of deliberate, correct use. Treat both as hypothesis-generating.

An empirical caution from this repo: the better-scoring `dobot_optical_gear_pick` policy
(MSE 0.000082) showed MORE background attention than the worse cotrain checkpoint (0.000896).
Heatmap tidiness does not predict accuracy.

Reproducibility
---------------
The flow-matching loop starts from ``torch.randn`` (gr00t_n1d7.py:335), so predictions — and
the reported MSE — vary run to run unless seeded. Both modes call ``torch.manual_seed(--seed)``
before every inference. Measured drift when unseeded: 0.000064 -> 0.000089 MSE on a 96-step
trajectory, ~20%. Small MSE differences between runs mean nothing without a fixed seed.

With a matched ``--seed`` and ``--denoise-steps``, both modes produce *identical* predictions
(verified: 0.000064 / 0.005259 either way) — the saliency machinery only observes.

What the attention heatmap actually is
--------------------------------------
``AlternateVLDiT`` (gr00t/model/modules/dit.py) interleaves its 32 blocks:

    even idx, idx % (2*attend_text_every_n_blocks) == 0  -> cross-attend to TEXT tokens
    even idx, otherwise                                  -> cross-attend to IMAGE tokens
    odd idx                                              -> self-attention

For this checkpoint that puts image cross-attention at blocks [2, 6, 10, 14, 18, 22, 26, 30].
On each of those we recompute ``softmax(Q Kᵀ / sqrt(d))`` from the block's own ``to_q``/``to_k``
(the model runs SDPA, which never materializes the probabilities), average over heads and over
the action-chunk queries, and keep the column per image token. That vector is the model's
attention mass per image patch — higher = the action prediction drew more from that patch.

Scores are accumulated over every denoising step of every inference call, then averaged.

Mapping tokens back to pixels
-----------------------------
Qwen3VL emits ``image_grid_thw`` patches per image and merges ``spatial_merge_size**2`` of them
into one token, so a 480x640 frame becomes an 8x8 token grid here. The heatmap is therefore
genuinely 8x8, bilinearly upscaled to the frame — it shows coarse regions, not fine edges. Do
not read pixel-level precision into it.

Image tokens for the N cameras appear as N contiguous runs in the sequence, in the same order
as ``modality_config['video'].modality_keys``. The runs are located from ``image_mask`` and
split by the per-image token counts derived from ``image_grid_thw``.

What the gradcam heatmap actually is
------------------------------------
``d/d(pixel_values) sum(action_pred**2)``, i.e. how strongly the whole predicted chunk responds
to each input pixel. ``pixel_values`` is ``(n_patches, C*temporal*p*p)`` in Qwen2/3VL's
*merge-aware* order (not raster): flat index n decodes as ``(t, h_block, w_block, mh, mw)`` with
true position ``row = h_block*merge + mh``, ``col = w_block*merge + mw``. Verified by rebuilding
the image from ``pixel_values`` — ``--debug-reconstruct`` writes it out, and a coherent photo
proves the de-permutation (a wrong one is visibly block-shuffled).

``--cam-level patch`` (default) reduces each patch to one value, giving a ``grid_h x grid_w``
map — coarse, like classic Grad-CAM, which operates at feature-map not pixel resolution.
``--cam-level pixel`` keeps the full 256x256, which is really vanilla gradient saliency and is
markedly noisier.

Gradient magnitudes are heavy-tailed here: p99 is only ~15-25% of the max, so scaling the colour
map to the max renders the overlay almost uniformly flat. ``--vmax-percentile`` (default 99)
exists for this; set it to 100 for plain min-max.

Caveats worth keeping in mind
-----------------------------
- Attention is not causation. A bright patch is where the model attended, not proof it used
  that information correctly.
- Gradients are not importance either — they are *local* sensitivity, valid only for
  infinitesimal perturbations, and are known to be noisy for large models. In practice on this
  checkpoint the gradient maps are markedly more scattered and harder to read than the
  attention maps; do not assume the higher resolution means more insight.
- `AttentionBackend(..., capture_text=True)` also captures the DiT's text-attending layers via
  `TextAttentionCapture`, giving per-language-token scores (`last_language_tokens`) alongside the
  image ones. State is still invisible in both modes: it enters the DiT as part of
  `hidden_states`/state tokens, not as anything either capture hooks.
- Averaging over 8 layers and all heads hides disagreement between them. Use --layers to
  inspect a single layer if a specific one is of interest.

Extended methods (additive; ``attention`` and ``gradcam`` above are unchanged)
------------------------------------------------------------------------------
See ``attention_rollout_gradcam_implementation_plan.md`` for the reasoning and literature.

    resolved          ResolvedAttentionBackend — forward-only. Keeps attention separate per
                      denoising step, block and query row (state token / decoded action rows /
                      padding rows), and also records the DiT self-attention blocks. This is what
                      makes the state token visible.
    relevance         RelevanceBackend — encoder-decoder relevance propagation (Chefer, Gur &
                      Wolf 2021) through vl_self_attention and every DiT block; 'grad_attn' needs
                      one backward pass through the action head only, 'attn' none.
    feature_gradcam   FeatureGradCAMBackend — real Grad-CAM on a vision-tower block's output.
    ig                IntegratedGradientsBackend — Integrated Gradients on pixel_values, with a
                      completeness check per call. ig_steps x the cost of gradcam.

``OcclusionProbe`` (no CLI mode) is the erasure/faithfulness test used to validate any of them.
The gradient-based extended methods differentiate only the decoded action region (first
``len(action.delta_indices)`` rows, real action dims), not the padded tensor ``gradcam`` uses.

Examples
--------
    cd /home/sharan/Isaac-GR00T

    # attention (default, cheap)
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/eval/attention_overlay_eval.py \
        --model-path /home/sharan/G1_gear_cotrain/checkpoint-20000 \
        --dataset-path /home/sharan/cotrain/g1_gear_tcp_2.1_optical \
        --embodiment-tag new_embodiment \
        --traj-ids 0 1 2 \
        --steps 350 --action-horizon 16 \
        --output-dir /home/sharan/attn_overlay

    # grad-cam (high resolution; --denoise-steps 1 keeps activation memory down)
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/eval/attention_overlay_eval.py \
        --model-path /home/sharan/G1_gear_cotrain/checkpoint-20000 \
        --dataset-path /home/sharan/cotrain/g1_gear_tcp_2.1_optical \
        --embodiment-tag new_embodiment \
        --traj-ids 0 --steps 350 --action-horizon 16 \
        --saliency gradcam --denoise-steps 1 --debug-reconstruct \
        --output-dir /home/sharan/gradcam_overlay

    Note: this script is tyro-based, so booleans are bare flags (``--debug-reconstruct``,
    ``--no-show-raw``) — unlike the draccus-based inference clients, which need
    ``--flag true``.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Any
import warnings

import cv2
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType
from gr00t.eval.open_loop_eval import parse_action_gr00t, parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype
import numpy as np
import torch
import tyro


warnings.simplefilter("ignore", category=FutureWarning)


# --------------------------------------------------------------------------------------
# Attention capture
# --------------------------------------------------------------------------------------


class _AttentionScoreAccumulator:
    """Shared softmax-recompute + accumulate machinery for one set of DiT cross-attention hooks.

    Identical whether the hooked blocks cross-attend to image or non-image (language) tokens --
    both are ``AlternateVLDiT``'s even-index blocks calling the same ``attn1`` cross-attention
    with a different ``encoder_attention_mask`` (dit.py:389-404). Factored out of
    :class:`ImageAttentionCapture` so :class:`TextAttentionCapture` (language/instruction tokens)
    reuses the exact same recompute instead of a second copy of it.
    """

    def __init__(self) -> None:
        self._sum: torch.Tensor | None = None
        self._n = 0

    def reset(self) -> None:
        self._sum = None
        self._n = 0

    def _make_hook(self, attn: torch.nn.Module):
        def hook(module, args, kwargs):
            hidden = kwargs.get("encoder_hidden_states")
            if hidden is None:
                return  # self-attention call; nothing to do
            query_in = args[0] if args else kwargs.get("hidden_states")
            if query_in is None:
                return
            mask = kwargs.get("attention_mask")
            with torch.no_grad():
                self._accumulate(module, query_in, hidden, mask)

        return hook

    def _accumulate(
        self,
        attn: torch.nn.Module,
        query_in: torch.Tensor,
        encoder_hidden: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> None:
        heads = attn.heads
        q = attn.to_q(query_in)  # (B, T, inner)
        k = attn.to_k(encoder_hidden)  # (B, S, inner)
        b, t, inner = q.shape
        s = k.shape[1]
        head_dim = inner // heads
        q = q.view(b, t, heads, head_dim).transpose(1, 2).float()  # (B, H, T, d)
        k = k.view(b, s, heads, head_dim).transpose(1, 2).float()  # (B, H, S, d)

        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)  # (B,H,T,S)
        if mask is not None:
            m = mask
            if m.dtype == torch.bool:
                while m.dim() < 4:
                    m = m.unsqueeze(1)
                logits = logits.masked_fill(~m, torch.finfo(logits.dtype).min)
            else:
                while m.dim() < 4:
                    m = m.unsqueeze(1)
                logits = logits + m.to(logits.dtype)

        probs = torch.softmax(logits, dim=-1)
        # Average over heads and over the action-chunk queries -> one score per token.
        scores = probs.mean(dim=1).mean(dim=1)[0]  # (S,)
        scores = torch.nan_to_num(scores, nan=0.0)

        if self._sum is None:
            self._sum = scores.detach().clone()
        else:
            self._sum += scores.detach()
        self._n += 1

    def mean_scores(self) -> np.ndarray | None:
        if self._sum is None or self._n == 0:
            return None
        return (self._sum / self._n).cpu().numpy().astype(np.float32)


class ImageAttentionCapture(_AttentionScoreAccumulator):
    """Hooks the DiT's image cross-attention blocks and accumulates per-image-token scores.

    Usage:
        cap = ImageAttentionCapture(policy, layers=None)
        cap.attach()
        cap.reset()
        policy.get_action(obs)          # may run several denoising steps; all are accumulated
        scores = cap.mean_scores()      # (S,) float32, one score per backbone token
        cap.detach()
    """

    def __init__(self, policy: Gr00tPolicy, layers: list[int] | None = None):
        super().__init__()
        self.policy = policy
        self.dit = self._find_dit(policy.model)
        self.image_layers = self._image_layer_indices(self.dit)
        if layers:
            unknown = sorted(set(layers) - set(self.image_layers))
            if unknown:
                raise ValueError(
                    f"--layers {unknown} are not image cross-attention layers. "
                    f"Available: {self.image_layers}"
                )
            self.layers = sorted(layers)
        else:
            self.layers = list(self.image_layers)

        self._handles: list[Any] = []
        # Captured from the backbone so tokens can be mapped back to cameras (image_mask,
        # image_grid_thw) or, for a sibling TextAttentionCapture, decoded back to text
        # (input_ids) -- see that class's docstring for why it reads these here instead of
        # spying on the backbone a second time.
        self.image_mask: torch.Tensor | None = None
        self.image_grid_thw: torch.Tensor | None = None
        self.input_ids: torch.Tensor | None = None
        self._backbone_forward = None

    @staticmethod
    def _find_dit(model: torch.nn.Module) -> torch.nn.Module:
        for _, mod in model.named_modules():
            if type(mod).__name__ == "AlternateVLDiT":
                return mod
        raise RuntimeError("AlternateVLDiT not found; this script targets the GR00T N1.7 DiT.")

    @staticmethod
    def _image_layer_indices(dit: torch.nn.Module) -> list[int]:
        """Mirrors AlternateVLDiT.forward's block routing (dit.py:378-399)."""
        n = int(getattr(dit, "attend_text_every_n_blocks", 2))
        total = len(dit.transformer_blocks)
        return [i for i in range(total) if i % 2 == 0 and i % (2 * n) != 0]

    def attach(self) -> None:
        for idx in self.layers:
            attn = self.dit.transformer_blocks[idx].attn1
            self._handles.append(
                attn.register_forward_pre_hook(self._make_hook(attn), with_kwargs=True)
            )
        # Spy on the backbone to grab image_mask / image_grid_thw / input_ids for this observation.
        bb = self.policy.model.backbone
        self._backbone_forward = bb.forward

        def spy(vl_input):
            # grid = vl_input.get("image_grid_thw") if isinstance(vl_input, dict) else None
            grid = vl_input["image_grid_thw"] if "image_grid_thw" in vl_input else None
            ids = vl_input["input_ids"] if "input_ids" in vl_input else None
            out = self._backbone_forward(vl_input)
            self.image_mask = out["image_mask"].detach()
            if grid is not None:
                self.image_grid_thw = grid.detach()
            if ids is not None:
                self.input_ids = ids.detach()
            return out

        bb.forward = spy

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._backbone_forward is not None:
            self.policy.model.backbone.forward = self._backbone_forward
            self._backbone_forward = None

    # -- token -> camera mapping ---------------------------------------------------------

    def per_camera_maps(self, scores: np.ndarray, n_cameras: int) -> list[np.ndarray] | None:
        """Split token scores into one (h, w) grid per camera, in video modality-key order."""
        if scores is None or self.image_mask is None:
            return None
        idx = torch.where(self.image_mask[0])[0].cpu().numpy()
        if idx.size == 0:
            return None

        if self.image_grid_thw is not None:
            merge = self._spatial_merge_size()
            grid = self.image_grid_thw.cpu().numpy()
            shapes, counts = [], []
            for row in grid[:n_cameras]:
                _t, h, w = int(row[0]), int(row[1]), int(row[2])
                shapes.append((h // merge, w // merge))
                counts.append((h // merge) * (w // merge))
        else:  # fall back to equal split into squares
            per = idx.size // n_cameras
            side = int(round(math.sqrt(per)))
            shapes = [(side, side)] * n_cameras
            counts = [per] * n_cameras

        maps, cursor = [], 0
        for (h, w), c in zip(shapes, counts):
            take = idx[cursor : cursor + c]
            cursor += c
            if take.size != c:
                return None
            maps.append(scores[take].reshape(h, w))
        return maps

    def _spatial_merge_size(self) -> int:
        cfg = getattr(self.policy.model.backbone, "model", None)
        cfg = getattr(cfg, "config", None)
        vcfg = getattr(cfg, "vision_config", None)
        return int(getattr(vcfg, "spatial_merge_size", 2) or 2)


class TextAttentionCapture(_AttentionScoreAccumulator):
    """Hooks the DiT's text (non-image) cross-attention blocks and accumulates per-token scores
    over the language/instruction input -- the language counterpart of
    :class:`ImageAttentionCapture`, filling the gap the module docstring calls out under
    "Caveats": *"Only image-attending layers are captured for attention; text/state contributions
    are invisible in both modes."*

    Reads ``image_mask`` / ``input_ids`` off an already-attached sibling
    :class:`ImageAttentionCapture` instead of spying on the backbone itself, so the two captures
    share one ``backbone.forward`` wrap rather than nesting two (nesting would make ``detach()``
    order-sensitive and easy to get wrong).

    Usage: mirrors ImageAttentionCapture --
        cap = TextAttentionCapture(policy, image_capture)
        cap.attach(); cap.reset(); policy.get_action(obs); scores = cap.mean_scores()
        ids, tok_scores = cap.language_tokens(scores)
        cap.detach()
    """

    def __init__(
        self,
        policy: Gr00tPolicy,
        image_capture: ImageAttentionCapture,
        layers: list[int] | None = None,
    ):
        super().__init__()
        self.policy = policy
        self.image_capture = image_capture
        self.dit = image_capture.dit
        self.text_layers = self._text_layer_indices(self.dit)
        if layers:
            unknown = sorted(set(layers) - set(self.text_layers))
            if unknown:
                raise ValueError(
                    f"--layers {unknown} are not text cross-attention layers. "
                    f"Available: {self.text_layers}"
                )
            self.layers = sorted(layers)
        else:
            self.layers = list(self.text_layers)
        self._handles: list[Any] = []

    @staticmethod
    def _text_layer_indices(dit: torch.nn.Module) -> list[int]:
        """The complement of ImageAttentionCapture._image_layer_indices -- AlternateVLDiT.forward's
        ``idx % (2 * attend_text_every_n_blocks) == 0`` branch (dit.py:391-393)."""
        n = int(getattr(dit, "attend_text_every_n_blocks", 2))
        total = len(dit.transformer_blocks)
        return [i for i in range(total) if i % 2 == 0 and i % (2 * n) == 0]

    def attach(self) -> None:
        for idx in self.layers:
            attn = self.dit.transformer_blocks[idx].attn1
            self._handles.append(
                attn.register_forward_pre_hook(self._make_hook(attn), with_kwargs=True)
            )

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # -- token -> language mapping --------------------------------------------------------

    def language_tokens(self, scores: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
        """Non-image token ids and their mean cross-attention `scores`, in sequence order.

        `scores` is one score per backbone token (same layout as
        :meth:`ImageAttentionCapture.mean_scores`'s output) -- this just restricts it to the
        positions the sibling ``image_capture``'s ``image_mask`` marks as non-image, using its
        captured ``input_ids`` to say which token each of those positions actually is.
        """
        image_mask = self.image_capture.image_mask
        input_ids = self.image_capture.input_ids
        if scores is None or image_mask is None or input_ids is None:
            return None
        idx = torch.where(~image_mask[0])[0].cpu().numpy()
        if idx.size == 0:
            return None
        token_ids = input_ids[0].cpu().numpy()[idx]
        return token_ids, scores[idx]


# --------------------------------------------------------------------------------------
# Saliency backends
# --------------------------------------------------------------------------------------


class SaliencyBackend:
    """Given one parsed observation, return per-camera 2-D maps plus the action chunk."""

    def compute(
        self, parsed_obs: dict[str, Any], n_cameras: int
    ) -> tuple[list[np.ndarray] | None, dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class AttentionBackend(SaliencyBackend):
    """DiT action->image cross-attention. Forward-only; unchanged from the original script.

    `capture_text=True` additionally attaches a :class:`TextAttentionCapture`, so `compute()`
    also populates `last_language_tokens` with the language/instruction side of the same
    attention -- previously invisible (see that class's docstring).
    """

    default_map_shape = (8, 8)

    def __init__(
        self,
        policy: Gr00tPolicy,
        layers: list[int] | None,
        seed: int = 0,
        capture_text: bool = False,
        text_layers: list[int] | None = None,
    ):
        self.policy = policy
        self.seed = seed
        self.capture = ImageAttentionCapture(policy, layers)
        self.capture.attach()
        self.image_layers = self.capture.image_layers
        self.layers = self.capture.layers

        self.text_capture: TextAttentionCapture | None = None
        self.last_language_tokens: tuple[np.ndarray, np.ndarray] | None = None
        if capture_text:
            self.text_capture = TextAttentionCapture(policy, self.capture, text_layers)
            self.text_capture.attach()
            self.text_layers = self.text_capture.text_layers

    def compute(self, parsed_obs, n_cameras):
        self.capture.reset()
        if self.text_capture is not None:
            self.text_capture.reset()
        # The flow-matching loop starts from torch.randn (gr00t_n1d7.py:335). Without seeding,
        # predictions — and therefore the reported MSE — vary run to run by ~20% on short
        # trajectories, which is enough to swamp small comparisons.
        torch.manual_seed(self.seed)
        raw_action, _ = self.policy.get_action(parsed_obs)
        scores = self.capture.mean_scores()
        if self.text_capture is not None:
            self.last_language_tokens = self.text_capture.language_tokens(
                self.text_capture.mean_scores()
            )
        return self.capture.per_camera_maps(scores, n_cameras), parse_action_gr00t(raw_action)

    def close(self) -> None:
        self.capture.detach()
        if self.text_capture is not None:
            self.text_capture.detach()


class GradCAMBackend(SaliencyBackend):
    """Gradient of the predicted action chunk w.r.t. ``pixel_values``.

    Measures *sensitivity*: how much the predicted action moves when a pixel moves. That is a
    different (and arguably more decision-relevant) question than attention, which only says
    where the model looked. It is still not proof of deliberate use — see the module docstring.

    Resolution is the vision-tower input grid (``grid_h*patch`` x ``grid_w*patch``, typically
    256x256), i.e. 32x the spatial detail of the 8x8 attention map.

    Requires bypassing three grad blockers (all in the upstream inference path):
      - ``torch.inference_mode()``           gr00t/policy/gr00t_policy.py:407
      - ``@torch.no_grad()`` get_action      gr00t/model/gr00t_n1d7/gr00t_n1d7.py:429
      - ``@torch.no_grad()`` ..._with_features                              :311
    The first is avoided by not calling ``policy.get_action`` at all; the other two by invoking
    the undecorated ``__wrapped__`` function. ``torch.enable_grad()`` alone does NOT work — the
    decorators re-disable grad inside the callee.
    """

    def __init__(
        self,
        policy: Gr00tPolicy,
        denoise_steps: int | None,
        seed: int,
        method: str,
        smooth: float,
        level: str = "patch",
    ):
        self.policy = policy
        self.seed = seed
        self.method = method
        self.smooth = smooth
        self.level = level
        self.action_head = policy.model.action_head

        fn = type(self.action_head).get_action_with_features
        if not hasattr(fn, "__wrapped__"):
            raise RuntimeError(
                "action_head.get_action_with_features has no __wrapped__ attribute, so its "
                "@torch.no_grad() decorator cannot be bypassed (PyTorch's decorator normally "
                "sets it via functools.wraps). Grad-CAM needs gradients through the denoising "
                "loop. Fix: inline the ~40-line Euler loop from gr00t_n1d7.py:381-421 here, or "
                "use --saliency attention."
            )
        self._get_action_nograd_free = fn.__wrapped__

        self._orig_steps = self.action_head.num_inference_timesteps
        if denoise_steps is not None:
            self.action_head.num_inference_timesteps = denoise_steps
            logging.info(
                f"Denoising steps {self._orig_steps} -> {denoise_steps} for the backward pass "
                "(lower = less activation memory)."
            )

        # Patch geometry, needed to scatter per-patch gradients back into an image.
        vcfg = policy.model.backbone.model.config.vision_config
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2) or 2)
        img_proc = self._find_image_processor(policy)
        self.patch = int(getattr(img_proc, "patch_size", 16) or 16)
        self.temporal = int(getattr(img_proc, "temporal_patch_size", 2) or 2)
        self.last_debug: dict[str, Any] = {}

    @staticmethod
    def _find_image_processor(policy: Gr00tPolicy):
        for attr in ("image_processor", "processor"):
            o = getattr(policy.processor, attr, None)
            if o is not None:
                return getattr(o, "image_processor", o)
        return None

    def close(self) -> None:
        self.action_head.num_inference_timesteps = self._orig_steps

    # -- forward + backward --------------------------------------------------------------

    def compute(self, parsed_obs, n_cameras):
        policy = self.policy
        ah = self.action_head

        # Steps 1-3 of Gr00tPolicy._get_action: pure data prep, safe to reuse verbatim.
        unbatched = policy._unbatch_observation(parsed_obs)
        processed, states = [], []
        for o in unbatched:
            d = policy._to_vla_step_data(o)
            states.append(d.states)
            processed.append(
                policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": d}])
            )
        collated = _rec_to_dtype(policy.collate_fn(processed), dtype=torch.bfloat16)
        model_inputs = collated["inputs"] if "inputs" in collated else collated

        backbone_inputs, action_inputs = policy.model.prepare_input(model_inputs)
        pv = backbone_inputs["pixel_values"].detach().clone().requires_grad_(True)
        backbone_inputs["pixel_values"] = pv
        grid = backbone_inputs["image_grid_thw"].detach().cpu().numpy()

        # get_action_with_features seeds from torch.randn (gr00t_n1d7.py:335); without a fixed
        # seed the saliency would vary run to run for reasons unrelated to the input.
        torch.manual_seed(self.seed)

        with torch.enable_grad():
            backbone_out = policy.model.backbone(backbone_inputs)
            feats = ah._encode_features(backbone_out, action_inputs)
            out = self._get_action_nograd_free(
                ah,
                feats.backbone_features,
                feats.state_features,
                action_inputs.embodiment_id,
                backbone_out,
                action_inputs,
                None,
            )
            action_pred = out["action_pred"]
            # Target: the whole predicted chunk. Sum of squares, so every step and dim
            # contributes and signs cannot cancel.
            scalar = (action_pred.float() ** 2).sum()
            scalar.backward()

        if pv.grad is None or not torch.isfinite(pv.grad).all() or pv.grad.abs().sum() == 0:
            raise RuntimeError(
                "pixel_values gradient is missing, non-finite, or identically zero — the "
                "backward pass did not reach the vision input. Nothing meaningful can be "
                "rendered from this; not falling back silently."
            )

        grad = pv.grad.detach().float().cpu().numpy()
        pix = pv.detach().float().cpu().numpy()

        # Decode actions for the MSE HUD (steps 5-6 of _get_action).
        normalized = action_pred.detach().float().cpu().numpy()
        batched_states = {
            k: np.stack([s[k] for s in states], axis=0)
            for k in policy.modality_configs["state"].modality_keys
        }
        unnorm = policy.processor.decode_action(normalized, policy.embodiment_tag, batched_states)
        action_chunk = parse_action_gr00t(
            {k: v.astype(np.float32) for k, v in unnorm.items()}
        )

        maps = self._grad_to_maps(grad, pix, grid, n_cameras)

        del out, feats, backbone_out, pv, action_pred
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return maps, action_chunk

    # -- pixel_values -> spatial maps ----------------------------------------------------

    def _grad_to_maps(self, grad, pix, grid, n_cameras) -> list[np.ndarray]:
        """Scatter per-patch gradient magnitude into one image-resolution map per camera.

        Qwen2/3VL emits patches in *merge-aware* order, not raster order: the processor
        permutes to (grid_t, gh//m, gw//m, m, m, C, temporal, p, p), so flat index n decodes
        as (t, h_block, w_block, mh, mw) with true position row = h_block*m + mh,
        col = w_block*m + mw. Verified empirically by reconstructing the image from
        pixel_values (see --debug-reconstruct).
        """
        maps, cursor = [], 0
        for cam in range(min(n_cameras, len(grid))):
            t, gh, gw = (int(x) for x in grid[cam])
            n = t * gh * gw
            g = grad[cursor : cursor + n]
            x = pix[cursor : cursor + n]
            cursor += n

            if self.method == "gradxinput":
                val = np.abs(g * x)
            else:  # "grad"
                val = np.abs(g)

            # (n, C*temporal*p*p) -> (n, p, p): collapse channel and temporal
            val = val.reshape(n, 3, self.temporal, self.patch, self.patch).sum(axis=(1, 2))

            # Classic Grad-CAM is computed at *feature-map* resolution, not pixel resolution —
            # that coarseness is what makes it readable. 'patch' reduces each 16x16 patch to a
            # single value (a gh x gw map, e.g. 16x16); 'pixel' keeps full resolution, which is
            # truer to vanilla gradient saliency and considerably noisier.
            if self.level == "patch":
                cell, val = 1, val.sum(axis=(1, 2))[:, None, None]
            else:
                cell = self.patch

            canvas = np.zeros((gh * cell, gw * cell), np.float32)
            m, hb_n, wb_n = self.merge, gh // self.merge, gw // self.merge
            for i in range(n):
                idx = i
                mw = idx % m; idx //= m
                mh = idx % m; idx //= m
                wb = idx % wb_n; idx //= wb_n
                hb = idx % hb_n
                row, col = hb * m + mh, wb * m + mw
                canvas[row * cell : (row + 1) * cell, col * cell : (col + 1) * cell] = val[i]

            if self.smooth > 0:
                k = max(3, int(self.smooth * 4) | 1)  # odd kernel
                canvas = cv2.GaussianBlur(canvas, (k, k), self.smooth)
            maps.append(canvas)

        self.last_debug = {"grid": grid, "pix": pix}
        return maps

    def reconstruct_image(self, cam: int = 0) -> np.ndarray | None:
        """Rebuild the model's actual input image from pixel_values, to prove the ordering.

        A wrong de-permutation produces a visibly block-shuffled image; a correct one produces
        a coherent photo. Also shows the true resize/crop the model sees, which is *not* the
        raw dataset frame.
        """
        if not self.last_debug:
            return None
        grid, pix = self.last_debug["grid"], self.last_debug["pix"]
        cursor = sum(int(np.prod(grid[c])) for c in range(cam))
        t, gh, gw = (int(x) for x in grid[cam])
        n = t * gh * gw
        img = pix[cursor : cursor + n]
        canvas = np.zeros((gh * self.patch, gw * self.patch, 3), np.float32)
        m, hb_n, wb_n = self.merge, gh // self.merge, gw // self.merge
        for i in range(n):
            idx = i
            mw = idx % m; idx //= m
            mh = idx % m; idx //= m
            wb = idx % wb_n; idx //= wb_n
            hb = idx % hb_n
            row, col = hb * m + mh, wb * m + mw
            pt = img[i].reshape(3, self.temporal, self.patch, self.patch)[:, 0]
            canvas[
                row * self.patch : (row + 1) * self.patch,
                col * self.patch : (col + 1) * self.patch,
            ] = pt.transpose(1, 2, 0)
        proc = self._find_image_processor(self.policy)
        mean = np.array(getattr(proc, "image_mean", [0.5] * 3), np.float32)
        std = np.array(getattr(proc, "image_std", [0.5] * 3), np.float32)
        return np.clip(canvas * std + mean, 0, 1)


# --------------------------------------------------------------------------------------
# Extended methods (additive: nothing above this banner is modified)
#
# Design and literature: gr00t/eval/attention_rollout_gradcam_implementation_plan.md.
# Everything here observes the existing model through hooks or a temporarily swapped
# attention processor; no file under gr00t/model is touched.
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryLayout:
    """Row layout of the DiT query stream ``sa_embs = cat(state_features, action_features)``.

    ``state_features`` is one token (gr00t_n1d7.py reshapes the state history to ``[B, 1, ...]``)
    and ``action_features`` has ``config.action_horizon`` rows, of which only the first
    ``len(action.delta_indices)`` are decoded; the rest are padding the training loss masks out.
    """

    n_state: int
    n_action: int
    n_total: int

    def rows(self, which: str) -> slice:
        end_action = self.n_state + self.n_action
        table = {
            "all": slice(0, self.n_total),
            "state": slice(0, self.n_state),
            "action": slice(self.n_state, end_action),
            "padding": slice(end_action, self.n_total),
            "action+padding": slice(self.n_state, self.n_total),
        }
        if which not in table:
            raise ValueError(f"rows must be one of {sorted(table)}, got {which!r}")
        return table[which]


def _dit_layer_kinds(dit: torch.nn.Module) -> dict[str, list[int]]:
    """Block indices per attention kind, mirroring AlternateVLDiT.forward's routing."""
    n = int(getattr(dit, "attend_text_every_n_blocks", 2))
    total = len(dit.transformer_blocks)
    return {
        "image": [i for i in range(total) if i % 2 == 0 and i % (2 * n) != 0],
        "text": [i for i in range(total) if i % 2 == 0 and i % (2 * n) == 0],
        "self": [i for i in range(total) if i % 2 == 1],
    }


def _attention_probs(
    attn: torch.nn.Module,
    query_in: torch.Tensor,
    key_in: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """``softmax(QKᵀ/√d)`` as ``(B, H, Q, K)`` float32 — same recompute as
    ``_AttentionScoreAccumulator._accumulate``, but returned instead of reduced."""
    heads = attn.heads
    q = attn.to_q(query_in)
    k = attn.to_k(key_in)
    b, t, inner = q.shape
    s = k.shape[1]
    head_dim = inner // heads
    q = q.view(b, t, heads, head_dim).transpose(1, 2).float()
    k = k.view(b, s, heads, head_dim).transpose(1, 2).float()
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
    if mask is not None:
        m = mask
        while m.dim() < 4:
            m = m.unsqueeze(1)
        if m.dtype == torch.bool:
            logits = logits.masked_fill(~m, torch.finfo(logits.dtype).min)
        else:
            logits = logits + m.to(logits.dtype)
    return torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)


def _merge_aware_positions(t: int, gh: int, gw: int, merge: int) -> np.ndarray:
    """``(t*gh*gw, 2)`` [row, col] on the patch grid for each flat ``pixel_values`` / vision-token
    index — the same decode ``GradCAMBackend._grad_to_maps`` loops over, vectorized."""
    idx = np.arange(t * gh * gw)
    mw = idx % merge
    idx = idx // merge
    mh = idx % merge
    idx = idx // merge
    wb = idx % (gw // merge)
    idx = idx // (gw // merge)
    hb = idx % (gh // merge)
    return np.stack([hb * merge + mh, wb * merge + mw], axis=1)


def _camera_patch_ranges(grid: np.ndarray, n_cameras: int) -> list[tuple[int, int, int, int, int]]:
    """``(start, end, t, gh, gw)`` per camera over the concatenated patch sequence."""
    ranges, cursor = [], 0
    for cam in range(min(n_cameras, len(grid))):
        t, gh, gw = (int(x) for x in grid[cam])
        n = t * gh * gw
        ranges.append((cursor, cursor + n, t, gh, gw))
        cursor += n
    return ranges


def _scatter_patch_values(values: np.ndarray, t: int, gh: int, gw: int, merge: int) -> np.ndarray:
    """One value per patch (merge-aware order) -> ``(gh, gw)`` grid, averaged over ``t``."""
    pos = _merge_aware_positions(t, gh, gw, merge)
    out = np.zeros((gh, gw), np.float64)
    cnt = np.zeros((gh, gw), np.float64)
    np.add.at(out, (pos[:, 0], pos[:, 1]), np.asarray(values, np.float64))
    np.add.at(cnt, (pos[:, 0], pos[:, 1]), 1.0)
    return (out / np.maximum(cnt, 1.0)).astype(np.float32)


def _token_maps_helpers(
    policy: Gr00tPolicy,
) -> tuple[ImageAttentionCapture, TextAttentionCapture]:
    """Unattached capture objects, used only for their token -> camera / token -> text mapping.

    Their ``image_mask`` / ``image_grid_thw`` / ``input_ids`` are filled in by the caller, so the
    existing ``per_camera_maps`` / ``language_tokens`` logic is reused instead of duplicated.
    """
    image_helper = ImageAttentionCapture(policy, None)
    return image_helper, TextAttentionCapture(policy, image_helper)


# -- 1. Forward-only, fully resolved attention -----------------------------------------


@dataclass
class ResolvedAttention:
    """Head-averaged attention kept separate per denoising step, block, and query row.

    Arrays are ``(n_denoise_steps, n_layers, Q, K)``: ``image``/``text`` have ``K`` = backbone
    sequence length (zero outside the block's image/text mask), ``self_attn`` has ``K = Q``.
    ``rows`` selects query rows via :class:`QueryLayout` (``"action"`` = the decoded horizon only).
    """

    image: np.ndarray | None
    text: np.ndarray | None
    self_attn: np.ndarray | None
    image_layers: list[int]
    text_layers: list[int]
    self_layers: list[int]
    layout: QueryLayout

    def _array(self, kind: str) -> tuple[np.ndarray, list[int]]:
        arr = {"image": self.image, "text": self.text, "self": self.self_attn}[kind]
        layers = {"image": self.image_layers, "text": self.text_layers, "self": self.self_layers}[
            kind
        ]
        if arr is None:
            raise ValueError(f"{kind!r} attention was not captured")
        return arr, layers

    def matrix(
        self, kind: str = "image", step: int | None = None, layer: int | None = None
    ) -> np.ndarray:
        """``(Q, K)`` averaged over denoising steps and layers unless one is selected.
        ``layer`` is a DiT block index (e.g. 2), not a position in the list."""
        arr, layers = self._array(kind)
        a = arr if step is None else arr[step : step + 1]
        a = a if layer is None else a[:, layers.index(layer) : layers.index(layer) + 1]
        return a.mean(axis=(0, 1))

    def scores(
        self,
        kind: str = "image",
        rows: str = "action",
        step: int | None = None,
        layer: int | None = None,
    ) -> np.ndarray:
        """``(K,)`` mean attention of the selected query rows. ``rows="all"`` with no step/layer
        reproduces ``ImageAttentionCapture.mean_scores()`` (the legacy number)."""
        return self.matrix(kind, step, layer)[self.layout.rows(rows)].mean(axis=0)

    def scores_per_step(self, kind: str = "image", rows: str = "action") -> np.ndarray:
        """``(n_denoise_steps, K)`` — the DAAM-style timestep-resolved view."""
        arr, _ = self._array(kind)
        return arr.mean(axis=1)[:, self.layout.rows(rows)].mean(axis=1)

    def scores_per_layer(self, kind: str = "image", rows: str = "action") -> np.ndarray:
        """``(n_layers, K)`` — per-block view, layers in ``*_layers`` order."""
        arr, _ = self._array(kind)
        return arr.mean(axis=0)[:, self.layout.rows(rows)].mean(axis=1)


class ResolvedAttentionRecorder:
    """Forward pre-hooks on DiT ``attn1`` modules that record head-averaged attention per
    (denoising step, block), for image cross-, text cross- and self-attention alike.

    The self-attention case is the one ``_AttentionScoreAccumulator._make_hook`` skips
    (``encoder_hidden_states is None``): here the keys are the query stream itself. The denoising
    step is counted by a pre-hook on the DiT, which the Euler loop calls once per step.
    """

    def __init__(self, dit: torch.nn.Module, layers: dict[str, list[int]]):
        self.dit = dit
        self.layers = {k: list(v) for k, v in layers.items() if v}
        self._handles: list[Any] = []
        self._step = -1
        self._records: dict[str, dict[tuple[int, int], torch.Tensor]] = {}
        self.reset()

    def reset(self) -> None:
        self._step = -1
        self._records = {kind: {} for kind in self.layers}

    def attach(self) -> None:
        def count_step(_module, _args, _kwargs):
            self._step += 1

        self._handles.append(self.dit.register_forward_pre_hook(count_step, with_kwargs=True))
        for kind, idxs in self.layers.items():
            for idx in idxs:
                attn = self.dit.transformer_blocks[idx].attn1
                self._handles.append(
                    attn.register_forward_pre_hook(self._make_hook(kind, idx), with_kwargs=True)
                )

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_hook(self, kind: str, idx: int):
        def hook(module, args, kwargs):
            query_in = args[0] if args else kwargs.get("hidden_states")
            encoder = kwargs.get("encoder_hidden_states")
            if query_in is None or (kind == "self") != (encoder is None):
                return
            key_in = query_in if kind == "self" else encoder
            mask = None if kind == "self" else kwargs.get("attention_mask")
            with torch.no_grad():
                probs = _attention_probs(module, query_in, key_in, mask)
            self._records[kind][(self._step, idx)] = probs.mean(dim=1)[0].cpu()

        return hook

    def arrays(self) -> dict[str, np.ndarray | None]:
        out: dict[str, np.ndarray | None] = {}
        for kind, recs in self._records.items():
            if not recs:
                out[kind] = None
                continue
            steps = sorted({s for s, _ in recs})
            out[kind] = np.stack(
                [
                    np.stack([recs[(s, i)].numpy() for i in self.layers[kind]])
                    for s in steps
                ]
            ).astype(np.float32)
        return out


class ResolvedAttentionBackend(SaliencyBackend):
    """Forward-only attention with the three things ``AttentionBackend`` averages away kept apart:

    - **query rows**: state token vs. decoded action rows vs. padding rows (see
      :class:`QueryLayout`); ``AttentionBackend`` averages all of them together;
    - **denoising step** (DAAM-style, Tang et al. 2023) and **block**;
    - **self-attention** among state/action tokens, which ``AttentionBackend`` never hooks.

    ``compute()`` returns per-camera maps of the ``rows`` selection (default: decoded action rows)
    and stores the full :class:`ResolvedAttention` in ``self.last``. The legacy flat-average
    scores from an attached ``ImageAttentionCapture`` are kept in ``self.last_legacy_scores`` so
    ``self.last.scores("image", rows="all")`` can be checked against them. Predictions are
    bit-identical to ``AttentionBackend``: everything here only observes.

    Hooks are attached only for the duration of ``compute()``, so this backend can stay alive
    next to gradient-based backends without its hooks firing on their forwards (the legacy
    ``AttentionBackend`` keeps its hooks attached until ``close()``).
    """

    default_map_shape = (8, 8)

    def __init__(
        self,
        policy: Gr00tPolicy,
        seed: int = 0,
        rows: str = "action",
        capture_text: bool = True,
        capture_self: bool = True,
    ):
        self.policy = policy
        self.seed = seed
        self.rows = rows
        self.image_capture = ImageAttentionCapture(policy, None)
        self.text_helper = TextAttentionCapture(policy, self.image_capture)  # mapping only
        kinds = _dit_layer_kinds(self.image_capture.dit)
        if not capture_text:
            kinds["text"] = []
        if not capture_self:
            kinds["self"] = []
        self.kinds = kinds
        self.recorder = ResolvedAttentionRecorder(self.image_capture.dit, kinds)
        self.n_action = len(policy.modality_configs["action"].delta_indices)
        self.last: ResolvedAttention | None = None
        self.last_legacy_scores: np.ndarray | None = None

    def compute(self, parsed_obs, n_cameras):
        self.image_capture.reset()
        self.recorder.reset()
        self.image_capture.attach()
        self.recorder.attach()
        try:
            torch.manual_seed(self.seed)
            raw_action, _ = self.policy.get_action(parsed_obs)
        finally:
            self.recorder.detach()
            self.image_capture.detach()
        arrays = self.recorder.arrays()
        n_total = int(arrays["image"].shape[2])
        self.last = ResolvedAttention(
            image=arrays.get("image"),
            text=arrays.get("text"),
            self_attn=arrays.get("self"),
            image_layers=self.kinds["image"],
            text_layers=self.kinds["text"],
            self_layers=self.kinds["self"],
            layout=QueryLayout(n_state=1, n_action=self.n_action, n_total=n_total),
        )
        self.last_legacy_scores = self.image_capture.mean_scores()
        maps = self.camera_maps(self.last.scores("image", rows=self.rows), n_cameras)
        return maps, parse_action_gr00t(raw_action)

    def camera_maps(self, scores: np.ndarray, n_cameras: int) -> list[np.ndarray] | None:
        return self.image_capture.per_camera_maps(scores, n_cameras)

    def language_tokens(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        return self.text_helper.language_tokens(scores)

    def close(self) -> None:
        self.recorder.detach()
        self.image_capture.detach()


# -- Shared gradient-capable inference path --------------------------------------------


@dataclass
class _PreparedInputs:
    backbone_inputs: dict[str, Any]
    action_inputs: Any
    states: list[dict[str, np.ndarray]]
    grid: np.ndarray


class _ActionHeadPipeline:
    """Steps 1-6 of ``Gr00tPolicy._get_action`` with gradients allowed — the same bypass of
    ``torch.inference_mode`` / ``@torch.no_grad`` that ``GradCAMBackend`` uses, factored out so
    several backends can reuse it without ``GradCAMBackend`` being changed.

    ``target()`` is ``sum(action_pred**2)`` over the *decoded* region only — the first
    ``len(action.delta_indices)`` rows and the real action dims. ``GradCAMBackend`` sums the
    whole padded ``(action_horizon, max_action_dim)`` tensor, which also differentiates the
    padding rows/dims the training loss masks out.
    """

    def __init__(self, policy: Gr00tPolicy, denoise_steps: int | None = None, seed: int = 0):
        self.policy = policy
        self.seed = seed
        self.denoise_steps = denoise_steps
        self.action_head = policy.model.action_head
        fn = type(self.action_head).get_action_with_features
        if not hasattr(fn, "__wrapped__"):
            raise RuntimeError(
                "action_head.get_action_with_features has no __wrapped__; its @torch.no_grad() "
                "cannot be bypassed, so gradient-based methods are unavailable."
            )
        self._get_action_nograd_free = fn.__wrapped__
        self.n_action = len(policy.modality_configs["action"].delta_indices)
        tag = policy.embodiment_tag.value
        norm = policy.processor.state_action_processor.norm_params[tag]["action"]
        self.action_dim = sum(
            int(norm[k]["dim"].item()) for k in policy.modality_configs["action"].modality_keys
        )

    def prepare(self, parsed_obs: dict[str, Any]) -> _PreparedInputs:
        policy = self.policy
        processed, states = [], []
        for o in policy._unbatch_observation(parsed_obs):
            d = policy._to_vla_step_data(o)
            states.append(d.states)
            processed.append(
                policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": d}])
            )
        collated = _rec_to_dtype(policy.collate_fn(processed), dtype=torch.bfloat16)
        model_inputs = collated["inputs"] if "inputs" in collated else collated
        backbone_inputs, action_inputs = policy.model.prepare_input(model_inputs)
        grid = backbone_inputs["image_grid_thw"].detach().cpu().numpy()
        return _PreparedInputs(dict(backbone_inputs), action_inputs, states, grid)

    def run(
        self,
        prep: _PreparedInputs,
        pixel_values: torch.Tensor | None = None,
        grad: bool = True,
        backbone_grad: bool = False,
        on_backbone_out=None,
    ) -> tuple[torch.Tensor, Any]:
        """Backbone + denoising loop -> ``(action_pred, backbone_out)``. ``backbone_grad=False``
        runs the VLM under ``no_grad`` (cheaper when nothing upstream of the action head needs a
        gradient); ``on_backbone_out`` may modify ``backbone_out`` in place before the head."""
        ah = self.action_head
        inputs = dict(prep.backbone_inputs)
        if pixel_values is not None:
            inputs["pixel_values"] = pixel_values
        orig_steps = ah.num_inference_timesteps
        if self.denoise_steps is not None:
            ah.num_inference_timesteps = self.denoise_steps
        try:
            torch.manual_seed(self.seed)
            with torch.set_grad_enabled(grad):
                with torch.set_grad_enabled(grad and backbone_grad):
                    backbone_out = self.policy.model.backbone(inputs)
                if on_backbone_out is not None:
                    on_backbone_out(backbone_out)
                feats = ah._encode_features(backbone_out, prep.action_inputs)
                out = self._get_action_nograd_free(
                    ah,
                    feats.backbone_features,
                    feats.state_features,
                    prep.action_inputs.embodiment_id,
                    backbone_out,
                    prep.action_inputs,
                    None,
                )
        finally:
            ah.num_inference_timesteps = orig_steps
        return out["action_pred"], backbone_out

    def valid(self, action_pred: torch.Tensor) -> torch.Tensor:
        return action_pred[:, : self.n_action, : self.action_dim].float()

    def target(self, action_pred: torch.Tensor) -> torch.Tensor:
        return (self.valid(action_pred) ** 2).sum()

    def decode(self, action_pred: torch.Tensor, prep: _PreparedInputs) -> dict[str, Any]:
        policy = self.policy
        normalized = action_pred.detach().float().cpu().numpy()
        batched_states = {
            k: np.stack([s[k] for s in prep.states], axis=0)
            for k in policy.modality_configs["state"].modality_keys
        }
        unnorm = policy.processor.decode_action(normalized, policy.embodiment_tag, batched_states)
        return parse_action_gr00t({k: v.astype(np.float32) for k, v in unnorm.items()})


def _free_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# -- 2. Encoder-decoder relevance propagation ------------------------------------------


class _ProbsRecordingProcessor:
    """Stand-in for diffusers' ``AttnProcessor2_0`` (identical steps) that computes
    ``softmax(QKᵀ/√d)`` explicitly instead of via SDPA, so the probabilities are a real autograd
    node whose ``.grad`` can be read after ``backward()``. Installed temporarily with
    ``Attention.set_processor`` and restored afterwards — a runtime swap, not a model change.
    Softmax runs in float32, so outputs can differ from the bf16 SDPA kernel at rounding level.
    """

    def __init__(self, sink, tag_fn):
        self.sink = sink
        self.tag_fn = tag_fn

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None,
        *args, **kwargs,
    ):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        logits = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(head_dim)
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                logits = logits.masked_fill(~attention_mask, torch.finfo(logits.dtype).min)
            else:
                logits = logits + attention_mask.float()
        probs = torch.softmax(logits, dim=-1)
        if probs.requires_grad:
            probs.retain_grad()
        self.sink[self.tag_fn()] = probs

        hidden_states = torch.matmul(probs, value.float()).to(query.dtype)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def _relevance_cam(probs: torch.Tensor, grad: torch.Tensor | None) -> torch.Tensor:
    """Chefer et al. rule 5 (``avg_heads``): ``mean_heads((∇A ⊙ A)⁺)``; raw ``mean_heads(A)``
    when ``grad`` is None (gradient-free rollout variant)."""
    if grad is None:
        return probs.mean(dim=1)[0]
    return (grad * probs).clamp(min=0).mean(dim=1)[0]


def _handle_residual(r: torch.Tensor) -> torch.Tensor:
    """Chefer et al. eq. 8-9 (``handle_residual``): row-normalize ``R - I``, add ``I`` back."""
    eye = torch.eye(r.shape[-1], device=r.device, dtype=r.dtype)
    rh = r - eye
    rh = torch.nan_to_num(rh / rh.sum(dim=-1, keepdim=True), nan=0.0, posinf=0.0, neginf=0.0)
    return rh + eye


@dataclass
class RelevanceResult:
    """Output of :class:`RelevanceBackend`. ``r_as`` is ``(n_denoise_steps, Q, S)`` relevance of
    each query row for each backbone token; ``r_aa`` is ``(n_denoise_steps, Q, Q)``; ``r_ss`` is
    the encoder's ``(S, S)``. ``image_mask`` marks image tokens within ``S``."""

    r_as: np.ndarray
    r_aa: np.ndarray
    r_ss: np.ndarray
    image_mask: np.ndarray
    layout: QueryLayout
    mode: str

    def scores(self, rows: str = "action", step: int | None = None) -> np.ndarray:
        r = self.r_as if step is None else self.r_as[step : step + 1]
        return r[:, self.layout.rows(rows)].mean(axis=(0, 1))

    def modality_share(self, rows: str = "action") -> dict[str, float]:
        """Image vs. non-image (language/template) share of relevance. Unlike raw attention,
        relevance is propagated onto one shared source sequence, so this split is meaningful."""
        s = self.scores(rows)
        total = float(s.sum())
        img = float(s[self.image_mask].sum())
        return {"image": img / total if total > 0 else 0.0,
                "language": (total - img) / total if total > 0 else 0.0}

    def state_share(self) -> float:
        """Off-diagonal share of decoded-action-row self-relevance ``R_aa`` that sits on the state
        token — how much the action tokens' relevance flows through the state token."""
        r = self.r_aa.mean(axis=0)
        rows = r[self.layout.rows("action")]
        off = rows.copy()
        a = self.layout.rows("action")
        off[np.arange(off.shape[0]), np.arange(a.start, a.stop)] = 0.0
        total = float(off.sum())
        return float(off[:, self.layout.rows("state")].sum() / total) if total > 0 else 0.0


class RelevanceBackend(SaliencyBackend):
    """Encoder-decoder relevance propagation over ``vl_self_attention`` (encoder, S×S) and the DiT
    (decoder: query self-attention + query->backbone cross-attention), following the DETR
    generator of Chefer, Gur & Wolf (ICCV 2021, ``Transformer-MM-Explainability``):

        encoder self-attn:  R_ss += Ā · R_ss
        DiT self-attn:      R_aa += Ā · R_aa ;   R_as += Ā · R_as
        DiT cross-attn:     R_as += R̄_aaᵀ · Ā · R̄_ss          (R̄ = handle_residual(R))

    ``mode="grad_attn"`` uses ``Ā = mean_heads((∇A ⊙ A)⁺)`` with ``∇`` from one backward pass of
    the decoded-region target (``_ActionHeadPipeline.target``); ``mode="attn"`` uses raw
    ``mean_heads(A)`` and needs no backward pass (gradient-free rollout over the same structure).

    Each DiT call of the Euler loop is propagated separately (``RelevanceResult.r_as[step]``);
    the dependency of step t+1 on step t's actions is not chained. The Qwen LLM/vision layers that
    produced the backbone features are not part of the propagation (no attention probabilities
    with gradients are available there), so ``R_ss`` covers only ``vl_self_attention``.
    """

    default_map_shape = (8, 8)

    def __init__(
        self,
        policy: Gr00tPolicy,
        mode: str = "grad_attn",
        seed: int = 0,
        denoise_steps: int | None = None,
        rows: str = "action",
    ):
        if mode not in {"grad_attn", "attn"}:
            raise ValueError(f"mode must be 'grad_attn' or 'attn', got {mode!r}")
        self.policy = policy
        self.mode = mode
        self.rows = rows
        self.pipe = _ActionHeadPipeline(policy, denoise_steps, seed)
        self.image_helper, self.text_helper = _token_maps_helpers(policy)
        self.dit = self.image_helper.dit
        self.kinds = _dit_layer_kinds(self.dit)
        vsa = getattr(policy.model.action_head, "vl_self_attention", None)
        self.encoder_blocks = list(getattr(vsa, "transformer_blocks", []))
        self.last: RelevanceResult | None = None
        self.last_action_pred: torch.Tensor | None = None

    def compute(self, parsed_obs, n_cameras):
        prep = self.pipe.prepare(parsed_obs)
        records: dict[tuple, torch.Tensor] = {}
        state = {"step": -1}
        swapped = []

        def install(attn, tag_fn):
            swapped.append((attn, attn.processor))
            attn.set_processor(_ProbsRecordingProcessor(records, tag_fn))

        for i, blk in enumerate(self.encoder_blocks):
            install(blk.attn1, lambda i=i: ("enc", i))
        for j, blk in enumerate(self.dit.transformer_blocks):
            install(blk.attn1, lambda j=j: ("dec", state["step"], j))

        def count_step(_m, _a, _k):
            state["step"] += 1

        step_hook = self.dit.register_forward_pre_hook(count_step, with_kwargs=True)
        use_grad = self.mode == "grad_attn"

        def features_need_grad(backbone_out):
            backbone_out["backbone_features"] = (
                backbone_out["backbone_features"].detach().requires_grad_(use_grad)
            )

        try:
            action_pred, backbone_out = self.pipe.run(
                prep, grad=use_grad, backbone_grad=False, on_backbone_out=features_need_grad
            )
            if use_grad:
                self.pipe.target(action_pred).backward()
        finally:
            step_hook.remove()
            for attn, proc in swapped:
                attn.set_processor(proc)

        with torch.no_grad():
            self.last = self._propagate(records, state["step"] + 1, backbone_out)
        self.image_helper.image_mask = backbone_out["image_mask"].detach()
        self.image_helper.image_grid_thw = torch.as_tensor(prep.grid)
        self.image_helper.input_ids = prep.backbone_inputs["input_ids"].detach()
        self.last_action_pred = action_pred.detach()
        action_chunk = self.pipe.decode(action_pred, prep)
        maps = self.camera_maps(self.last.scores(self.rows), n_cameras)
        del records, action_pred, backbone_out
        _free_cuda()
        return maps, action_chunk

    def _propagate(self, records, n_steps: int, backbone_out) -> RelevanceResult:
        def cam(tag):
            p = records[tag]
            return _relevance_cam(p.detach(), None if p.grad is None else p.grad.detach())

        enc = sorted(k for k in records if k[0] == "enc")
        any_dec = next(v for k, v in records.items() if k[0] == "dec")
        n_q, n_s = any_dec.shape[-2], int(backbone_out["backbone_features"].shape[1])
        device = any_dec.device

        r_ss = torch.eye(n_s, device=device)
        for tag in enc:
            r_ss = r_ss + cam(tag) @ r_ss
        r_ss_bar = _handle_residual(r_ss)

        r_as_steps, r_aa_steps = [], []
        for step in range(n_steps):
            r_aa = torch.eye(n_q, device=device)
            r_as = torch.zeros(n_q, n_s, device=device)
            for j in range(len(self.dit.transformer_blocks)):
                a = cam(("dec", step, j))
                if j in self.kinds["self"]:
                    r_as = r_as + a @ r_as
                    r_aa = r_aa + a @ r_aa
                else:
                    r_as = r_as + _handle_residual(r_aa).T @ a @ r_ss_bar
            r_as_steps.append(r_as.cpu().numpy())
            r_aa_steps.append(r_aa.cpu().numpy())

        return RelevanceResult(
            r_as=np.stack(r_as_steps).astype(np.float32),
            r_aa=np.stack(r_aa_steps).astype(np.float32),
            r_ss=r_ss.cpu().numpy().astype(np.float32),
            image_mask=backbone_out["image_mask"][0].detach().cpu().numpy().astype(bool),
            layout=QueryLayout(n_state=1, n_action=self.pipe.n_action, n_total=n_q),
            mode=self.mode,
        )

    def camera_maps(self, scores: np.ndarray, n_cameras: int) -> list[np.ndarray] | None:
        return self.image_helper.per_camera_maps(scores, n_cameras)

    def language_tokens(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        return self.text_helper.language_tokens(scores)


# -- 3. Grad-CAM at a vision-tower layer -----------------------------------------------


class FeatureGradCAMBackend(SaliencyBackend):
    """Grad-CAM (Selvaraju et al. 2017) on the output of one Qwen3-VL vision-tower block, i.e. at
    feature-map level rather than ``pixel_values`` (which is what ``GradCAMBackend`` really is:
    vanilla gradient / Gradient×Input).

    For block output ``A`` (one row per patch, merge-aware order) and the decoded-region target
    ``f``: per camera, ``α_c = mean_patches(∂f/∂A[:, c])`` and ``map = ReLU(Σ_c α_c · A[:, c])``,
    scattered onto the camera's patch grid (e.g. 16x16 — finer than the 8x8 attention grid,
    because the vision tower runs before the 2x2 spatial merge).

    The hooked block's output is replaced by a detached leaf that requires grad, so nothing
    upstream of it is differentiated. Caveat: Qwen3-VL also feeds intermediate blocks
    (``deepstack_visual_indexes``) into the LLM; for a block after those taps, their path is not
    part of this gradient. ``last_info`` records which taps precede the hooked block.
    """

    default_map_shape = (16, 16)

    def __init__(
        self,
        policy: Gr00tPolicy,
        layer_index: int = -1,
        seed: int = 0,
        denoise_steps: int | None = None,
    ):
        self.policy = policy
        self.pipe = _ActionHeadPipeline(policy, denoise_steps, seed)
        visual = policy.model.backbone.model.visual
        self.blocks = visual.blocks
        self.layer_index = layer_index % len(self.blocks)
        vcfg = policy.model.backbone.model.config.vision_config
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2) or 2)
        self.deepstack_indexes = [int(i) for i in getattr(visual, "deepstack_visual_indexes", [])]
        self.last_info: dict[str, Any] = {}
        self.last_signed_maps: list[np.ndarray] | None = None

    def compute(self, parsed_obs, n_cameras):
        prep = self.pipe.prepare(parsed_obs)
        store: dict[str, torch.Tensor] = {}

        def hook(_module, _inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            leaf = t.detach().requires_grad_(True)
            store["act"] = leaf
            return (leaf, *output[1:]) if isinstance(output, tuple) else leaf

        handle = self.blocks[self.layer_index].register_forward_hook(hook)
        try:
            action_pred, _ = self.pipe.run(prep, grad=True, backbone_grad=True)
            self.pipe.target(action_pred).backward()
        finally:
            handle.remove()

        act = store["act"].detach().float()
        grad = store["act"].grad
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError("no finite gradient reached the hooked vision block")
        grad = grad.float()

        maps, signed = [], []
        for start, end, t, gh, gw in _camera_patch_ranges(prep.grid, n_cameras):
            a, g = act[start:end], grad[start:end]
            weights = g.mean(dim=0)
            raw = (a @ weights).cpu().numpy()
            signed.append(_scatter_patch_values(raw, t, gh, gw, self.merge))
            maps.append(np.maximum(signed[-1], 0.0))
        self.last_signed_maps = signed
        self.last_info = {
            "layer_index": self.layer_index,
            "n_blocks": len(self.blocks),
            "deepstack_taps_before_layer": [i for i in self.deepstack_indexes if i < self.layer_index],
        }
        action_chunk = self.pipe.decode(action_pred, prep)
        del store, action_pred
        _free_cuda()
        return maps, action_chunk


# -- 4. Integrated Gradients -----------------------------------------------------------


class IntegratedGradientsBackend(SaliencyBackend):
    """Integrated Gradients (Sundararajan, Taly & Yan 2017) on ``pixel_values``:
    ``IG = (x - x') ⊙ mean_k ∇f(x' + α_k (x - x'))`` with midpoint ``α_k = (k + ½)/M``.

    Baselines ``x'`` (in the processor's normalized pixel space): ``"zeros"`` = the per-channel
    mean colour; ``"blur"`` = the same image Gaussian-blurred (``blur_sigma`` px), which keeps the
    path closer to natural-image statistics (Sturmfels, Lundberg & Lee 2020, Distill). Each of the
    ``n_steps`` points is a full backward pass through the VLM and the denoising loop, so this is
    ``n_steps``× the cost of ``GradCAMBackend`` — meant for spot checks.

    Completeness (``Σ IG = f(x) - f(x')``) is checked every call and stored in
    ``last_completeness``. **Read ``rel_error`` before using a map.** On
    ``080926_GraspCube_Discrete_Clear_400/checkpoint-30000`` it did not shrink with ``n_steps``
    (zeros: 1.2 / 18 / 1.3 at 8 / 32 / 64 steps; blur: 0.07-0.1 at 64 but 0.75 at 256), in bf16,
    fp32, and fp32 with TF32 off. Autograd matched central finite differences at α=0.9, so the
    gradients are right; ``f`` along the path is just rough at many scales (finite-difference
    slopes at α=0.5 swing between -1.6 and +1.3 as the step shrinks), and a Riemann sum of such a
    derivative converges slowly and erratically. Maps returned for rendering are
    ``|per-patch Σ IG|``; the signed maps are in ``last_signed_maps``.
    """

    default_map_shape = (16, 16)

    def __init__(
        self,
        policy: Gr00tPolicy,
        n_steps: int = 16,
        seed: int = 0,
        denoise_steps: int | None = None,
        baseline: str = "zeros",
        blur_sigma: float = 16.0,
    ):
        if baseline not in {"zeros", "blur"}:
            raise ValueError(f"baseline must be 'zeros' or 'blur', got {baseline!r}")
        self.policy = policy
        self.n_steps = n_steps
        self.baseline = baseline
        self.blur_sigma = blur_sigma
        self.pipe = _ActionHeadPipeline(policy, denoise_steps, seed)
        vcfg = policy.model.backbone.model.config.vision_config
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2) or 2)
        img_proc = GradCAMBackend._find_image_processor(policy)
        self.patch = int(getattr(img_proc, "patch_size", 16) or 16)
        self.temporal = int(getattr(img_proc, "temporal_patch_size", 2) or 2)
        self.last_completeness: dict[str, float] = {}
        self.last_signed_maps: list[np.ndarray] | None = None

    def _f(self, prep, pv) -> tuple[float, torch.Tensor]:
        action_pred, _ = self.pipe.run(prep, pixel_values=pv, grad=False)
        return float(self.pipe.target(action_pred)), action_pred

    def _blurred(self, x: torch.Tensor, grid: np.ndarray) -> torch.Tensor:
        """Unpatchify each camera (merge-aware order), blur every channel/temporal slice,
        re-patchify."""
        p, tp = self.patch, self.temporal
        xs = x.detach().float().cpu().numpy().copy()
        for s, e, t, gh, gw in _camera_patch_ranges(grid, len(grid)):
            pos = _merge_aware_positions(t, gh, gw, self.merge)
            patches = xs[s:e].reshape(e - s, 3, tp, p, p)
            canvas = np.zeros((3, tp, gh * p, gw * p), np.float32)
            for i, (r, c) in enumerate(pos):
                canvas[:, :, r * p : (r + 1) * p, c * p : (c + 1) * p] = patches[i]
            for ch in range(3):
                for k in range(tp):
                    canvas[ch, k] = cv2.GaussianBlur(canvas[ch, k], (0, 0), self.blur_sigma)
            for i, (r, c) in enumerate(pos):
                patches[i] = canvas[:, :, r * p : (r + 1) * p, c * p : (c + 1) * p]
            xs[s:e] = patches.reshape(e - s, -1)
        return torch.as_tensor(xs, device=x.device).to(x.dtype)

    def compute(self, parsed_obs, n_cameras):
        prep = self.pipe.prepare(parsed_obs)
        x = prep.backbone_inputs["pixel_values"].detach()
        baseline = (
            torch.zeros_like(x) if self.baseline == "zeros" else self._blurred(x, prep.grid)
        )
        total = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for k in range(self.n_steps):
            alpha = (k + 0.5) / self.n_steps
            xk = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
            action_pred, _ = self.pipe.run(prep, pixel_values=xk, grad=True, backbone_grad=True)
            (g,) = torch.autograd.grad(self.pipe.target(action_pred), xk)
            total += g.float()
            del action_pred, g, xk
            _free_cuda()
        attributions = (x.float() - baseline.float()) * (total / self.n_steps)

        f_x, action_pred = self._f(prep, x)
        f_base, _ = self._f(prep, baseline)
        attr_sum = float(attributions.sum())
        delta = f_x - f_base
        self.last_completeness = {
            "sum_attributions": attr_sum,
            "f_x": f_x,
            "f_baseline": f_base,
            "delta": delta,
            "rel_error": abs(attr_sum - delta) / max(abs(delta), 1e-12),
        }

        per_patch = attributions.sum(dim=-1).cpu().numpy()
        signed = [
            _scatter_patch_values(per_patch[s:e], t, gh, gw, self.merge)
            for s, e, t, gh, gw in _camera_patch_ranges(prep.grid, n_cameras)
        ]
        self.last_signed_maps = signed
        action_chunk = self.pipe.decode(action_pred, prep)
        _free_cuda()
        return [np.abs(m) for m in signed], action_chunk


# -- 5. Erasure / occlusion faithfulness probe -----------------------------------------


class OcclusionProbe:
    """Erasure test: set chosen vision patches to the IG baseline (0 in normalized pixel space,
    the per-channel mean colour) and measure how far the decoded-region normalized action chunk
    moves. Compare occluding a method's top cells against equal-area random cells — the
    deletion idea of Petsiuk et al. (RISE, 2018) and the erasure test of Serrano & Smith (2019).

    Usage::

        probe = OcclusionProbe(policy)
        probe.set_observation(parsed_obs)
        delta = probe.action_delta({cam_idx: bool_mask})   # mask on the token or patch grid
    """

    def __init__(self, policy: Gr00tPolicy, seed: int = 0, denoise_steps: int | None = None):
        self.pipe = _ActionHeadPipeline(policy, denoise_steps, seed)
        vcfg = policy.model.backbone.model.config.vision_config
        self.merge = int(getattr(vcfg, "spatial_merge_size", 2) or 2)
        self._prep: _PreparedInputs | None = None
        self._reference: torch.Tensor | None = None

    def set_observation(self, parsed_obs: dict[str, Any]) -> np.ndarray:
        """Cache the inputs and the unoccluded prediction; returns the normalized chunk."""
        self._prep = self.pipe.prepare(parsed_obs)
        action_pred, _ = self.pipe.run(self._prep, grad=False)
        self._reference = self.pipe.valid(action_pred)
        return self._reference.cpu().numpy()[0]

    def grid_shapes(self, level: str = "token") -> list[tuple[int, int]]:
        """Per-camera ``(rows, cols)`` of the token grid (post-merge, matches attention maps) or
        the patch grid (pre-merge, matches Grad-CAM / IG maps)."""
        f = self.merge if level == "token" else 1
        return [(int(g[1]) // f, int(g[2]) // f) for g in self._prep.grid]

    def occluded_pixel_values(self, cell_masks: dict[int, np.ndarray]) -> torch.Tensor:
        pv = self._prep.backbone_inputs["pixel_values"].detach().clone()
        ranges = _camera_patch_ranges(self._prep.grid, len(self._prep.grid))
        for cam, mask in cell_masks.items():
            start, end, t, gh, gw = ranges[cam]
            mask = np.asarray(mask, dtype=bool)
            if gh % mask.shape[0] or gw % mask.shape[1]:
                raise ValueError(f"mask {mask.shape} does not tile the {gh}x{gw} patch grid")
            fr, fc = gh // mask.shape[0], gw // mask.shape[1]
            pos = _merge_aware_positions(t, gh, gw, self.merge)
            hit = mask[pos[:, 0] // fr, pos[:, 1] // fc]
            rows = torch.as_tensor(np.nonzero(hit)[0] + start, device=pv.device)
            pv[rows] = 0
        return pv

    def action_delta(self, cell_masks: dict[int, np.ndarray]) -> float:
        """Mean squared change of the decoded-region normalized action chunk."""
        if self._prep is None:
            raise RuntimeError("call set_observation() first")
        action_pred, _ = self.pipe.run(
            self._prep, pixel_values=self.occluded_pixel_values(cell_masks), grad=False
        )
        return float(((self.pipe.valid(action_pred) - self._reference) ** 2).mean())


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def render_overlay(
    frame_rgb: np.ndarray,
    attn_map: np.ndarray,
    alpha: float,
    colormap: int,
    normalize: str,
    vmax_ref: float | None,
    pct: float = 100.0,
) -> np.ndarray:
    """Blend an (h, w) attention grid over an RGB frame. Returns BGR for cv2 writers."""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = frame_bgr.shape[:2]

    m = attn_map.astype(np.float32)
    if normalize == "frame":
        lo = float(m.min())
        hi = float(np.percentile(m, pct)) if pct < 100 else float(m.max())
    else:  # "global" — comparable across frames of a trajectory
        lo, hi = 0.0, float(vmax_ref if vmax_ref else m.max())
    m = (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)
    m = np.clip(m, 0.0, 1.0)

    heat = cv2.resize((m * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(heat, colormap)
    return cv2.addWeighted(heat, alpha, frame_bgr, 1.0 - alpha, 0.0)


def label(img: np.ndarray, text: str, org: tuple[int, int] = (8, 22)) -> np.ndarray:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------------------
# Eval loop
# --------------------------------------------------------------------------------------


def evaluate_trajectory(
    policy: Gr00tPolicy,
    loader: LeRobotEpisodeLoader,
    backend: SaliencyBackend,
    traj_id: int,
    embodiment_tag: EmbodimentTag,
    steps: int,
    action_horizon: int,
    out_dir: Path,
    cfg: "ArgsConfig",
) -> dict[str, float]:
    traj = loader[traj_id]
    actual_steps = min(steps, len(traj))
    logging.info(f"[traj {traj_id}] {actual_steps} steps (trajectory length {len(traj)})")

    video_keys = loader.modality_configs["video"].modality_keys
    action_keys = loader.modality_configs["action"].modality_keys
    mc = deepcopy(loader.modality_configs)
    mc.pop("action")

    frames: list[np.ndarray] = []          # RGB frames per camera, per inference point
    attn_per_point: list[list[np.ndarray]] = []
    pred_actions: list[np.ndarray] = []
    infer_points: list[int] = []

    for step in range(0, actual_steps, action_horizon):
        dp = extract_step_data(traj, step, mc, embodiment_tag)
        obs: dict[str, Any] = {}
        for k, v in dp.states.items():
            obs[f"state.{k}"] = v
        images_this_step = {}
        for k, v in dp.images.items():
            arr = np.array(v)
            obs[f"video.{k}"] = arr
            images_this_step[k] = arr
        for lk in loader.modality_configs["language"].modality_keys:
            obs[lk] = dp.text
        parsed = parse_observation_gr00t(obs, loader.modality_configs)

        maps, action_chunk = backend.compute(parsed, len(video_keys))
        if maps is None:
            logging.warning(f"[traj {traj_id}] no saliency captured at step {step}")
            maps = [np.zeros((8, 8), np.float32) for _ in video_keys]

        if cfg.debug_reconstruct and step == 0 and isinstance(backend, GradCAMBackend):
            recon = backend.reconstruct_image(0)
            if recon is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"traj_{traj_id}_model_input_recon.png"
                cv2.imwrite(
                    str(path),
                    cv2.cvtColor((recon * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                )
                logging.info(
                    f"[traj {traj_id}] wrote {path} — this is the actual resized/cropped image "
                    "the model sees; a coherent photo confirms the patch de-permutation."
                )

        # (T, H, W, C) -> take the single timestep
        frames.append([images_this_step[k][0] for k in video_keys])
        attn_per_point.append(maps)
        infer_points.append(step)

        for j in range(action_horizon):
            pred_actions.append(
                np.concatenate(
                    [np.atleast_1d(np.atleast_1d(action_chunk[f"action.{k}"])[j]) for k in action_keys],
                    axis=0,
                )
            )

    # Ground truth for the error HUD
    def stack(cols: list[str]) -> np.ndarray:
        d = {c: np.vstack([a for a in traj[c]]) for c in cols}
        return np.concatenate([d[c] for c in cols], axis=-1)

    gt = stack([f"action.{k}" for k in action_keys])[:actual_steps]
    pred = np.asarray(pred_actions)[:actual_steps]
    mse = float(np.mean((gt - pred) ** 2))
    mae = float(np.mean(np.abs(gt - pred)))

    # Global colour scale so brightness is comparable across the trajectory.
    # Use a percentile, not the max: raw gradient magnitudes are heavy-tailed (p99 is only
    # ~15-25% of the max on this model), so min-max scaling crushes 99% of the image into the
    # bottom of the colormap and the overlay renders flat.
    if attn_per_point:
        allvals = np.concatenate([m.reshape(-1) for maps in attn_per_point for m in maps])
        vmax = (
            float(np.percentile(allvals, cfg.vmax_percentile))
            if cfg.vmax_percentile < 100
            else float(allvals.max())
        )
    else:
        vmax = 1.0

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    video_path = out_dir / f"traj_{traj_id}_attention.mp4"
    frame_dir = out_dir / f"traj_{traj_id}_frames"
    if cfg.save_frames:
        frame_dir.mkdir(parents=True, exist_ok=True)

    for i, (cam_frames, maps) in enumerate(zip(frames, attn_per_point)):
        panels = []
        for key, frame_rgb, m in zip(video_keys, cam_frames, maps):
            panel = render_overlay(
                frame_rgb, m, cfg.alpha, getattr(cv2, f"COLORMAP_{cfg.colormap.upper()}"),
                cfg.normalize, vmax, cfg.vmax_percentile,
            )
            if cfg.show_raw:
                raw = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                panel = np.vstack([label(raw.copy(), f"{key} (raw)"), label(panel, f"{key} (attention)")])
            else:
                panel = label(panel, key)
            panels.append(panel)
        # Cameras may differ in resolution (e.g. the Dobot head is 430px tall, its wrist 480),
        # so match heights before stacking side by side.
        if len({p.shape[0] for p in panels}) > 1:
            target_h = max(p.shape[0] for p in panels)
            panels = [
                p if p.shape[0] == target_h
                else cv2.resize(p, (int(round(p.shape[1] * target_h / p.shape[0])), target_h),
                                interpolation=cv2.INTER_LINEAR)
                for p in panels
            ]
        canvas = np.hstack(panels)
        canvas = label(
            canvas,
            f"traj {traj_id}  step {infer_points[i]}  MSE {mse:.5f}",
            org=(8, canvas.shape[0] - 12),
        )

        if cfg.save_frames:
            cv2.imwrite(str(frame_dir / f"{infer_points[i]:05d}.png"), canvas)
        if writer is None:
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps,
                (canvas.shape[1], canvas.shape[0]),
            )
            if not writer.isOpened():
                logging.error(f"Could not open video writer for {video_path}; frames only.")
                writer = False  # sentinel: don't retry
        if writer:
            writer.write(canvas)

    if writer:
        writer.release()
        logging.info(f"[traj {traj_id}] wrote {video_path}")
    if cfg.save_frames:
        logging.info(f"[traj {traj_id}] wrote {len(frames)} frames to {frame_dir}")

    logging.info(f"[traj {traj_id}] MSE {mse:.6f}  MAE {mae:.6f}")
    return {"mse": mse, "mae": mae}


@dataclass
class ArgsConfig:
    """Render policy attention over camera frames during an open-loop replay."""

    model_path: str
    """Path to the model checkpoint directory."""

    dataset_path: str
    """Path to the LeRobot dataset to replay."""

    embodiment_tag: str = "new_embodiment"
    """Embodiment tag (name or value, case-insensitive)."""

    traj_ids: list[int] = field(default_factory=lambda: [0])
    """Trajectory ids to render."""

    steps: int = 350
    """Max steps per trajectory (capped by trajectory length)."""

    action_horizon: int = 16
    """Steps consumed per inference — also the sampling interval for rendered frames."""

    output_dir: str = "/home/sharan/attn_overlay"
    """Where videos/frames are written."""

    saliency: str = "attention"
    """'attention' = DiT action->image cross-attention (forward-only, 8x8 per camera).
    'gradcam' = gradient of the predicted action chunk w.r.t. pixel_values (needs a backward
    pass, much heavier, but resolves at the vision input grid — typically 256x256).
    Extended: 'resolved', 'relevance', 'feature_gradcam', 'ig' (see module docstring)."""

    layers: list[int] | None = None
    """attention only: image cross-attention block indices to average. Default: all of them."""

    denoise_steps: int | None = None
    """gradcam only: override num_inference_timesteps for the differentiated forward.
    Backprop holds activations for every step, so 1 cuts memory ~4x vs the default 4 and
    barely changes the map's shape. Restored afterwards."""

    seed: int = 0
    """Seed for the flow-matching initial noise (gr00t_n1d7.py:335). Applies to BOTH modes —
    without it the predicted actions, and so the reported MSE, vary ~20% run to run."""

    cam_method: str = "grad"
    """gradcam only: 'grad' = |d action / d pixel|; 'gradxinput' = |grad * input|
    (suppresses response in near-black regions, often visually cleaner)."""

    cam_level: str = "patch"
    """gradcam only: 'patch' = one value per 16x16 vision patch (a 16x16 map) — coarse like
    classic Grad-CAM, which is what makes it readable. 'pixel' = full 256x256 gradient
    resolution, truer to vanilla gradient saliency but markedly noisier."""

    cam_smooth: float = 2.0
    """gradcam only: Gaussian sigma applied to the raw gradient map. Pixel gradients are
    speckly; 0 disables."""

    debug_reconstruct: bool = False
    """gradcam only: also write the image rebuilt from pixel_values at step 0. A coherent
    photo proves the merge-aware patch de-permutation is right; a block-shuffled mess proves
    it is wrong."""

    rows: str = "action"
    """resolved/relevance only: query rows to visualize — 'action' (decoded horizon), 'state',
    'padding', 'action+padding' or 'all' (= what --saliency attention averages)."""

    relevance_mode: str = "grad_attn"
    """relevance only: 'grad_attn' (Chefer et al. 2021, attention x gradient, one backward pass)
    or 'attn' (same propagation with raw attention, forward-only)."""

    vision_layer: int = -1
    """feature_gradcam only: vision-tower block whose output is used (negative = from the end)."""

    ig_steps: int = 16
    """ig only: interpolation points (each is a full backward pass)."""

    alpha: float = 0.5
    """Heatmap opacity, 0-1."""

    colormap: str = "jet"
    """OpenCV colormap name, e.g. jet, inferno, turbo, viridis."""

    normalize: str = "global"
    """'global' = one colour scale per trajectory (frames comparable);
    'frame' = rescale each frame independently (structure clearer, brightness not comparable)."""

    vmax_percentile: float = 99.0
    """Percentile used as the top of the colour scale instead of the raw max. Gradient
    magnitudes are heavy-tailed — on this model p99 is only ~15-25% of the max, so scaling to
    the max renders the overlay almost uniformly flat. 100 restores plain min-max."""

    fps: int = 4
    """Video frame rate. Frames are emitted once per inference, not per control step."""

    save_frames: bool = False
    """Also write each rendered frame as a PNG."""

    show_raw: bool = True
    """Stack the unmodified frame above the overlay for comparison."""

    device: str = "cuda"
    """Device to run the model on."""


def main(cfg: ArgsConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tag = EmbodimentTag.resolve(cfg.embodiment_tag)

    policy = Gr00tPolicy(embodiment_tag=tag, model_path=cfg.model_path, device=cfg.device)
    modality = policy.get_modality_config()
    logging.info(f"Video modality keys: {modality['video'].modality_keys}")

    dataset = LeRobotEpisodeLoader(
        dataset_path=cfg.dataset_path,
        modality_configs=modality,
        # video_backend="torchcodec",
        # video_backend_kwargs=None,
    )
    logging.info(f"Dataset length: {len(dataset)}")

    choices = {"attention", "gradcam", "resolved", "relevance", "feature_gradcam", "ig"}
    if cfg.saliency not in choices:
        raise ValueError(f"--saliency must be one of {sorted(choices)}, got {cfg.saliency!r}")

    if cfg.saliency == "attention":
        backend: SaliencyBackend = AttentionBackend(policy, cfg.layers, seed=cfg.seed)
        logging.info(
            f"Saliency: attention | image cross-attention layers available "
            f"{backend.image_layers}; using {backend.layers}"
        )
    elif cfg.saliency == "resolved":
        backend = ResolvedAttentionBackend(policy, seed=cfg.seed, rows=cfg.rows)
        logging.info(f"Saliency: resolved attention | rows={cfg.rows}")
    elif cfg.saliency == "relevance":
        backend = RelevanceBackend(
            policy, mode=cfg.relevance_mode, seed=cfg.seed,
            denoise_steps=cfg.denoise_steps, rows=cfg.rows,
        )
        logging.info(f"Saliency: relevance | mode={cfg.relevance_mode} rows={cfg.rows}")
    elif cfg.saliency == "feature_gradcam":
        backend = FeatureGradCAMBackend(
            policy, layer_index=cfg.vision_layer, seed=cfg.seed, denoise_steps=cfg.denoise_steps
        )
        logging.info(f"Saliency: feature Grad-CAM | vision block {backend.layer_index}")
    elif cfg.saliency == "ig":
        backend = IntegratedGradientsBackend(
            policy, n_steps=cfg.ig_steps, seed=cfg.seed, denoise_steps=cfg.denoise_steps
        )
        logging.info(f"Saliency: integrated gradients | steps={cfg.ig_steps}")
    else:
        backend = GradCAMBackend(
            policy,
            denoise_steps=cfg.denoise_steps,
            seed=cfg.seed,
            method=cfg.cam_method,
            smooth=cfg.cam_smooth,
            level=cfg.cam_level,
        )
        logging.info(
            f"Saliency: gradcam | level={cfg.cam_level} method={cfg.cam_method} smooth={cfg.cam_smooth} "
            f"seed={cfg.seed} patch={backend.patch} merge={backend.merge}"
        )

    out_dir = Path(cfg.output_dir)
    results = {}
    try:
        for traj_id in cfg.traj_ids:
            if traj_id >= len(dataset):
                logging.warning(f"Trajectory {traj_id} out of range; skipping.")
                continue
            results[traj_id] = evaluate_trajectory(
                policy, dataset, backend, traj_id, tag, cfg.steps, cfg.action_horizon, out_dir, cfg
            )
    finally:
        backend.close()

    if results:
        logging.info("")
        logging.info(f"{'traj':>6}  {'MSE':>10}  {'MAE':>10}")
        for tid, r in results.items():
            logging.info(f"{tid:>6}  {r['mse']:>10.6f}  {r['mae']:>10.6f}")
        logging.info(
            f"{'mean':>6}  {np.mean([r['mse'] for r in results.values()]):>10.6f}  "
            f"{np.mean([r['mae'] for r in results.values()]):>10.6f}"
        )
    logging.info(f"Output: {out_dir}")


if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
