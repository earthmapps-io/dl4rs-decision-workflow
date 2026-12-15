"""The D-FINE detector (Hugging Face `transformers` 4.56.2, pinned): checkpoints, preprocessing, ignore-aware loss,
prediction.

- Checkpoints: the COCO models published by `ustc-community` (Apache-2.0), pinned by revision.
- Preprocessing = the checkpoint's own `preprocessor_config.json` minus the resize: rescale by 1/255, no mean/std
  (`do_normalize: false`), and zero padding to a multiple of 32 instead of resizing to 640 × 640.
- Boxes: D-FINE predicts cxcywh normalised by the *padded* input size; `predict` returns xyxy boxes in pixel corner
  coordinates of the unpadded tile, one per query (no NMS inside a tile: D-FINE's matching is one-to-one).
- `pixel_mask` is not used by D-FINE (transformers 4.56.2 computes it and drops it), so padding is handled by the
  don't-care mask in the loss and by dropping predictions centred in the padding.
- Inputs (`load_detector(inputs=…)`): `rgb` is the published model. `ms` reads the four MS bands on the MS grid and
  `rgb+ms` reads both sensors (`fusion.py`). Everything else (weights, loss, recipe) is the same for the three, and
  `predict` always returns boxes on the RGB grid of the tile, so the three are scored against the same reference.

Ignore-aware loss. Background is learned only in the VFL classification term, where every *unmatched* query gets the
weight α·p^γ towards "no object" (`RTDetrLoss.loss_labels_vfl`). Here an unmatched query whose predicted box lies at
least `dontcare_frac` on don't-care pixels gets weight 0, so an unknown tree is never taught as background. Matched
queries never change. Matching, box terms, FGL and DDF are HF's own. The rule reaches every output that uses the term
(final layer, auxiliary layers, encoder proposals, denoising groups). Don't-care information travels in each label
dict as `dontcare_integral` (integral image on the padded input grid).

Which outputs get which loss. `ignore_aware_dfine_loss` is installed through the public `model.loss_function` setter
and replaces HF's `DFineForObjectDetectionLoss`, which in transformers 4.56.2 hands the outputs to the criterion in a
way that differs from the published D-FINE code (`DFINETransformer.forward`, github.com/Peterande/D-FINE):
- its main (last-layer) loss still contains the denoising queries. They are noised copies of the true boxes, so the
  matcher pairs every tree with one of them, and the ordinary queries of the last layer, the ones `predict` reads,
  are taught "background" for every tree (no score rose above 0.12 after 5 epochs). The library's main branch has
  since removed them from the main loss;
- the decoder returns one entry more for scores and boxes than for corner distributions (layer 0 before its box
  refinement comes first), and HF pairs the lists from the front: layer 0 is scored twice, layer 1 never, and each
  layer's scores meet the next layer's corners. The same shift drops the last layer of the denoising group.
Here the outputs are grouped as the published code groups them (`decoder_outputs`, `ignore_aware_dfine_loss`). One
difference from the published criterion remains, as in HF: every layer uses its own matching for all its terms (the
published code uses the union of the layers' matches for the box and FGL terms). In eval mode only the last layer is
computed and the loss equals HF's exactly.
"""
from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import rasterio  # noqa: F401  (before torch: Windows DLL order)
import torch
import torch.nn.functional as F
from transformers import DFineForObjectDetection
from transformers.image_transforms import center_to_corners_format, corners_to_center_format
from transformers.loss.loss_d_fine import DFineLoss, _set_aux_loss, _set_aux_loss2
from transformers.loss.loss_for_object_detection import box_iou

from .fusion import adapt_stem_to_ms, attach_ms_fusion, fusion_options
from .samples import Batch, dontcare_fraction, dontcare_integral
from ..geometry import boxes_px_to_world, pixel_to_pixel

CHECKPOINTS = {  # model size → (Hugging Face repo, pinned revision); verified on the hub 2026-11-16
    "n": ("ustc-community/dfine-nano-coco", "066438d3d8f0da137a37b38fdf3368fd4afceced"),     # 2 levels (16, 32)
    "s": ("ustc-community/dfine-small-coco", "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"),
    "m": ("ustc-community/dfine-medium-coco", "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829"),
    "l": ("ustc-community/dfine-large-coco", "aa8f8211545e4cff5adf52ea512f9ac74a9824ec"),
    "x": ("ustc-community/dfine-xlarge-coco", "ea4f6be7350bbe3c199ec6febc74168346cb5a68"),
}


# ------------------------------------------------------------------------------------------------ ignore-aware loss
def normalised_box_dontcare(boxes_cxcywh: torch.Tensor, integral: torch.Tensor) -> torch.Tensor:
    """Fraction of each normalised (N, 4) cxcywh box on don't-care pixels (outside the image counts as don't-care)."""
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    xyxy = center_to_corners_format(boxes_cxcywh.float()) * torch.tensor([w, h, w, h], device=boxes_cxcywh.device)
    return dontcare_fraction(xyxy, integral)


class IgnoreAwareDFineLoss(DFineLoss):
    dontcare_frac: float = 0.5

    def ignored_queries(self, pred_boxes: torch.Tensor, targets: list[dict], idx) -> torch.Tensor:
        """(B, Q) bool: unmatched queries whose box lies ≥ dontcare_frac on don't-care pixels."""
        ignored = torch.zeros(pred_boxes.shape[:2], dtype=torch.bool, device=pred_boxes.device)
        for b, target in enumerate(targets):
            integral = target.get("dontcare_integral")
            if integral is not None:
                ignored[b] = normalised_box_dontcare(pred_boxes[b].detach(), integral) >= self.dontcare_frac
        ignored[idx] = False
        return ignored

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        # RTDetrLoss.loss_labels_vfl (transformers 4.56.2) with one change: `weight` is zeroed for ignored queries.
        if "pred_boxes" not in outputs:
            raise KeyError("No predicted boxes found in outputs")
        if "logits" not in outputs:
            raise KeyError("No predicted logits found in outputs")
        idx = self._get_source_permutation_idx(indices)

        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([_target["boxes"][i] for _target, (_, i) in zip(targets, indices)], dim=0)
        ious, _ = box_iou(center_to_corners_format(src_boxes.detach()), center_to_corners_format(target_boxes))
        ious = torch.diag(ious)

        src_logits = outputs["logits"]
        target_classes_original = torch.cat([_target["class_labels"][i] for _target, (_, i) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64,
                                    device=src_logits.device)
        target_classes[idx] = target_classes_original
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_original = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_original[idx] = ious.to(target_score_original.dtype)
        target_score = target_score_original.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits.detach())
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score
        weight = weight * (~self.ignored_queries(outputs["pred_boxes"], targets, idx)).unsqueeze(-1).to(weight.dtype)

        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction="none")
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_vfl": loss}


def decoder_outputs(scores: torch.Tensor, boxes: torch.Tensor, corners: torch.Tensor, refs: torch.Tensor) -> list[dict]:
    """One dict per decoder layer: its scores with its own boxes, corner distributions and reference points, and the
    last layer as the teacher of all (DDF). (B, entries, Q, ·) tensors of one group of queries, as the HF decoder
    returns them in train mode: `scores` and `boxes` carry one entry more in front (layer 0 before its box
    refinement), which is not a layer output and is left out here."""
    if scores.shape[1] != corners.shape[1] + 1 or boxes.shape[1] != refs.shape[1] + 1:
        raise ValueError(f"expected one entry more for scores and boxes than for corners: {tuple(scores.shape)}, "
                         f"{tuple(boxes.shape)}, {tuple(corners.shape)}, {tuple(refs.shape)}")
    return _set_aux_loss2(scores[:, 1:].transpose(0, 1), boxes[:, 1:].transpose(0, 1), corners.transpose(0, 1),
                          refs.transpose(0, 1), corners[:, -1], scores[:, -1])


def ignore_aware_dfine_loss(logits, labels, device, pred_boxes, config, outputs_class=None, outputs_coord=None,
                            enc_topk_logits=None, enc_topk_bboxes=None, denoising_meta_values=None,
                            predicted_corners=None, initial_reference_points=None, dontcare_frac: float = 0.5,
                            **kwargs):
    """The D-FINE loss on the outputs of the HF model, grouped as in the published code (module docstring), with
    `IgnoreAwareDFineLoss` as criterion. Returns (total, terms, auxiliary outputs). Terms in train mode:
    - `loss_{vfl,bbox,giou,fgl}`: the last decoder layer, ordinary queries only (`loss_ddf` is 0: it is the teacher);
    - `…_aux_i`: decoder layer i; `…_pre`: layer 0 before its box refinement; `…_enc`: the encoder proposals;
    - `…_dn_i`, `…_dn_pre`: the same for the denoising queries (absent when the batch has no tree).
    In eval mode the model computes the last layer only: `loss_{vfl,bbox,giou}`."""
    criterion = IgnoreAwareDFineLoss(config)
    criterion.dontcare_frac = dontcare_frac
    criterion.to(device)
    groups = [outputs_class, outputs_coord.clamp(min=0, max=1), predicted_corners, initial_reference_points]
    denoising = None
    if denoising_meta_values is not None:        # the denoising queries come first in every tensor: take them out
        parts = [torch.split(t, denoising_meta_values["dn_num_split"], dim=2) for t in groups]
        denoising, groups = [p[0] for p in parts], [p[1] for p in parts]
    scores, boxes, corners, _ = groups
    if scores.shape[1] == corners.shape[1]:      # eval mode: the last layer only
        loss_dict = criterion({"logits": scores[:, -1], "pred_boxes": boxes[:, -1]}, labels)
        return sum(loss_dict.values()), loss_dict, None
    layers = decoder_outputs(*groups)
    auxiliary = layers[:-1] + _set_aux_loss([scores[:, 0], enc_topk_logits],
                                            [boxes[:, 0], enc_topk_bboxes.clamp(min=0, max=1)])
    outputs_loss = {**layers[-1], "auxiliary_outputs": auxiliary}
    if denoising is not None:
        outputs_loss["dn_auxiliary_outputs"] = decoder_outputs(*denoising) + _set_aux_loss([denoising[0][:, 0]],
                                                                                           [denoising[1][:, 0]])
        outputs_loss["denoising_meta_values"] = denoising_meta_values
    loss_dict = criterion(outputs_loss, labels)
    # the criterion numbers the auxiliary outputs in the order given: name the ones that are not decoder layers
    n = len(layers) - 1
    names = {f"_aux_{n}": "_pre", f"_aux_{n + 1}": "_enc", f"_dn_{n + 1}": "_dn_pre"}
    loss_dict = {next((k[:-len(old)] + new for old, new in names.items() if k.endswith(old)), k): v
                 for k, v in loss_dict.items()}
    return sum(loss_dict.values()), loss_dict, auxiliary


# ------------------------------------------------------------------------------------------------ the detector
@dataclass
class Detector:
    model: DFineForObjectDetection
    checkpoint: dict                  # repo, revision, safetensors sha256, licence
    loading: dict                     # missing / unexpected / newly initialised (mismatched) tensors
    num_classes: int
    dontcare_frac: float = 0.5
    extra: dict = field(default_factory=dict)
    inputs: str = "rgb"               # rgb | ms | rgb+ms (`samples.model_inputs`)


def checkpoint_file(repo: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, "model.safetensors", revision=revision))


# ------------------------------------------------------------------------------------------------ the stride-4 level
# The published D-FINE (S–X) has three feature levels, strides 8, 16, 32. A fourth, stride-4 level (HGNetV2 stage 1)
# is a configuration change, but it renumbers the levels: level 0 becomes the stride-4 level. `add_stride4_level`
# therefore puts every pretrained tensor at the level it was trained for:
# - moved by one level: the per-level input projections and the bottom-up path (PAN), which count from the finest level;
# - unchanged: backbone, the top-down path (FPN, which counts from the coarsest level), transformer encoder, decoder;
# - widened: the decoder's deformable attention gets sampling points on the new level; the pretrained points stay;
# - neighbour copy: the one new FPN block and PAN block (and their convolutions) start from the pretrained block of
#   the adjacent level (same shape) instead of random values. They are a starting point, not trained for stride 4;
# - new: the stride-4 input projection (its input has 64 channels, no pretrained counterpart) and the new sampling
#   points (D-FINE's standard initialisation).
SHIFTED = ("model.encoder_input_proj.", "model.decoder_input_proj.", "model.encoder.downsample_convs.",
           "model.encoder.pan_blocks.")
NEIGHBOUR = {"model.encoder.lateral_convs.2.": "model.encoder.lateral_convs.1.",     # top-down step 8 → 4
             "model.encoder.fpn_blocks.2.": "model.encoder.fpn_blocks.1.",
             "model.encoder.downsample_convs.0.": "model.encoder.downsample_convs.0.",  # bottom-up step 4 → 8
             "model.encoder.pan_blocks.0.": "model.encoder.pan_blocks.0.",
             "model.decoder_input_proj.0.": "model.decoder_input_proj.0."}
ATTENTION = {"encoder_attn.sampling_offsets.": 2, "encoder_attn.attention_weights.": 1}    # values per point


def four_level_config(config):
    """The checkpoint's configuration with strides 4, 8, 16, 32 (the layout Dome-DETR uses for tiny objects)."""
    import copy
    cfg = copy.deepcopy(config)
    if cfg.num_feature_levels != 3 or list(cfg.feat_strides) != [8, 16, 32]:
        raise ValueError(f"a stride-4 level needs a 3-level model (strides 8, 16, 32), got {cfg.feat_strides}")
    b = cfg.backbone_config
    b.out_features, b.out_indices = ["stage1", "stage2", "stage3", "stage4"], [1, 2, 3, 4]
    b.hidden_sizes = list(b.stage_out_channels)       # the backbone reports its channels from hidden_sizes
    cfg.encoder_in_channels = list(b.stage_out_channels)
    cfg.decoder_in_channels = [cfg.encoder_hidden_dim] * 4
    cfg.feat_strides, cfg.num_feature_levels, cfg.encode_proj_layers = [4, 8, 16, 32], 4, [3]
    points = cfg.decoder_n_points if isinstance(cfg.decoder_n_points, list) else [cfg.decoder_n_points] * 3
    cfg.decoder_n_points = [points[0], *points]       # the new level samples as many points as the old finest level
    return cfg


def source_key(key: str) -> str | None:
    """Where a tensor of the 4-level model comes from in the 3-level model (None: nothing was trained for it)."""
    for prefix in SHIFTED:
        if key.startswith(prefix):
            index, _, rest = key[len(prefix):].partition(".")
            return None if index == "0" else f"{prefix}{int(index) - 1}.{rest}"
    return key


def widen_points(fresh: torch.Tensor, trained: torch.Tensor, n_heads: int, n_new: int, per_point: int) -> torch.Tensor:
    """Deformable-attention rows are ordered (head, point, value) with the points of level 0 first: keep the fresh
    rows of the `n_new` points of the new level and put the pretrained rows of the old levels after them."""
    out = fresh.clone().reshape(n_heads, -1, per_point, *fresh.shape[1:])
    out[:, n_new:] = trained.reshape(n_heads, -1, per_point, *trained.shape[1:])
    return out.reshape(fresh.shape)


def add_stride4_level(model: DFineForObjectDetection) -> tuple[DFineForObjectDetection, dict]:
    """A 4-level copy of a loaded 3-level D-FINE with every pretrained weight at its level (see above), and the
    report of where each tensor came from: {moved, widened, neighbour_copy, new, parameter shares}."""
    trained = model.state_dict()
    wide = DFineForObjectDetection(four_level_config(model.config))
    state = wide.state_dict()
    n_heads, n_new = wide.config.decoder_attention_heads, wide.config.decoder_n_points[0]
    report = {"moved": [], "widened": [], "neighbour_copy": [], "new": []}
    for key, fresh in state.items():
        src = source_key(key)
        per_point = next((v for k, v in ATTENTION.items() if k in key), None)
        neighbour = next((key.replace(new, old, 1) for new, old in NEIGHBOUR.items() if key.startswith(new)), None)
        if key.endswith("num_points_scale"):
            continue                                   # a constant derived from the configuration
        if per_point:
            state[key] = widen_points(fresh, trained[key], n_heads, n_new, per_point)
            report["widened"].append(key)
        elif src is not None and src in trained and trained[src].shape == fresh.shape:
            state[key] = trained[src]
            if src != key:
                report["moved"].append(key)
        elif neighbour in trained and trained[neighbour].shape == fresh.shape:
            state[key] = trained[neighbour]
            report["neighbour_copy"].append(key)
        else:
            report["new"].append(key)
    wide.load_state_dict(state)
    # Hugging Face draws BatchNorm weights like convolution weights, from N(0, 0.01). Every pretrained norm is
    # overwritten by the checkpoint, but the norm of the new stride-4 projection would keep ~0.01 and, with its
    # statistics frozen, hand the stride-4 features on about 1,500× weaker than the other levels. It starts at 1,
    # the PyTorch default.
    report["new_norm_weight_one"] = []
    for name, module in wide.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d) and f"{name}.weight" in report["new"]:
            torch.nn.init.ones_(module.weight)
            report["new_norm_weight_one"].append(name)
    count = {name: p.numel() for name, p in wide.named_parameters()}
    total = sum(count.values())
    for group in ("neighbour_copy", "new"):
        report[f"{group}_share"] = sum(count.get(k, 0) for k in report[group]) / total
    report["widened_new_share"] = sum(count.get(k, 0) for k in report["widened"]) * n_new / \
        sum(wide.config.decoder_n_points) / total
    return wide.eval(), report


def start_class_scores_low(model: DFineForObjectDetection, prior: float = 0.01) -> dict:
    """Give the newly initialised class heads the bias at which every query starts with score `prior`, the published
    D-FINE initialisation. Hugging Face derives the prior from the number of classes, 1 / (classes + 1): 0.012 for
    COCO, but 0.5 for a single class, so that all 300 queries of every layer would start as confident detections."""
    heads = [*model.class_embed, model.model.enc_score_head]
    for head in heads:
        torch.nn.init.constant_(head.bias, -math.log((1 - prior) / prior))
    return {"prior_score": prior, "heads": len(heads)}


def load_detector(model_size: str = "s", num_classes: int | None = 1, dontcare_frac: float = 0.5,
                  revision: str | None = None, pretrained: bool = True, feature_levels: int = 3,
                  inputs: str = "rgb", fusion: dict | None = None) -> Detector:
    """COCO-pretrained D-FINE with a head for `num_classes` (None keeps the 80-class COCO head, for parity tests).
    `feature_levels` 3 is the published model (strides 8, 16, 32); 4 adds the stride-4 level (`add_stride4_level`).
    `pretrained=False` builds the same architecture with random weights (tests only).
    `inputs` (`samples.model_inputs`): `rgb` is the published model; `ms` gives its stem four bands; `rgb+ms` adds a
    second backbone for MS and the fusion (`fusion.py`; `fusion` = the section of the run config). All three start
    from the same COCO weights and differ in nothing else."""
    if feature_levels not in (3, 4) or (feature_levels == 4 and model_size == "n"):
        raise ValueError(f"feature_levels {feature_levels} is not available for D-FINE-{model_size.upper()} "
                         "(3 or 4 for S–X; N has two levels)")
    if inputs not in ("rgb", "ms", "rgb+ms"):
        raise ValueError(f"inputs {inputs!r}: rgb, ms or rgb+ms")
    repo, pinned = CHECKPOINTS[model_size]
    revision = revision or pinned
    kwargs = {} if num_classes is None else {"num_labels": num_classes, "ignore_mismatched_sizes": True}
    if pretrained:
        model, info = DFineForObjectDetection.from_pretrained(repo, revision=revision, output_loading_info=True,
                                                              **kwargs)
        sha = hashlib.sha256(checkpoint_file(repo, revision).read_bytes()).hexdigest()
    else:
        from transformers import DFineConfig
        config = DFineConfig.from_pretrained(repo, revision=revision, **({} if num_classes is None
                                                                         else {"num_labels": num_classes}))
        model, info, sha = DFineForObjectDetection(config), {"missing_keys": ["<all: random init>"]}, None
    if model.config.anchor_image_size is not None or model.config.eval_size is not None:
        raise RuntimeError("checkpoint fixes the input size (anchor_image_size / eval_size): native sizes impossible")
    loading = {k: [str(x) for x in info.get(k, [])] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if num_classes is not None:                       # a new class head (the COCO head keeps its trained biases)
        loading["class_head_bias"] = start_class_scores_low(model)
    if feature_levels == 4:
        model, loading["stride4"] = add_stride4_level(model)
    if inputs == "ms":
        loading["ms_stem"] = adapt_stem_to_ms(model.model.backbone)
    if inputs == "rgb+ms":
        loading["fusion"] = attach_ms_fusion(model, **fusion_options(fusion))
    model.loss_function = functools.partial(ignore_aware_dfine_loss, dontcare_frac=dontcare_frac)
    return Detector(model, {"repo": repo, "revision": revision, "safetensors_sha256": sha, "license": "apache-2.0"},
                    loading, model.config.num_labels, dontcare_frac, inputs=inputs)


def feature_strides(det: Detector, hw: tuple[int, int]) -> list[int]:
    """Strides of the backbone feature maps for an input of size hw, measured from the tensor shapes (for a fusion
    model: of its RGB backbone, the grid it predicts on)."""
    device = next(det.model.parameters()).device
    backbone = det.model.model.backbone
    backbone, channels = getattr(backbone, "rgb", backbone), 4 if det.inputs == "ms" else 3
    with torch.no_grad():
        feats = backbone(torch.zeros(1, channels, *hw, device=device), torch.ones(1, *hw, device=device))
    strides = []
    for f, _ in feats:
        sh, sw = hw[0] / f.shape[-2], hw[1] / f.shape[-1]
        if sh != sw or sh != int(sh):
            raise AssertionError(f"non-integer stride for input {hw}: feature map {tuple(f.shape[-2:])}")
        strides.append(int(sh))
    return strides


def dfine_targets(batch: Batch, device) -> list[dict]:
    """Label dicts for D-FINE: class_labels, boxes (cxcywh normalised by the padded size), dontcare_integral."""
    hp, wp = batch.padded_hw
    scale = torch.tensor([wp, hp, wp, hp], dtype=torch.float32)
    targets = []
    for boxes, labels, dc in zip(batch.boxes, batch.labels, batch.dontcare):
        norm = corners_to_center_format(boxes.float() / scale) if len(boxes) else torch.zeros(0, 4)
        targets.append({"class_labels": labels.to(device), "boxes": norm.to(device),
                        "dontcare_integral": dontcare_integral(dc.to(device))})
    return targets


def forward(det: Detector, batch: Batch, device, with_labels: bool = False):
    """One call of the model on a batch made for its inputs. For RGB + MS, the MS windows and the pixel mapping to
    them go to the fusion backbone first (the Hugging Face model hands only `pixel_values` to its backbone)."""
    if batch.inputs != det.inputs:
        raise ValueError(f"a batch for inputs {batch.inputs!r} was given to a model for {det.inputs!r}")
    if det.inputs == "rgb+ms":
        det.model.model.backbone.set_ms(batch.ms_values.to(device), batch.rgb_to_ms.to(device))
    labels = {"labels": dfine_targets(batch, device)} if with_labels else {}
    return det.model(pixel_values=batch.pixel_values.to(device), **labels)


def compute_loss(det: Detector, batch: Batch, device) -> tuple[torch.Tensor, dict]:
    """Total loss and its terms for one batch (the model must be in train mode for denoising)."""
    out = forward(det, batch, device, with_labels=True)
    return out.loss, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in out.loss_dict.items()}


def postprocess(logits: torch.Tensor, pred_boxes: torch.Tensor, image_hw: list[tuple[int, int]],
                padded_hw: tuple[int, int], score_floor: float = 0.0) -> list[dict]:
    """One detection per query: sigmoid score and class of its best class, box in pixel corners of the unpadded
    image (clipped to it). Queries centred in the padding are dropped. Labels are returned as 1..C (metrics
    convention)."""
    hp, wp = padded_hw
    scores, labels = logits.float().sigmoid().max(-1)
    boxes = center_to_corners_format(pred_boxes.float()) * torch.tensor([wp, hp, wp, hp], device=pred_boxes.device)
    results = []
    for b, (h, w) in enumerate(image_hw):
        cx, cy = (boxes[b, :, 0] + boxes[b, :, 2]) / 2, (boxes[b, :, 1] + boxes[b, :, 3]) / 2
        keep = (cx < w) & (cy < h) & (scores[b] >= score_floor)
        bx = boxes[b, keep]
        bx = torch.stack([bx[:, 0].clamp(0, w), bx[:, 1].clamp(0, h), bx[:, 2].clamp(0, w), bx[:, 3].clamp(0, h)], 1)
        results.append({"boxes": bx.cpu(), "scores": scores[b, keep].cpu(), "labels": (labels[b, keep] + 1).cpu()})
    return results


def on_rgb_grid(results: list[dict], batch: Batch) -> list[dict]:
    """Detections in RGB pixel corners of each tile, whatever grid the model predicts on. A model on the MS grid
    (MS only, or RGB + MS built on MS) predicts in pixels of the MS window: its boxes are moved through the two
    affines of the tile (same ground position) and clipped to the RGB tile, so that every model is scored against
    the same reference on the same grid."""
    if batch.grid != "ms":
        return results
    for result, s in zip(results, batch.samples):
        h, w = s.rgb.shape[-2:]
        boxes = boxes_px_to_world(result["boxes"].numpy(), pixel_to_pixel(s.ms_affine, s.rgb_affine))
        result["boxes"] = torch.from_numpy(boxes.clip(0, [w, h, w, h])).float()
    return results


@torch.no_grad()
def predict(det: Detector, batch: Batch, device, score_floor: float = 0.0, amp: bool = False) -> list[dict]:
    """Detections per tile in eval mode, boxes in RGB pixel corners of the tile (`on_rgb_grid`). Full precision by
    default: under bf16 autocast D-FINE's normalised boxes are bf16 too, whose spacing near 1.0 is 2^-8 (≈ 3 px on
    a 768 px tile), too coarse for small crowns."""
    det.model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        out = forward(det, batch, device)
    return on_rgb_grid(postprocess(out.logits, out.pred_boxes, batch.image_hw, batch.padded_hw, score_floor), batch)


@torch.no_grad()
def predict_with_loss(det: Detector, batch: Batch, device, score_floor: float = 0.0) -> tuple[list[dict], dict]:
    """`predict` plus the loss terms in the same forward pass (fp32, eval mode). In eval mode D-FINE computes only
    the final decoder layer's terms (no auxiliary layers, no denoising): vfl, bbox, giou."""
    det.model.eval()
    out = forward(det, batch, device, with_labels=True)
    terms = {k: float(v) for k, v in out.loss_dict.items()}
    results = postprocess(out.logits, out.pred_boxes, batch.image_hw, batch.padded_hw, score_floor)
    return on_rgb_grid(results, batch), terms
