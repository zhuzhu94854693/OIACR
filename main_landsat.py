
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import math
import copy
import random
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision


# ============================================================
# 0. Config
# ============================================================

LOCAL_WEIGHTS = (
    "/home/user/storage/mainBack/zly/ucdcode/our/data/aerial_swinb_si.pth"
)

ROOT = "/home/user/storage/mainBack/zly/ucdcode/our/data/Landsat"

TRAIN_A = os.path.join(ROOT, "train", "im1")
TRAIN_B = os.path.join(ROOT, "train", "im2")

VAL_A = os.path.join(ROOT, "val", "im1")
VAL_B = os.path.join(ROOT, "val", "im2")
VAL_LABEL = os.path.join(ROOT, "val", "label")

TEST_A = os.path.join(ROOT, "test", "im1")
TEST_B = os.path.join(ROOT, "test", "im2")
TEST_LABEL = os.path.join(ROOT, "test", "label")

OUTPUT_DIR = os.path.join(
    "/home/user/storage/mainBack/zly/ucdresult/Landsat/our"
)


# ------------------------------------------------------------
# Pseudo-label settings
# ------------------------------------------------------------

LAMBDA_PSEUDO = 0.2

PSEUDO_POS_THR = 0.7
PSEUDO_NEG_THR = 0.3
PSEUDO_VALID_MIN = 0.02

SEM_POS_Q = 0.70
SEM_NEG_Q = 0.30

ANCHOR_NEG_Q = 0.10
ANCHOR_POS_Q = 0.90
LAMBDA_ANCHOR = 0.1


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

IMAGE_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 15

LR = 1e-4
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4
EMA_DECAY = 0.99
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FREEZE_BACKBONE = True


# ------------------------------------------------------------
# Inference
# ------------------------------------------------------------

USE_TTA = True
USE_MULTISCALE_TTA = True
MULTISCALE_LIST = (0.5, 1.0, 1.5)


# ------------------------------------------------------------
# ChangeHead
# ------------------------------------------------------------

USE_CHANGE_HEAD = True
CHANGE_CE_WEIGHT = 0.2


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

USE_TTA_VAL = True


# ------------------------------------------------------------
# Gradient clipping
# ------------------------------------------------------------

GRAD_CLIP = 5.0


# ------------------------------------------------------------
# DenseCRF refinement
# ------------------------------------------------------------

USE_CRF_REFINEMENT = True

# CRF is evaluated on validation after each epoch.
# Set False if validation CRF evaluation is too slow.
EVAL_CRF_ON_VAL = True

CRF_MAX_ITER = 10

# Local spatial smoothness.
CRF_POS_W = 3
CRF_POS_XY_STD = 1

# Dual-temporal bilateral guidance.
# RGB inputs are converted from [0,1] to uint8 [0,255].
CRF_TEMPORAL1_W = 2
CRF_TEMPORAL2_W = 2
CRF_BI_XY_STD = 30
CRF_BI_RGB_STD = 10

# Optional third bilateral term based on abs(img1-img2).
CRF_DIFF_W = 1
CRF_DIFF_XY_STD = 30
CRF_DIFF_RGB_STD = 10

# "dual": img1 + img2 (recommended first experiment)
# "dual_diff": img1 + img2 + abs(img1-img2)
CRF_GUIDANCE_MODE = "dual"

# 0.0: use pure CRF posterior; 0.2/0.4 can be tested on validation.
# Keep 0.0 for the primary dual-temporal CRF ablation.
CRF_FUSION_ALPHA = 0.0


# ============================================================
# 1. DenseCRF dependency
# ============================================================

if USE_CRF_REFINEMENT:
    try:
        import pydensecrf.densecrf as dcrf
        from pydensecrf.utils import unary_from_softmax
    except ImportError as exc:
        raise ImportError(
            "\nDenseCRF is enabled, but pydensecrf is not installed.\n"
            "Please install pydensecrf before running this script.\n"
            "For example:\n"
            "    pip install pydensecrf\n"
            "If installation fails under your Python/PyTorch environment, "
            "install a compatible pydensecrf build.\n"
        ) from exc


# ============================================================
# 2. Basic Utils
# ============================================================

def seed_everything(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_rgb(path):

    return (
        np.asarray(
            Image.open(path).convert("RGB")
        ).astype(np.float32) / 255.0
    )


def to_tensor(array):

    return torch.from_numpy(
        np.ascontiguousarray(array)
    ).permute(2, 0, 1).float()


def collect_pairs(dir_a, dir_b):

    extensions = {
        ".png", ".jpg", ".jpeg", ".tif", ".tiff"
    }

    files_a = {
        p.stem: p
        for p in Path(dir_a).glob("*")
        if p.suffix.lower() in extensions
    }

    files_b = {
        p.stem: p
        for p in Path(dir_b).glob("*")
        if p.suffix.lower() in extensions
    }

    names = sorted(
        set(files_a.keys()) & set(files_b.keys())
    )

    if len(names) == 0:
        raise RuntimeError(
            f"No image pairs found:\n{dir_a}\n{dir_b}"
        )

    missing_a = set(files_b.keys()) - set(files_a.keys())
    missing_b = set(files_a.keys()) - set(files_b.keys())

    print(
        f"[Dataset] {dir_a}: "
        f"A={len(files_a)}, B={len(files_b)}, "
        f"matched={len(names)}"
    )

    if missing_a or missing_b:
        print(
            f"[Dataset] unmatched A={len(missing_a)}, "
            f"unmatched B={len(missing_b)}"
        )

    return [
        (str(files_a[name]), str(files_b[name]), name)
        for name in names
    ]


def crop_pair(a, b, crop_size, training):

    if training:

        h, w = a.shape[:2]

        if h < crop_size or w < crop_size:

            new_h = max(h, crop_size)
            new_w = max(w, crop_size)

            a = np.array(
                Image.fromarray(
                    (a * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                )
            ) / 255.0

            b = np.array(
                Image.fromarray(
                    (b * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                )
            ) / 255.0

            h, w = new_h, new_w

        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)

        a = a[
            top:top + crop_size,
            left:left + crop_size
        ]

        b = b[
            top:top + crop_size,
            left:left + crop_size
        ]

        if random.random() < 0.5:
            a = a[:, ::-1].copy()
            b = b[:, ::-1].copy()

        if random.random() < 0.5:
            a = a[::-1].copy()
            b = b[::-1].copy()

    else:

        h, w = a.shape[:2]

        new_h = max(32, math.ceil(h / 32) * 32)
        new_w = max(32, math.ceil(w / 32) * 32)

        if (new_h, new_w) != (h, w):

            a = np.array(
                Image.fromarray(
                    (a * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                )
            ) / 255.0

            b = np.array(
                Image.fromarray(
                    (b * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                )
            ) / 255.0

    return a, b


# ============================================================
# 3. Dataset
# ============================================================

class PairDataset(Dataset):

    def __init__(
        self,
        pairs,
        crop_size,
        training,
        label_dir=None
    ):

        self.pairs = list(pairs)
        self.crop_size = crop_size
        self.training = training
        self.label_dir = label_dir

    def __len__(self):
        return len(self.pairs)

    def _load_label(self, name):

        if self.label_dir is None:
            return None

        extensions = [
            ".png", ".jpg", ".jpeg", ".tif", ".tiff"
        ]

        for ext in extensions:

            path = os.path.join(
                self.label_dir,
                name + ext
            )

            if os.path.exists(path):

                array = np.asarray(
                    Image.open(path)
                )

                if array.ndim == 3:
                    array = array[..., 0]

                return (array > 0).astype(np.int64)

        return None

    def __getitem__(self, index):

        path_a, path_b, name = self.pairs[index]

        a = read_rgb(path_a)
        b = read_rgb(path_b)

        a, b = crop_pair(
            a,
            b,
            self.crop_size,
            self.training
        )

        item = {
            "img1": to_tensor(a),
            "img2": to_tensor(b),
            "name": name
        }

        # Training dataset uses label_dir=None.
        label = self._load_label(name)

        if label is not None:

            if self.training:

                label = np.array(
                    Image.fromarray(
                        label.astype(np.uint8)
                    ).resize(
                        (a.shape[1], a.shape[0]),
                        Image.NEAREST
                    )
                )

            item["label_cd"] = torch.from_numpy(
                label.astype(np.int64)
            )

        return item


# ============================================================
# 4. SwinV2-B Backbone
# ============================================================

class SwinV2Backbone(nn.Module):

    def __init__(self, weights=LOCAL_WEIGHTS):

        super().__init__()

        self.swin = (
            torchvision.models.swin_transformer.swin_v2_b(
                weights=None
            )
        )

        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {weights}"
            )

        checkpoint = torch.load(
            weights,
            map_location="cpu"
        )

        if isinstance(checkpoint, dict):

            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]

            elif "model" in checkpoint:
                checkpoint = checkpoint["model"]

        prefix = "backbone.backbone."

        swin_sd = {
            k[len(prefix):]: v
            for k, v in checkpoint.items()
            if k.startswith(prefix)
        }

        if len(swin_sd) == 0:

            for current_prefix in [
                "module.backbone.",
                "backbone.",
                "module.",
                "encoder."
            ]:

                candidate = {
                    k[len(current_prefix):]: v
                    for k, v in checkpoint.items()
                    if k.startswith(current_prefix)
                }

                if len(candidate) > len(swin_sd):
                    swin_sd = candidate

        model_sd = self.swin.state_dict()

        matched_sd = {
            k: v
            for k, v in swin_sd.items()
            if (
                k in model_sd
                and model_sd[k].shape == v.shape
            )
        }

        if len(matched_sd) == 0:
            raise RuntimeError(
                "No compatible SwinV2 weights were loaded."
            )

        missing, unexpected = self.swin.load_state_dict(
            matched_sd,
            strict=False
        )

        matched_numel = sum(
            v.numel() for v in matched_sd.values()
        )

        total_numel = sum(
            v.numel() for v in model_sd.values()
        )

        print(
            f"[Swin] matched tensors: "
            f"{len(matched_sd)}/{len(model_sd)}"
        )

        print(
            f"[Swin] matched parameters: "
            f"{matched_numel / max(total_numel, 1):.2%}"
        )

        print(
            f"[Swin] missing={len(missing)}, "
            f"unexpected={len(unexpected)}"
        )

        if len(matched_sd) < 10:
            raise RuntimeError(
                "Too few pretrained weights matched."
            )

    def forward(self, x):

        outputs = []
        feature = x

        for i, layer in enumerate(self.swin.features):

            feature = layer(feature)

            if i in (1, 3, 5, 7):

                outputs.append(
                    feature.permute(
                        0, 3, 1, 2
                    ).contiguous()
                )

        if len(outputs) != 4:
            raise RuntimeError(
                f"Expected 4 Swin features, got {len(outputs)}."
            )

        return outputs


# ============================================================
# 5. Network Blocks
# ============================================================

class ConvNormAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3
    ):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)


class NullHead(nn.Module):

    def __init__(self, in_channels, hidden=64):

        super().__init__()

        self.encoder = nn.Sequential(
            ConvNormAct(in_channels, hidden),
            ConvNormAct(hidden, hidden),
            nn.Conv2d(hidden, hidden, 1)
        )

        self.mu = nn.Conv2d(hidden, 1, 1)
        self.sigma = nn.Conv2d(hidden, 1, 1)

    def forward(self, context):

        x = self.encoder(context)

        mu = torch.sigmoid(self.mu(x))

        sigma = torch.clamp(
            F.softplus(self.sigma(x)) + 0.02,
            0.02,
            0.5
        )

        return mu, sigma


class ChangeHead(nn.Module):

    def __init__(
        self,
        in_channels=1024,
        hidden=128
    ):

        super().__init__()

        self.net = nn.Sequential(
            ConvNormAct(in_channels, hidden),
            ConvNormAct(hidden, hidden),
            nn.Conv2d(hidden, 1, 1)
        )

    def forward(self, feature_difference):
        return self.net(feature_difference)


# ============================================================
# 6. NDC-CD Model
# ============================================================

class NDCCD(nn.Module):

    def __init__(
        self,
        freeze=True,
        use_change_head=True
    ):

        super().__init__()

        self.freeze = freeze
        self.use_change_head = use_change_head

        self.backbone = SwinV2Backbone()

        channels = [128, 256, 512, 1024]

        self.heads = nn.ModuleList([
            NullHead(ch) for ch in channels
        ])

        self.classifier = nn.Conv2d(
            1,
            2,
            kernel_size=1,
            bias=True
        )

        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        with torch.no_grad():
            self.classifier.weight[1, 0, 0, 0] = 1.0

        if use_change_head:

            self.change_head = ChangeHead(
                in_channels=channels[-1],
                hidden=128
            )

        if freeze:

            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):

        super().train(mode)

        if self.freeze:

            for m in self.backbone.modules():

                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        return self

    def forward(
        self,
        a,
        b,
        return_backbone_feat=False
    ):

        with torch.set_grad_enabled(not self.freeze):

            features_a = self.backbone(a)
            features_b = self.backbone(b)

        z_list = []
        d_list = []
        mu_list = []
        sigma_list = []

        for fa, fb, head in zip(
            features_a,
            features_b,
            self.heads
        ):

            difference = torch.clamp(
                1.0 - F.cosine_similarity(
                    fa,
                    fb,
                    dim=1,
                    eps=1e-6
                ),
                0,
                2
            ) / 2.0

            difference = difference.unsqueeze(1)

            context = 0.5 * (fa + fb)

            mu, sigma = head(context)

            z = torch.clamp(
                (difference - mu) / (sigma + 1e-4),
                -8,
                8
            )

            z_list.append(z)
            d_list.append(difference)
            mu_list.append(mu)
            sigma_list.append(sigma)

        target_size = z_list[0].shape[-2:]

        z_aligned = [
            F.interpolate(
                z,
                target_size,
                mode="bilinear",
                align_corners=False
            )
            for z in z_list
        ]

        d_aligned = [
            F.interpolate(
                d,
                target_size,
                mode="bilinear",
                align_corners=False
            )
            for d in d_list
        ]

        mu_aligned = [
            F.interpolate(
                m,
                target_size,
                mode="bilinear",
                align_corners=False
            )
            for m in mu_list
        ]

        sigma_aligned = [
            F.interpolate(
                s,
                target_size,
                mode="bilinear",
                align_corners=False
            )
            for s in sigma_list
        ]

        fused = torch.mean(
            torch.cat(z_aligned, dim=1),
            dim=1,
            keepdim=True
        )

        class_logits = self.classifier(fused)

        output = {
            "logits": class_logits,
            "score": fused,
            "d_list": d_aligned,
            "mu_list": mu_aligned,
            "sigma_list": sigma_aligned
        }

        if self.use_change_head:

            feature_difference = torch.abs(
                features_a[-1] - features_b[-1]
            )

            change_logit = self.change_head(
                feature_difference
            )

            change_logit = F.interpolate(
                change_logit,
                target_size,
                mode="bilinear",
                align_corners=False
            )

            output["change_logit"] = change_logit

        if return_backbone_feat:

            output["feat_a_last"] = features_a[-1]
            output["feat_b_last"] = features_b[-1]

        return output


# ============================================================
# 7. Loss Functions
# ============================================================

@torch.no_grad()
def stable_mask(diff):

    mask = torch.zeros_like(diff)

    for i in range(diff.shape[0]):

        thr = torch.quantile(
            diff[i].flatten(),
            0.65
        )

        mask[i] = (
            diff[i] <= thr
        ).float()

    return mask


def null_loss(d_list, mu_list, sigma_list):

    losses = []

    for difference, mu, sigma in zip(
        d_list,
        mu_list,
        sigma_list
    ):

        mask = stable_mask(
            difference.detach()
        )

        nll = (
            difference.sub(mu).pow(2)
            / (2 * sigma.pow(2) + 1e-4)
            + torch.log(sigma + 1e-4)
        )

        losses.append(
            (nll * mask).sum()
            / (mask.sum() + 1e-4)
        )

    return torch.stack(losses).mean()


def pseudo_loss(logits, target, valid):

    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError(
            f"Expected two-class logits [B,2,H,W], "
            f"got {tuple(logits.shape)}"
        )

    target_index = target.squeeze(1).long()

    per_pixel = F.cross_entropy(
        logits,
        target_index,
        reduction="none"
    ).unsqueeze(1)

    return (
        (per_pixel * valid).sum()
        / (valid.sum() + 1e-4)
    )


def change_ce_loss(
    change_logit,
    teacher_logits,
    valid,
    target
):

    if teacher_logits.shape[-2:] != change_logit.shape[-2:]:

        teacher_logits = F.interpolate(
            teacher_logits,
            change_logit.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    teacher_prob = torch.softmax(
        teacher_logits,
        dim=1
    )[:, 1:2]

    if teacher_prob.shape[-2:] != change_logit.shape[-2:]:

        teacher_prob = F.interpolate(
            teacher_prob,
            change_logit.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    hard = target
    soft = teacher_prob

    mixed = valid * soft + (1.0 - valid) * hard

    return F.binary_cross_entropy_with_logits(
        change_logit,
        mixed.detach()
    )


def anchor_loss(logits, rgb_diff):

    B = rgb_diff.shape[0]

    anchor_neg = torch.zeros_like(rgb_diff)
    anchor_pos = torch.zeros_like(rgb_diff)

    for i in range(B):

        flat = rgb_diff[i].flatten()

        neg_thr = torch.quantile(
            flat,
            ANCHOR_NEG_Q
        )

        pos_thr = torch.quantile(
            flat,
            ANCHOR_POS_Q
        )

        anchor_neg[i] = (
            rgb_diff[i] < neg_thr
        ).float()

        anchor_pos[i] = (
            rgb_diff[i] > pos_thr
        ).float()

    prob = torch.softmax(
        logits,
        dim=1
    )[:, 1:2]

    if prob.shape[-2:] != rgb_diff.shape[-2:]:

        prob = F.interpolate(
            prob,
            rgb_diff.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    return (
        (prob * anchor_neg).mean()
        + ((1 - prob) * anchor_pos).mean()
    )


# ============================================================
# 8. EMA Teacher Pseudo-label Generation
# ============================================================

@torch.no_grad()
def build_pseudo_from_output(
    teacher_out,
    ia,
    ib,
    feat_a_last=None,
    feat_b_last=None
):

    B, _, H, W = ia.shape

    teacher_logits = teacher_out["logits"]

    if teacher_logits.shape[-2:] != (H, W):

        teacher_logits = F.interpolate(
            teacher_logits,
            (H, W),
            mode="bilinear",
            align_corners=False
        )

    target = torch.softmax(
        teacher_logits,
        dim=1
    )[:, 1:2]

    # RGB gate
    rgb_diff = torch.sqrt(
        ((ia - ib) ** 2).sum(
            1,
            keepdim=True
        ) + 1e-8
    )

    high_mask = torch.zeros_like(rgb_diff)
    low_mask = torch.zeros_like(rgb_diff)

    for i in range(B):

        flat = rgb_diff[i].flatten()

        high_mask[i] = (
            rgb_diff[i] > torch.quantile(
                flat,
                0.85
            )
        ).float()

        low_mask[i] = (
            rgb_diff[i] < torch.quantile(
                flat,
                0.70
            )
        ).float()

    # Semantic gate
    sem_ok = True

    if (
        feat_a_last is not None
        and feat_b_last is not None
    ):

        sem_diff = 1 - F.cosine_similarity(
            feat_a_last,
            feat_b_last,
            dim=1,
            eps=1e-6
        )

        sem_diff = (
            sem_diff.unsqueeze(1) / 2.0
        ).clamp(0, 1)

        sem_diff = F.interpolate(
            sem_diff,
            (H, W),
            mode="bilinear",
            align_corners=False
        )

        sem_high = torch.zeros_like(sem_diff)
        sem_low = torch.zeros_like(sem_diff)

        for i in range(B):

            flat = sem_diff[i].flatten()

            sem_high[i] = (
                sem_diff[i] > torch.quantile(
                    flat,
                    SEM_POS_Q
                )
            ).float()

            sem_low[i] = (
                sem_diff[i] < torch.quantile(
                    flat,
                    SEM_NEG_Q
                )
            ).float()

    else:
        sem_ok = False

    # Continuous confidence
    conf_pos = torch.clamp(
        (target - PSEUDO_POS_THR)
        / max(1 - PSEUDO_POS_THR, 1e-6),
        0,
        1
    )

    conf_neg = torch.clamp(
        (PSEUDO_NEG_THR - target)
        / max(PSEUDO_NEG_THR, 1e-6),
        0,
        1
    )

    positive = conf_pos * (1.0 - low_mask)
    negative = conf_neg * (1.0 - high_mask)

    if sem_ok:

        positive = positive * sem_high
        negative = negative * sem_low

    valid = torch.clamp(
        positive + negative,
        0,
        1
    )

    target_bin = (
        target > PSEUDO_POS_THR
    ).float()

    return target_bin, valid, teacher_logits


# ============================================================
# 9. EMA
# ============================================================

def update_ema(teacher, student, decay=0.99):

    with torch.no_grad():

        for t, s in zip(
            teacher.parameters(),
            student.parameters()
        ):

            t.data.mul_(decay).add_(
                s.data,
                alpha=1 - decay
            )

        for tb, sb in zip(
            teacher.buffers(),
            student.buffers()
        ):

            tb.copy_(sb)


# ============================================================
# 10. Training
# ============================================================

def train_epoch(
    student,
    teacher,
    loader,
    optimizer,
    epoch
):

    student.train()
    teacher.eval()

    pseudo_on = True
    change_ce_on = USE_CHANGE_HEAD

    total = {
        "loss": 0.0,
        "null": 0.0,
        "pseudo": 0.0,
        "ce": 0.0,
        "anchor": 0.0
    }

    pseudo_count = 0

    for batch in tqdm(
        loader,
        desc=f"Epoch {epoch}"
    ):

        ia = batch["img1"].to(DEVICE)
        ib = batch["img2"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        # Teacher forward
        teacher_out = teacher(
            ia,
            ib,
            return_backbone_feat=True
        )

        # Student forward
        output = student(ia, ib)

        loss_null = null_loss(
            output["d_list"],
            output["mu_list"],
            output["sigma_list"]
        )

        loss = loss_null

        target = None
        valid = None
        teacher_logits = None

        if pseudo_on or change_ce_on:

            target, valid, teacher_logits = (
                build_pseudo_from_output(
                    teacher_out,
                    ia,
                    ib,
                    feat_a_last=teacher_out.get(
                        "feat_a_last"
                    ),
                    feat_b_last=teacher_out.get(
                        "feat_b_last"
                    )
                )
            )

            target = F.interpolate(
                target,
                output["logits"].shape[-2:],
                mode="nearest"
            )

            valid = F.interpolate(
                valid,
                output["logits"].shape[-2:],
                mode="nearest"
            )

        # Change CE loss
        if (
            change_ce_on
            and "change_logit" in output
            and valid is not None
        ):

            loss_ce = change_ce_loss(
                output["change_logit"],
                teacher_logits,
                valid,
                target
            )

            loss = loss + CHANGE_CE_WEIGHT * loss_ce

            total["ce"] += loss_ce.item()

        # Pseudo loss
        if (
            pseudo_on
            and valid is not None
            and valid.mean().item() > PSEUDO_VALID_MIN
        ):

            loss_pseudo = pseudo_loss(
                output["logits"],
                target,
                valid
            )

            loss = loss + LAMBDA_PSEUDO * loss_pseudo

            total["pseudo"] += loss_pseudo.item()

            pseudo_count += 1

        # RGB anchor loss
        rgb_diff = torch.sqrt(
            ((ia - ib) ** 2).sum(
                1,
                keepdim=True
            ) + 1e-8
        )

        loss_anchor = anchor_loss(
            output["logits"],
            rgb_diff
        )

        loss = loss + LAMBDA_ANCHOR * loss_anchor

        total["anchor"] += loss_anchor.item()

        # Optimization
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            GRAD_CLIP
        )

        optimizer.step()

        update_ema(
            teacher,
            student,
            EMA_DECAY
        )

        total["loss"] += loss.item()
        total["null"] += loss_null.item()

    nb = max(1, len(loader))

    return {
        "loss": total["loss"] / nb,
        "null": total["null"] / nb,
        "pseudo": (
            total["pseudo"] / max(1, pseudo_count)
        ),
        "ce": total["ce"] / nb,
        "anchor": total["anchor"] / nb
    }


# ============================================================
# 11. Evaluation Metrics
# ============================================================

class ChangeEvaluatorBinary:

    def __init__(self):
        self.reset()

    def reset(self):

        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

        self.num_images = 0

    def add_batch(self, pred, gt):

        if torch.is_tensor(pred):
            pred = pred.detach().cpu().numpy()

        if torch.is_tensor(gt):
            gt = gt.detach().cpu().numpy()

        pred = np.asarray(pred)
        gt = np.asarray(gt)

        if pred.shape != gt.shape:
            raise ValueError(
                f"Prediction/GT shape mismatch: "
                f"{pred.shape} vs {gt.shape}"
            )

        pred = pred.astype(np.uint8) > 0
        gt = gt.astype(np.uint8) > 0

        self.tp += int(
            np.logical_and(pred, gt).sum()
        )

        self.tn += int(
            np.logical_and(~pred, ~gt).sum()
        )

        self.fp += int(
            np.logical_and(pred, ~gt).sum()
        )

        self.fn += int(
            np.logical_and(~pred, gt).sum()
        )

        self.num_images += (
            int(pred.shape[0])
            if pred.ndim >= 3
            else 1
        )

    def __call__(self):

        eps = 1e-8

        precision = self.tp / (
            self.tp + self.fp + eps
        )

        recall = self.tp / (
            self.tp + self.fn + eps
        )

        f1 = 2.0 * self.tp / (
            2.0 * self.tp + self.fp + self.fn + eps
        )

        iou_change = self.tp / (
            self.tp + self.fp + self.fn + eps
        )

        iou_unchanged = self.tn / (
            self.tn + self.fn + self.fp + eps
        )

        miou = 0.5 * (
            iou_change + iou_unchanged
        )

        oa = (
            self.tp + self.tn
        ) / (
            self.tp + self.tn
            + self.fp + self.fn + eps
        )

        return {
            "F1": float(f1),
            "IoU": float(iou_change),
            "mIoU": float(miou),
            "Precision": float(precision),
            "Recall": float(recall),
            "OA": float(oa),
            "TP": int(self.tp),
            "TN": int(self.tn),
            "FP": int(self.fp),
            "FN": int(self.fn),
            "Predicted_change_pixels": int(
                self.tp + self.fp
            ),
            "GT_change_pixels": int(
                self.tp + self.fn
            ),
            "Num_images": int(self.num_images)
        }


def calc_metrics(pred, gt):

    ev = ChangeEvaluatorBinary()
    ev.add_batch(pred, gt)

    return ev()


def format_metrics(metrics):

    keys = [
        "F1",
        "IoU",
        "mIoU",
        "Precision",
        "Recall",
        "OA"
    ]

    return ", ".join([
        f"{k}: {100 * metrics[k]:.2f}"
        for k in keys
    ])


# ============================================================
# 12. Label Loading
# ============================================================

def find_label(label_dir, name):

    if label_dir is None:
        return None

    extensions = [
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff"
    ]

    for ext in extensions:

        path = os.path.join(
            label_dir,
            name + ext
        )

        if os.path.exists(path):
            return path

    parent = os.path.dirname(
        label_dir.rstrip(os.sep)
    )

    label1_dir = os.path.join(
        parent,
        "label1"
    )

    label2_dir = os.path.join(
        parent,
        "label2"
    )

    for ext in extensions:

        p1 = os.path.join(
            label1_dir,
            name + ext
        )

        p2 = os.path.join(
            label2_dir,
            name + ext
        )

        if os.path.exists(p1) and os.path.exists(p2):
            return "PAIR::" + p1 + "||" + p2

    return None


def read_label(path):

    if path.startswith("PAIR::"):

        p1, p2 = path[
            len("PAIR::"):
        ].split("||", 1)

        a = np.asarray(
            Image.open(p1).convert("L")
        )

        b = np.asarray(
            Image.open(p2).convert("L")
        )

        if a.shape != b.shape:
            raise ValueError(
                f"Label size mismatch: "
                f"{p1} {a.shape}, {p2} {b.shape}"
            )

        return (a != b).astype(np.uint8)

    array = np.asarray(
        Image.open(path)
    )

    if array.ndim == 3:
        array = array[..., 0]

    return (array > 0).astype(np.uint8)


# ============================================================
# 13. DenseCRF Functions
# ============================================================

def prepare_crf_guidance(image_tensor):

    """Convert one raw RGB tensor [3,H,W] in [0,1] to uint8 [H,W,3]."""

    if image_tensor.ndim != 3 or image_tensor.shape[0] != 3:
        raise ValueError(
            "CRF guidance image must have shape [3,H,W], "
            f"got {tuple(image_tensor.shape)}"
        )

    image = (
        image_tensor.detach()
        .float()
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )

    image = np.rint(image * 255.0).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def dense_crf(
    image1_tensor,
    image2_tensor,
    output_logits,
    max_iter=CRF_MAX_ITER
):

    """Dual-temporal DenseCRF for one image.

    Args:
        image1_tensor/image2_tensor: raw RGB [3,H,W], values in [0,1].
        output_logits: two-class model logits [2,h,w].
    Returns:
        CRF posterior probabilities [2,H,W].
    """

    if not USE_CRF_REFINEMENT:
        raise RuntimeError(
            "DenseCRF was called while USE_CRF_REFINEMENT=False."
        )

    if output_logits.ndim != 3 or output_logits.shape[0] != 2:
        raise ValueError(
            "CRF expects logits [2,H,W], "
            f"got {tuple(output_logits.shape)}"
        )

    image1 = prepare_crf_guidance(image1_tensor)
    image2 = prepare_crf_guidance(image2_tensor)

    H, W = image1.shape[:2]
    if image2.shape[:2] != (H, W):
        raise ValueError("Temporal image spatial dimensions do not match.")

    logits = F.interpolate(
        output_logits.detach().float().unsqueeze(0),
        size=(H, W),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    probabilities = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float32)
    probabilities = np.ascontiguousarray(
        np.clip(probabilities, 1e-6, 1.0)
    )

    n_classes, prob_h, prob_w = probabilities.shape
    if n_classes != 2 or (prob_h, prob_w) != (H, W):
        raise RuntimeError("DenseCRF probability dimensions/classes are invalid.")

    unary = unary_from_softmax(probabilities)
    unary = np.ascontiguousarray(unary.astype(np.float32))

    crf = dcrf.DenseCRF2D(W, H, n_classes)
    crf.setUnaryEnergy(unary)

    # 1) Local spatial consistency.
    crf.addPairwiseGaussian(
        sxy=CRF_POS_XY_STD,
        compat=CRF_POS_W
    )

    # 2) Bilateral consistency guided by the first acquisition.
    crf.addPairwiseBilateral(
        sxy=CRF_BI_XY_STD,
        srgb=CRF_BI_RGB_STD,
        rgbim=image1,
        compat=CRF_TEMPORAL1_W
    )

    # 3) Bilateral consistency guided by the second acquisition.
    crf.addPairwiseBilateral(
        sxy=CRF_BI_XY_STD,
        srgb=CRF_BI_RGB_STD,
        rgbim=image2,
        compat=CRF_TEMPORAL2_W
    )

    # 4) Optional change-difference guidance.
    if CRF_GUIDANCE_MODE == "dual_diff":
        diff_image = np.abs(
            image1.astype(np.int16) - image2.astype(np.int16)
        ).clip(0, 255).astype(np.uint8)
        diff_image = np.ascontiguousarray(diff_image)

        crf.addPairwiseBilateral(
            sxy=CRF_DIFF_XY_STD,
            srgb=CRF_DIFF_RGB_STD,
            rgbim=diff_image,
            compat=CRF_DIFF_W
        )
    elif CRF_GUIDANCE_MODE != "dual":
        raise ValueError(
            "CRF_GUIDANCE_MODE must be 'dual' or 'dual_diff', "
            f"got {CRF_GUIDANCE_MODE!r}"
        )

    Q = crf.inference(int(max_iter))
    Q = np.asarray(Q, dtype=np.float32).reshape(n_classes, H, W)
    return Q


def batched_crf(
    image1_tensor,
    image2_tensor,
    logits_tensor,
    max_iter=CRF_MAX_ITER
):

    """Batch wrapper. Inputs [B,3,H,W], [B,3,H,W], [B,2,h,w]."""

    if image1_tensor.ndim != 4 or image2_tensor.ndim != 4:
        raise ValueError("Expected temporal images [B,3,H,W].")
    if logits_tensor.ndim != 4:
        raise ValueError("Expected logits [B,2,H,W].")
    if image1_tensor.shape[0] != image2_tensor.shape[0] or \
            image1_tensor.shape[0] != logits_tensor.shape[0]:
        raise ValueError("Temporal image/logit batch size mismatch.")
    if image1_tensor.shape[1] != 3 or image2_tensor.shape[1] != 3:
        raise ValueError("CRF guidance images must have three RGB channels.")
    if logits_tensor.shape[1] != 2:
        raise ValueError("DenseCRF requires two-class logits.")

    outputs = []
    for i in range(image1_tensor.shape[0]):
        q = dense_crf(
            image1_tensor[i],
            image2_tensor[i],
            logits_tensor[i],
            max_iter=max_iter
        )
        outputs.append(torch.from_numpy(q))

    probabilities = torch.stack(outputs, dim=0).to(
        device=logits_tensor.device,
        dtype=torch.float32
    )

    # Optional conservative fusion with the original model posterior.
    alpha = float(CRF_FUSION_ALPHA)
    if alpha > 0:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("CRF_FUSION_ALPHA must be in [0,1].")
        model_prob = torch.softmax(logits_tensor.float(), dim=1)
        if model_prob.shape[-2:] != probabilities.shape[-2:]:
            model_prob = F.interpolate(
                model_prob,
                probabilities.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
        probabilities = (
            (1.0 - alpha) * model_prob + alpha * probabilities
        )
        probabilities = probabilities / probabilities.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

    return probabilities


def refine_map(
    image1_tensor,
    image2_tensor,
    output_logits,
    max_iter=CRF_MAX_ITER
):

    """Return CRF-refined hard predictions [B,H,W]."""

    refined_probabilities = batched_crf(
        image1_tensor,
        image2_tensor,
        output_logits,
        max_iter=max_iter
    )
    return refined_probabilities.argmax(dim=1)


# ============================================================
# 14. Multi-scale TTA Prediction - RAW LOGITS
# ============================================================

@torch.no_grad()
def predict(
    model,
    path_a,
    path_b,
    return_rgb=False,
    use_tta=None
):

    model.eval()

    if use_tta is None:
        use_tta = USE_TTA

    a = read_rgb(path_a)
    b = read_rgb(path_b)

    original_h, original_w = a.shape[:2]

    a_pad, b_pad = crop_pair(
        a,
        b,
        0,
        False
    )

    scales = (
        MULTISCALE_LIST
        if USE_MULTISCALE_TTA
        else (1.0,)
    )

    all_logits = []
    all_change_scores = []

    for scale in scales:

        if abs(scale - 1.0) > 1e-6:

            new_h = max(
                32,
                int(a_pad.shape[0] * scale) // 32 * 32
            )

            new_w = max(
                32,
                int(a_pad.shape[1] * scale) // 32 * 32
            )

            a_scale = np.asarray(
                Image.fromarray(
                    (a_pad * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                ),
                dtype=np.float32
            ) / 255.0

            b_scale = np.asarray(
                Image.fromarray(
                    (b_pad * 255).astype(np.uint8)
                ).resize(
                    (new_w, new_h),
                    Image.BILINEAR
                ),
                dtype=np.float32
            ) / 255.0

        else:

            a_scale = a_pad
            b_scale = b_pad

        tensor_a = to_tensor(
            a_scale
        ).unsqueeze(0).to(DEVICE)

        tensor_b = to_tensor(
            b_scale
        ).unsqueeze(0).to(DEVICE)

        variants = [(False, False)]

        if use_tta:

            variants += [
                (True, False),
                (False, True),
                (True, True)
            ]

        logits_list = []
        change_scores = []

        for hf, vf in variants:

            xa = tensor_a
            xb = tensor_b

            if hf:

                xa = torch.flip(
                    xa,
                    [3]
                )

                xb = torch.flip(
                    xb,
                    [3]
                )

            if vf:

                xa = torch.flip(
                    xa,
                    [2]
                )

                xb = torch.flip(
                    xb,
                    [2]
                )

            output = model(xa, xb)

            logits = output["logits"]

            if logits.ndim != 4 or logits.shape[1] != 2:
                raise RuntimeError(
                    "Model must output two-class logits "
                    "[B,2,H,W]."
                )

            logits = F.interpolate(
                logits,
                a_scale.shape[:2],
                mode="bilinear",
                align_corners=False
            )

            if hf:
                logits = torch.flip(logits, [3])

            if vf:
                logits = torch.flip(logits, [2])

            logits_list.append(logits)

            if "change_logit" in output:

                cs = F.interpolate(
                    output["change_logit"],
                    a_scale.shape[:2],
                    mode="bilinear",
                    align_corners=False
                )

                if hf:
                    cs = torch.flip(cs, [3])

                if vf:
                    cs = torch.flip(cs, [2])

                change_scores.append(cs)

        scale_logits = torch.stack(
            logits_list,
            dim=0
        ).mean(dim=0)

        if scale_logits.shape[-2:] != a_pad.shape[:2]:

            scale_logits = F.interpolate(
                scale_logits,
                a_pad.shape[:2],
                mode="bilinear",
                align_corners=False
            )

        all_logits.append(
            scale_logits[0].cpu().numpy()
        )

        if change_scores:

            sc = torch.stack(
                change_scores,
                dim=0
            ).mean(dim=0)

            if sc.shape[-2:] != a_pad.shape[:2]:

                sc = F.interpolate(
                    sc,
                    a_pad.shape[:2],
                    mode="bilinear",
                    align_corners=False
                )

            all_change_scores.append(
                sc[0, 0].cpu().numpy()
            )

    # Average multi-scale logits.
    logits_np = np.mean(
        np.stack(all_logits, axis=0),
        axis=0
    )

    logits_np = logits_np[
        :,
        :original_h,
        :original_w
    ].astype(np.float32)

    change_logit_np = None

    if all_change_scores:

        change_logit_np = np.mean(
            np.stack(all_change_scores, axis=0),
            axis=0
        )

        change_logit_np = change_logit_np[
            :original_h,
            :original_w
        ].astype(np.float32)

    if return_rgb:

        return (
            logits_np,
            a[:original_h, :original_w],
            b[:original_h, :original_w],
            change_logit_np
        )

    return logits_np, change_logit_np


# ============================================================
# 15. Validation: RAW + CRF
# ============================================================

def evaluate(
    model,
    pairs,
    label_dir,
    desc="Validation",
    use_tta=None,
    evaluate_crf=True
):

    model.eval()

    if use_tta is None:
        use_tta = USE_TTA_VAL

    raw_evaluator = ChangeEvaluatorBinary()
    crf_evaluator = ChangeEvaluatorBinary()

    image_count = 0

    raw_pred_pixels = 0
    crf_pred_pixels = 0
    gt_pixels = 0
    total_pixels = 0

    run_crf = (
        USE_CRF_REFINEMENT
        and evaluate_crf
    )

    for path_a, path_b, name in tqdm(
        pairs,
        desc=desc
    ):

        label_path = find_label(
            label_dir,
            name
        )

        if label_path is None:
            continue

        (
            model_logits_np,
            rgb_a,
            rgb_b,
            _
        ) = predict(
            model,
            path_a,
            path_b,
            return_rgb=True,
            use_tta=use_tta
        )

        gt = read_label(label_path)

        if gt.shape != model_logits_np.shape[-2:]:

            gt = (
                np.asarray(
                    Image.fromarray(
                        (gt * 255).astype(np.uint8)
                    ).resize(
                        (
                            model_logits_np.shape[2],
                            model_logits_np.shape[1]
                        ),
                        Image.NEAREST
                    )
                ) > 0
            ).astype(np.uint8)

        # TTA logits at original image resolution.
        cd_logit = torch.as_tensor(
            model_logits_np,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        raw_pred = (
            cd_logit.argmax(dim=1)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        p_change = (
            torch.softmax(
                cd_logit,
                dim=1
            )[0, 1]
            .detach()
            .cpu()
            .numpy()
        )

        if image_count == 0:

            print(
                f"\n[Validation diagnostic] {name}: "
                f"logits min/max="
                f"{model_logits_np.min():.4f}/"
                f"{model_logits_np.max():.4f}; "
                f"P(change) min/max/mean="
                f"{p_change.min():.4f}/"
                f"{p_change.max():.4f}/"
                f"{p_change.mean():.4f}; "
                f"Raw argmax ratio={raw_pred.mean():.4f}; "
                f"GT ratio={gt.mean():.4f}"
            )

        raw_evaluator.add_batch(
            raw_pred[None, ...],
            gt[None, ...]
        )

        raw_pred_pixels += int(raw_pred.sum())
        gt_pixels += int(gt.sum())
        total_pixels += int(gt.size)

        # ----------------------------------------------------
        # CRF refinement
        # ----------------------------------------------------

        if run_crf:

            # V17.0 inputs are raw RGB [0,1].
            # Use abs(img1-img2) as CRF guidance image.
            img1_tensor = to_tensor(
                rgb_a
            ).unsqueeze(0)

            img2_tensor = to_tensor(
                rgb_b
            ).unsqueeze(0)

            img1_tensor = img1_tensor.to(DEVICE)
            img2_tensor = img2_tensor.to(DEVICE)

            refined_pred = refine_map(
                img1_tensor,
                img2_tensor,
                cd_logit,
                max_iter=CRF_MAX_ITER
            )[0].detach().cpu().numpy().astype(np.uint8)

            crf_evaluator.add_batch(
                refined_pred[None, ...],
                gt[None, ...]
            )

            crf_pred_pixels += int(
                refined_pred.sum()
            )

        image_count += 1

    if image_count == 0:
        return {"has_label": False}

    raw_metrics = raw_evaluator()

    raw_metrics.update({
        "Raw_predicted_change_ratio": (
            raw_pred_pixels / max(total_pixels, 1)
        ),
        "GT_change_ratio": (
            gt_pixels / max(total_pixels, 1)
        )
    })

    result = {
        "has_label": True,
        "count": image_count,
        "raw": raw_metrics
    }

    if run_crf:

        crf_metrics = crf_evaluator()

        crf_metrics.update({
            "CRF_predicted_change_ratio": (
                crf_pred_pixels / max(total_pixels, 1)
            ),
            "GT_change_ratio": (
                gt_pixels / max(total_pixels, 1)
            )
        })

        result["crf"] = crf_metrics

    return result


# ============================================================
# 16. Final Test: RAW + CRF
# ============================================================

def test(
    model,
    dir_a,
    dir_b,
    label_dir,
    output_dir
):
    """Export only hard prediction maps and two global accuracy TXT files.

    Output structure:
        output_dir/
          raw_pred/                  RAW binary prediction PNGs
          test_accuracy_raw.txt     RAW global pixel-level metrics
          crf_refined_pred/          CRF binary prediction PNGs
          test_accuracy_crf.txt     CRF global pixel-level metrics

    No probability maps, logits, NPY files, per-image CSVs, or other
    intermediate test products are exported.
    """

    os.makedirs(output_dir, exist_ok=True)

    raw_output_dir = os.path.join(output_dir, "raw_pred")
    os.makedirs(raw_output_dir, exist_ok=True)

    crf_output_dir = os.path.join(output_dir, "crf_refined_pred")
    if USE_CRF_REFINEMENT:
        os.makedirs(crf_output_dir, exist_ok=True)

    pairs = collect_pairs(dir_a, dir_b)
    raw_evaluator = ChangeEvaluatorBinary()
    crf_evaluator = ChangeEvaluatorBinary()

    raw_pred_pixels = 0
    crf_pred_pixels = 0
    gt_pixels = 0
    total_pixels = 0
    labeled_images = 0

    for path_a, path_b, name in tqdm(pairs, desc="Final Test (RAW + CRF)"):
        model_logits_np, rgb_a, rgb_b, _ = predict(
            model,
            path_a,
            path_b,
            return_rgb=True,
            use_tta=USE_TTA
        )

        cd_logit = torch.as_tensor(
            model_logits_np,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        # ------------------------- RAW prediction -------------------------
        raw_pred = (
            cd_logit.argmax(dim=1)[0]
            .detach().cpu().numpy().astype(np.uint8)
        )

        Image.fromarray(raw_pred * 255).save(
            os.path.join(raw_output_dir, name + ".png")
        )

        # ------------------------- CRF prediction -------------------------
        refined_pred = None
        if USE_CRF_REFINEMENT:
            img1_tensor = to_tensor(rgb_a).unsqueeze(0).to(DEVICE)
            img2_tensor = to_tensor(rgb_b).unsqueeze(0).to(DEVICE)

            refined_prob_tensor = batched_crf(
                img1_tensor,
                img2_tensor,
                cd_logit,
                max_iter=CRF_MAX_ITER
            )

            refined_pred = (
                refined_prob_tensor.argmax(dim=1)[0]
                .detach().cpu().numpy().astype(np.uint8)
            )

            Image.fromarray(refined_pred * 255).save(
                os.path.join(crf_output_dir, name + ".png")
            )

        # ------------------------- Test evaluation ------------------------
        label_path = find_label(label_dir, name)
        if label_path is None:
            continue

        gt = read_label(label_path)
        if gt.shape != raw_pred.shape:
            gt = (
                np.asarray(
                    Image.fromarray((gt * 255).astype(np.uint8)).resize(
                        (raw_pred.shape[1], raw_pred.shape[0]),
                        Image.NEAREST
                    )
                ) > 0
            ).astype(np.uint8)

        raw_evaluator.add_batch(raw_pred[None, ...], gt[None, ...])
        raw_pred_pixels += int(raw_pred.sum())
        gt_pixels += int(gt.sum())
        total_pixels += int(gt.size)

        if USE_CRF_REFINEMENT:
            crf_evaluator.add_batch(refined_pred[None, ...], gt[None, ...])
            crf_pred_pixels += int(refined_pred.sum())

        labeled_images += 1

    # ------------------------- RAW accuracy TXT --------------------------
    raw_accuracy_path = os.path.join(output_dir, "test_accuracy_raw.txt")
    if labeled_images > 0:
        raw_metrics = raw_evaluator()
        raw_metrics["Predicted_change_ratio"] = (
            raw_pred_pixels / max(total_pixels, 1)
        )
        raw_metrics["GT_change_ratio"] = (
            gt_pixels / max(total_pixels, 1)
        )

        with open(raw_accuracy_path, "w", encoding="utf-8") as f:
            f.write("RAW TEST ACCURACY\n")
            f.write("=" * 60 + "\n")
            f.write("Evaluation: global pixel-level accumulated confusion matrix\n")
            f.write("Prediction: multi-scale TTA logits + argmax(dim=1)\n")
            f.write("Post-processing: none\n")
            f.write(f"Number_of_labeled_images: {labeled_images}\n")
            f.write(f"Total_pixels: {total_pixels}\n\n")
            for key, value in raw_metrics.items():
                if key in ("F1", "IoU", "mIoU", "Precision", "Recall", "OA"):
                    f.write(f"{key}: {value:.6f} ({value * 100:.2f}%)\n")
                else:
                    f.write(f"{key}: {value}\n")

        print("\n========== FINAL RAW TEST RESULTS ==========")
        print(format_metrics(raw_metrics))
        print(f"RAW accuracy saved: {raw_accuracy_path}")
    else:
        with open(raw_accuracy_path, "w", encoding="utf-8") as f:
            f.write("RAW TEST ACCURACY\n")
            f.write("No test labels were found; prediction maps were exported, but accuracy could not be calculated.\n")
        print("[Test] No test labels found; RAW predictions exported without accuracy evaluation.")

    # ------------------------- CRF accuracy TXT --------------------------
    if USE_CRF_REFINEMENT:
        crf_accuracy_path = os.path.join(output_dir, "test_accuracy_crf.txt")
        if labeled_images > 0:
            crf_metrics = crf_evaluator()
            crf_metrics["Predicted_change_ratio"] = (
                crf_pred_pixels / max(total_pixels, 1)
            )
            crf_metrics["GT_change_ratio"] = (
                gt_pixels / max(total_pixels, 1)
            )

            with open(crf_accuracy_path, "w", encoding="utf-8") as f:
                f.write("CRF-REFINED TEST ACCURACY\n")
                f.write("=" * 60 + "\n")
                f.write("Evaluation: global pixel-level accumulated confusion matrix\n")
                f.write("Initial prediction: multi-scale TTA two-class logits\n")
                f.write("Post-processing: DenseCRF\n")
                f.write(f"Number_of_labeled_images: {labeled_images}\n")
                f.write(f"Total_pixels: {total_pixels}\n\n")
                f.write("DENSECRF PARAMETERS\n")
                f.write(f"MAX_ITER: {CRF_MAX_ITER}\n")
                f.write(f"POS_W: {CRF_POS_W}\n")
                f.write(f"POS_XY_STD: {CRF_POS_XY_STD}\n")
                f.write(f"TEMPORAL1_W: {CRF_TEMPORAL1_W}\n")
                f.write(f"TEMPORAL2_W: {CRF_TEMPORAL2_W}\n")
                f.write(f"BI_XY_STD: {CRF_BI_XY_STD}\n")
                f.write(f"BI_RGB_STD: {CRF_BI_RGB_STD}\n")
                f.write(f"DIFF_W: {CRF_DIFF_W}\n")
                f.write(f"DIFF_XY_STD: {CRF_DIFF_XY_STD}\n")
                f.write(f"DIFF_RGB_STD: {CRF_DIFF_RGB_STD}\n")
                f.write(f"FUSION_ALPHA: {CRF_FUSION_ALPHA}\n")
                f.write(f"GUIDANCE_MODE: {CRF_GUIDANCE_MODE}\n\n")
                for key, value in crf_metrics.items():
                    if key in ("F1", "IoU", "mIoU", "Precision", "Recall", "OA"):
                        f.write(f"{key}: {value:.6f} ({value * 100:.2f}%)\n")
                    else:
                        f.write(f"{key}: {value}\n")

                f.write("\nRAW vs CRF\n")
                for key in ("F1", "IoU", "mIoU", "Precision", "Recall", "OA"):
                    delta = crf_metrics[key] - raw_metrics[key]
                    f.write(
                        f"{key}: RAW={raw_metrics[key]:.6f}, "
                        f"CRF={crf_metrics[key]:.6f}, "
                        f"Delta={delta:+.6f}\n"
                    )

            print("\n========== FINAL CRF TEST RESULTS ==========")
            print(format_metrics(crf_metrics))
            print(f"CRF accuracy saved: {crf_accuracy_path}")
        else:
            with open(crf_accuracy_path, "w", encoding="utf-8") as f:
                f.write("CRF-REFINED TEST ACCURACY\n")
                f.write("No test labels were found; prediction maps were exported, but accuracy could not be calculated.\n")
            print("[Test] No test labels found; CRF predictions exported without accuracy evaluation.")

    print("\n[Test] Export completed.")
    print(f"RAW prediction directory: {raw_output_dir}")
    if USE_CRF_REFINEMENT:
        print(f"CRF prediction directory: {crf_output_dir}")


# ============================================================
# 17. Main
# ============================================================

def main():

    seed_everything(SEED)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print(
        "\n========== NDC-CD V17.0 + DenseCRF =========="
    )

    print(f"Device: {DEVICE}")
    print(f"Backbone frozen: {FREEZE_BACKBONE}")
    print(f"ChangeHead: {USE_CHANGE_HEAD}")

    print(
        "Pseudo-label source: EMA Teacher only"
    )

    print(
        "RGB constraint: ENABLED"
    )

    print(
        "Semantic-consistency gate: ENABLED"
    )

    print(
        "Continuous-confidence pseudo: ENABLED"
    )

    print(
        "Shared teacher target for change_ce: ENABLED"
    )

    print(
        "RGB extreme-quantile anchor: ENABLED"
    )

    print(
        "Single teacher forward reuse: ENABLED"
    )

    print(
        "Pseudo loss: ENABLED FROM EPOCH 1"
    )

    print(
        "Change CE loss: ENABLED FROM EPOCH 1"
    )

    print(
        "Validation: FULL VALIDATION AFTER EVERY EPOCH"
    )

    print(
        f"Multi-scale TTA: {USE_MULTISCALE_TTA} "
        f"| Scales: {MULTISCALE_LIST}"
    )

    print(
        f"DenseCRF refinement: {USE_CRF_REFINEMENT}"
    )

    if USE_CRF_REFINEMENT:

        print(
            "DenseCRF parameters: "
            f"iter={CRF_MAX_ITER}, "
            f"POS_W={CRF_POS_W}, "
            f"POS_XY_STD={CRF_POS_XY_STD}, "
            f"TEMPORAL1_W={CRF_TEMPORAL1_W}, "
            f"TEMPORAL2_W={CRF_TEMPORAL2_W}, "
            f"BI_XY_STD={CRF_BI_XY_STD}, "
            f"BI_RGB_STD={CRF_BI_RGB_STD}, "
            f"DIFF_W={CRF_DIFF_W}, "
            f"FUSION_ALPHA={CRF_FUSION_ALPHA}"
        )

        print(
            f"CRF guidance: {CRF_GUIDANCE_MODE}"
        )

        print(
            "Checkpoint selection: RAW validation F1 only"
        )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print(
        "====================================================\n"
    )

    # --------------------------------------------------------
    # Training dataset
    # Training never reads ground-truth labels.
    # --------------------------------------------------------

    train_pairs = collect_pairs(
        TRAIN_A,
        TRAIN_B
    )

    train_dataset = PairDataset(
        train_pairs,
        IMAGE_SIZE,
        training=True,
        label_dir=None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=True,
        pin_memory=(DEVICE == "cuda")
    )

    if len(train_loader) == 0:

        raise RuntimeError(
            "Training DataLoader has zero batches. "
            "Check dataset size and BATCH_SIZE."
        )

    # --------------------------------------------------------
    # Validation dataset
    # --------------------------------------------------------

    val_pairs = collect_pairs(
        VAL_A,
        VAL_B
    )

    val_has_labels = any(
        find_label(VAL_LABEL, name) is not None
        for _, _, name in val_pairs
    )

    print(
        f"[Validation] image pairs: {len(val_pairs)}"
    )

    print(
        f"[Validation] labels available: {val_has_labels}"
    )

    if not val_has_labels:

        raise RuntimeError(
            "No validation labels found. "
            "Check VAL_LABEL and image filenames."
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    student = NDCCD(
        freeze=FREEZE_BACKBONE,
        use_change_head=USE_CHANGE_HEAD
    ).to(DEVICE)

    teacher = copy.deepcopy(
        student
    ).to(DEVICE)

    for p in teacher.parameters():
        p.requires_grad = False

    teacher.eval()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    trainable_parameters = [
        p for p in student.parameters()
        if p.requires_grad
    ]

    if len(trainable_parameters) == 0:

        raise RuntimeError(
            "No trainable parameters found."
        )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=LR * 0.05
    )

    best_raw_f1 = -1.0

    best_path = os.path.join(
        OUTPUT_DIR,
        "best_model.pth"
    )

    # ========================================================
    # Training loop
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        train_stats = train_epoch(
            student,
            teacher,
            train_loader,
            optimizer,
            epoch
        )

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch}/{EPOCHS}"
        )

        print(
            f"Loss: {train_stats['loss']:.4f} | "
            f"Null: {train_stats['null']:.4f} | "
            f"Pseudo: {train_stats['pseudo']:.4f} | "
            f"CE: {train_stats['ce']:.4f} | "
            f"Anchor: {train_stats['anchor']:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        # ----------------------------------------------------
        # Full validation after every epoch
        # ----------------------------------------------------

        val_result = evaluate(
            teacher,
            val_pairs,
            VAL_LABEL,
            desc=f"Validation E{epoch} (full)",
            use_tta=USE_TTA_VAL,
            evaluate_crf=EVAL_CRF_ON_VAL
        )

        if val_result.get("has_label", False):

            raw_val_metrics = val_result["raw"]

            print(
                f"\nValidation E{epoch} [FULL]"
            )

            print(
                f"Number of images: {val_result['count']}"
            )

            print(
                "[Validation - RAW]"
            )

            print(
                format_metrics(raw_val_metrics)
            )

            if "crf" in val_result:

                print(
                    "\n[Validation - CRF]"
                )

                print(
                    format_metrics(
                        val_result["crf"]
                    )
                )

                print(
                    "\n[Validation - RAW vs CRF]"
                )

                for key in [
                    "F1",
                    "IoU",
                    "mIoU",
                    "Precision",
                    "Recall",
                    "OA"
                ]:

                    raw_v = raw_val_metrics[key]
                    crf_v = val_result["crf"][key]

                    print(
                        f"{key}: "
                        f"Raw={raw_v * 100:.2f}, "
                        f"CRF={crf_v * 100:.2f}, "
                        f"Delta={(crf_v - raw_v) * 100:+.2f}"
                    )

            current_raw_f1 = float(
                raw_val_metrics["F1"]
            )

            print(
                "Validation Raw F1 "
                f"(checkpoint criterion): {current_raw_f1:.4f}"
            )

            # ------------------------------------------------
            # Save best checkpoint using RAW validation F1
            # ------------------------------------------------

            if current_raw_f1 > best_raw_f1:

                best_raw_f1 = current_raw_f1

                checkpoint = {
                    "student": student.state_dict(),
                    "teacher": teacher.state_dict(),
                    "epoch": int(epoch),
                    "score": float(current_raw_f1),
                    "raw_f1": float(current_raw_f1)
                }

                torch.save(
                    checkpoint,
                    best_path
                )

                print(
                    "\n" + "=" * 65
                )

                print(
                    "NEW BEST RAW VALIDATION CHECKPOINT"
                )

                print(
                    f"Epoch: {epoch} | "
                    f"Validation Raw F1: {best_raw_f1:.4f}"
                )

                print(
                    f"Saved to: {best_path}"
                )

                print(
                    "=" * 65
                )

    # ========================================================
    # Load best teacher checkpoint
    # ========================================================

    if not os.path.exists(best_path):

        raise FileNotFoundError(
            "Best RAW validation checkpoint was not created: "
            f"{best_path}"
        )

    checkpoint = torch.load(
        best_path,
        map_location=DEVICE
    )

    teacher.load_state_dict(
        checkpoint["teacher"]
    )

    teacher.eval()

    print(
        "\n" + "=" * 65
    )

    print(
        "LOADED BEST RAW VALIDATION CHECKPOINT"
    )

    print(
        f"Checkpoint: {best_path}"
    )

    print(
        f"Best epoch: {checkpoint['epoch']} | "
        f"Validation Raw F1: {checkpoint['raw_f1']:.4f}"
    )

    print(
        "=" * 65
    )

    # ========================================================
    # Final test
    # ========================================================

    print(
        "\n========== FINAL TEST: RAW + CRF =========="
    )

    test_output_dir = os.path.join(
        OUTPUT_DIR,
        "test_results"
    )

    test(
        teacher,
        TEST_A,
        TEST_B,
        TEST_LABEL,
        test_output_dir
    )

    print(
        "\nTraining, RAW/CRF validation, "
        "and RAW/CRF final testing completed."
    )


# ============================================================
# 18. Run
# ============================================================

if __name__ == "__main__":
    main()

