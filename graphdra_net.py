import os
import re
import json
import random
from collections import defaultdict
from typing import List, Dict, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
import scipy.ndimage as ndimage
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

import albumentations as A
from albumentations.pytorch import ToTensorV2

import dgl
from dgl.nn import GATConv
import torchvision.models as models
from timm import create_model

DATASET = 'K21'

BASE = r'C:\Users\CSE-AI-Lab\Desktop\12.03.25'
if DATASET == 'K21':
    POOL_IMAGES = [
        BASE + r'\K21_Main_Data\train_224_k21\train_images_224_k21',
        BASE + r'\K21_Main_Data\val_224_k21\val_images_224_k21',
    ]
    POOL_MASKS = [
        BASE + r'\K21_Main_Data\train_224_k21\train_masks_224_k21',
        BASE + r'\K21_Main_Data\val_224_k21\val_masks_224_k21',
    ]
else:
    POOL_IMAGES = [
        BASE + r'\K23_GREY_25\train_set_224\train_images',
        BASE + r'\K23_GREY_25\val_set_224\val_images',
    ]
    POOL_MASKS = [
        BASE + r'\K23_GREY_25\train_set_224\train_masks',
        BASE + r'\K23_GREY_25\val_set_224\val_masks',
    ]

NUM_FOLDS = 6
FOLDS_TO_RUN = [0, 1, 2, 3, 4, 5]
SEED = 42
BATCH_SIZE_TRAIN = 16
BATCH_SIZE_VAL = 16
NUM_EPOCHS = 30
ACCUM_STEPS = 2
LEARNING_RATE = 1e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-5
NUM_CLASSES = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OUT_DIR = f'results_{DATASET}'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')


def get_transforms():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def list_images(dirpath: str) -> List[str]:
    return sorted([n for n in os.listdir(dirpath) if n.lower().endswith(IMG_EXTS)])


def corresponding_mask_name(mask_dir: str, image_name: str) -> str:
    if "_image.jpg" in image_name:
        return image_name.replace("_image.jpg", "_mask.png")
    base = os.path.splitext(image_name)[0]
    cand1 = base + "_mask.png"
    cand2 = base + ".png"
    return cand1 if os.path.exists(os.path.join(mask_dir, cand1)) else cand2


def extract_case_id(filename: str) -> str:
    stem, _ = os.path.splitext(os.path.basename(filename))
    m = re.search(r'(case[_\-]?\d+)', stem, flags=re.IGNORECASE)
    if m:
        digits = re.findall(r'\d+', m.group(1))
        return f"case_{digits[0].zfill(5)}" if digits else m.group(1).lower()
    m2 = re.search(r'(\d+)', stem)
    if m2:
        return f"case_{m2.group(1).zfill(5)}"
    return stem.split('_')[0].lower()


def build_pool_index(img_dirs, msk_dirs):
    case_to_slices = defaultdict(list)
    case_presence = defaultdict(set)
    for img_dir, msk_dir in zip(img_dirs, msk_dirs):
        for n in list_images(img_dir):
            ipath = os.path.join(img_dir, n)
            mpath = os.path.join(msk_dir, corresponding_mask_name(msk_dir, n))
            if not os.path.exists(mpath):
                continue
            cid = extract_case_id(n)
            case_to_slices[cid].append((ipath, mpath))
            arr = np.array(Image.open(mpath))
            for c in (1, 2, 3):
                if (arr == c).any():
                    case_presence[cid].add(c)
    return case_to_slices, case_presence


def stratified_kfold(case_presence: Dict[str, set], k: int, seed: int = 42) -> List[List[str]]:
    rng = random.Random(seed)
    strata = defaultdict(list)
    for cid, pres in case_presence.items():
        if pres == {1, 2, 3}: label = 'full'
        elif pres == {1, 2}:  label = 'k_t'
        elif pres == {1, 3}:  label = 'k_c'
        elif pres == {1}:     label = 'k_only'
        else:                 label = 'other'
        strata[label].append(cid)
    for label in strata:
        rng.shuffle(strata[label])
    folds = [[] for _ in range(k)]
    for label, cases in strata.items():
        for i, cid in enumerate(cases):
            folds[i % k].append(cid)
    return folds


def collect_names_for_cases(cases, case_to_slices):
    dir_to_names = defaultdict(list)
    for cid in cases:
        for ipath, _ in case_to_slices[cid]:
            dir_to_names[os.path.dirname(ipath)].append(os.path.basename(ipath))
    for d in dir_to_names:
        dir_to_names[d] = sorted(list(set(dir_to_names[d])))
    return dir_to_names


def build_flat_entries(dir_to_names, masks_map):
    entries = []
    for img_dir, names in dir_to_names.items():
        if img_dir not in masks_map:
            raise RuntimeError(f"No matching mask dir for {img_dir}")
        for n in names:
            entries.append({"img_dir": img_dir, "msk_dir": masks_map[img_dir], "name": n})
    return entries


class FlatSegmentationDatasetCV(Dataset):
    def __init__(self, entries, transform=None):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        img_dir, msk_dir, name = e["img_dir"], e["msk_dir"], e["name"]
        image = np.array(Image.open(os.path.join(img_dir, name)).convert("RGB"))
        mask = np.array(Image.open(os.path.join(msk_dir, corresponding_mask_name(msk_dir, name))))
        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        return image, torch.as_tensor(mask, dtype=torch.long), name


class SwinTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin = create_model('swin_base_patch4_window7_224', pretrained=True, num_classes=0)

    def forward(self, x):
        return self.swin(x)


class VGGNet(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(pretrained=True)
        self.vgg_mid = nn.Sequential(*list(vgg.features[:23]))
        self.vgg_high = nn.Sequential(*list(vgg.features[23:]))

    def forward(self, x):
        mid = self.vgg_mid(x)
        high = self.vgg_high(mid)
        return high, mid


class ProgressiveFeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin_transformer = SwinTransformer()
        self.vgg = VGGNet()
        self.conv_high = nn.Sequential(nn.Conv2d(1536, 512, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.conv_mid = nn.Sequential(nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(nn.Conv2d(512 + 256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True))

    def forward(self, x):
        vgg_high, vgg_mid = self.vgg(x)
        swin = self.swin_transformer(x)

        f_mid = self.conv_mid(vgg_mid)
        f_mid = F.interpolate(f_mid, size=(14, 14), mode='bilinear', align_corners=False)

        swin = swin.view(swin.shape[0], -1, 1, 1)
        swin = F.interpolate(swin, size=(7, 7), mode='bilinear', align_corners=False)
        f_high = self.conv_high(torch.cat([swin, vgg_high], dim=1))

        mid_7 = F.interpolate(f_mid, size=(7, 7), mode='bilinear', align_corners=False)
        f_refined = self.refine(torch.cat([f_high, mid_7], dim=1))
        return f_refined, f_mid


def construct_multi_resolution_graphs(features_high, features_mid, k_high=8, k_mid=12):
    B = features_high.size(0)
    _, c_h, h_h, w_h = features_high.size()
    nodes_high = features_high.view(B, c_h, -1).permute(0, 2, 1)
    graphs_high = [dgl.knn_graph(nodes_high[i], k=k_high, algorithm='bruteforce-blas') for i in range(B)]

    _, c_m, h_m, w_m = features_mid.size()
    nodes_mid = features_mid.reshape(B, c_m, -1).permute(0, 2, 1)
    graphs_mid = [dgl.knn_graph(nodes_mid[i], k=k_mid, algorithm='bruteforce-blas') for i in range(B)]
    return graphs_high, nodes_high, graphs_mid, nodes_mid


class BatchedGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, num_heads=4, residual=True)
        self.gat2 = GATConv(hidden_dim * 4, out_dim, num_heads=1, residual=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, g, h):
        h = self.gat1(g, h).flatten(1)
        h = self.dropout(F.elu(h))
        h = self.gat2(g, h).flatten(1)
        return h


class HybridEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_fusion = ProgressiveFeatureFusion()

    def forward(self, x):
        return self.feature_fusion(x)


class MultiScaleDecoder(nn.Module):
    def __init__(self, in_channels_high, in_channels_mid, num_classes):
        super().__init__()
        self.high_reduce = nn.Sequential(nn.Conv2d(in_channels_high, 256, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.mid_reduce = nn.Sequential(nn.Conv2d(in_channels_mid, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.aspp1 = nn.Sequential(nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.aspp2 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=6, dilation=6), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.aspp3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=12, dilation=12), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.fusion = nn.Sequential(nn.Conv2d(512 + 128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.up28 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.up56 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.final = nn.Conv2d(256, num_classes, 1)

    def forward(self, high_features, mid_features):
        high = self.high_reduce(high_features)
        a1, a2, a3 = self.aspp1(high), self.aspp2(high), self.aspp3(high)
        gp = F.interpolate(self.global_pool(high), size=(7, 7), mode='bilinear', align_corners=False)
        aspp_out = torch.cat([a1, a2, a3, gp], dim=1)

        aspp_out = F.interpolate(aspp_out, size=(14, 14), mode='bilinear', align_corners=False)
        mid_features = F.interpolate(mid_features, size=(14, 14), mode='bilinear', align_corners=False)
        mid = self.mid_reduce(mid_features)

        x = self.fusion(torch.cat([aspp_out, mid], dim=1))
        x = self.up28(F.interpolate(x, size=(28, 28), mode='bilinear', align_corners=False))
        x = self.up56(F.interpolate(x, size=(56, 56), mode='bilinear', align_corners=False))
        return self.final(x)


class HybridSegmentationModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.encoder = HybridEncoder()
        self.gat_high = BatchedGAT(in_dim=512, hidden_dim=64, out_dim=num_classes)
        self.gat_mid = BatchedGAT(in_dim=256, hidden_dim=32, out_dim=num_classes)
        self.decoder = MultiScaleDecoder(num_classes + 512, num_classes + 256, num_classes)

    def forward(self, x):
        B = x.size(0)
        features_high, features_mid = self.encoder(x)
        graphs_high, nodes_high, graphs_mid, nodes_mid = construct_multi_resolution_graphs(features_high, features_mid)

        bg_high = dgl.batch(graphs_high)
        out_high = self.gat_high(bg_high, nodes_high.reshape(-1, nodes_high.size(-1)))
        out_high = out_high.view(B, 49, self.num_classes).permute(0, 2, 1).reshape(B, self.num_classes, 7, 7)

        bg_mid = dgl.batch(graphs_mid)
        out_mid = self.gat_mid(bg_mid, nodes_mid.reshape(-1, nodes_mid.size(-1)))
        out_mid = out_mid.view(B, 196, self.num_classes).permute(0, 2, 1).reshape(B, self.num_classes, 14, 14)

        z_high = torch.cat([out_high, features_high], dim=1)
        z_mid = torch.cat([out_mid, features_mid], dim=1)

        x = self.decoder(z_high, z_mid)
        return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)


class SoftDiceLoss(nn.Module):
    def __init__(self, weights=None, smooth=1.0):
        super().__init__()
        self.register_buffer("weights_buf", torch.tensor(weights, dtype=torch.float32) if weights is not None else None)
        self.smooth = smooth

    def forward(self, logits, targets):
        device, dtype = logits.device, logits.dtype
        probs = torch.softmax(logits, dim=1)
        C = probs.shape[1]
        oh = F.one_hot(targets, num_classes=C).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
        s = torch.tensor(self.smooth, device=device, dtype=dtype)
        inter = torch.sum(probs * oh, dim=(2, 3))
        denom = torch.sum(probs, dim=(2, 3)) + torch.sum(oh, dim=(2, 3)) + s
        dice = (2.0 * inter + s) / denom
        loss_pc = 1.0 - torch.clamp(dice, min=1e-6, max=1.0)
        loss_c = loss_pc.mean(dim=0)
        if self.weights_buf is not None:
            loss_c = loss_c * self.weights_buf.to(device=device, dtype=dtype)
        return loss_c.mean()


class CrossEntropyLossLogits(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.register_buffer("weight_buf", torch.tensor(weight, dtype=torch.float32) if weight is not None else None)

    def forward(self, logits, targets):
        w = self.weight_buf.to(device=logits.device, dtype=logits.dtype) if self.weight_buf is not None else None
        return F.cross_entropy(logits, targets, weight=w)


class DiceCELoss(nn.Module):
    def __init__(self, dice_class_weights=None, ce_class_weights=None):
        super().__init__()
        self.dice = SoftDiceLoss(weights=dice_class_weights)
        self.ce = CrossEntropyLossLogits(weight=ce_class_weights)

    def forward(self, logits, targets):
        return self.dice(logits, targets) + self.ce(logits, targets)


def compute_ce_class_weights_from_counts(pixel_counts, power=0.5, min_w=0.05, max_w=5.0):
    counts = np.asarray(pixel_counts, dtype=np.float64)
    freq = counts / counts.sum()
    inv = (1.0 / (freq + 1e-12)) ** power
    inv = inv / inv.mean()
    inv = np.clip(inv, min_w, max_w)
    return inv.astype(np.float32).tolist()


def validate_model(model, val_loader, criterion, device):
    model.eval()
    total_loss, correct, total_px = 0.0, 0, 0
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, masks).item()
            preds = outputs.argmax(dim=1)
            correct += (preds == masks).sum().item()
            total_px += masks.numel()
    return total_loss / max(1, len(val_loader)), correct / max(1, total_px)


def train_model(model, train_loader, val_loader, optimizer, criterion, device, num_epochs, accumulation_steps=2):
    model.to(device)
    warmup_epochs = 3
    warmup = LinearLR(optimizer, start_factor=0.3, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, num_epochs - warmup_epochs), eta_min=MIN_LR)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    scaler = torch.cuda.amp.GradScaler()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0.0
        correct, total_px = 0, 0
        optimizer.zero_grad()
        steps = 0
        for images, masks, _ in train_loader:
            images, masks = images.to(device), masks.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, masks) / accumulation_steps
            scaler.scale(loss).backward()
            steps += 1
            if steps % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            total_train_loss += loss.item() * accumulation_steps

            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == masks).sum().item()
                total_px += masks.numel()

        train_loss = total_train_loss / max(1, len(train_loader))
        train_acc = correct / max(1, total_px)
        val_loss, val_acc = validate_model(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    return model, history


def plot_curves(histories: Dict[int, dict], dataset: str, out_dir: str):
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, (k, h) in enumerate(sorted(histories.items())):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        c = colors[i % len(colors)]
        axes[0].plot(ep, h["train_loss"], color=c, ls='-',  label=f"Train Fold {k+1}")
        axes[0].plot(ep, h["val_loss"],   color=c, ls='--', label=f"Val Fold {k+1}")
        axes[1].plot(ep, h["train_acc"],  color=c, ls='-',  label=f"Train Fold {k+1}")
        axes[1].plot(ep, h["val_acc"],    color=c, ls='--', label=f"Val Fold {k+1}")
    axes[0].set_xlabel("Epochs"); axes[0].set_ylabel("Loss")
    axes[1].set_xlabel("Epochs"); axes[1].set_ylabel("Accuracy")
    axes[0].set_title(f"GraphDRA-Net loss ({dataset})")
    axes[1].set_title(f"GraphDRA-Net accuracy ({dataset})")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    path = os.path.join(out_dir, f"curves_{dataset}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved curves to {path}")


def compute_hd95_asd(pred, gt, spacing=(1.0, 1.0)):
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0: return 0.0, 0.0
    if pred.sum() == 0 or gt.sum() == 0:  return np.inf, np.inf
    ps = pred ^ ndimage.binary_erosion(pred)
    gs = gt ^ ndimage.binary_erosion(gt)
    dt_gt = distance_transform_edt(~gs, sampling=spacing)
    dt_pr = distance_transform_edt(~ps, sampling=spacing)
    d = np.concatenate([dt_gt[ps], dt_pr[gs]])
    if d.size == 0: return 0.0, 0.0
    return float(np.percentile(d, 95)), float(np.mean(d))


def evaluate_model(model, loader, device, spacing=(1.0, 1.0)):
    model.eval()
    fg = [1, 2, 3]
    dice_s = {c: [] for c in fg}; iou_s = {c: [] for c in fg}
    hd95_s = {c: [] for c in fg}; asd_s = {c: [] for c in fg}
    with torch.no_grad():
        for images, masks, _ in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            preds = torch.argmax(model(images), dim=1).cpu().numpy()
            gts = masks.numpy()
            for b in range(preds.shape[0]):
                for c in fg:
                    p = (preds[b] == c).astype(np.uint8)
                    g = (gts[b] == c).astype(np.uint8)
                    if p.sum() == 0 and g.sum() == 0:
                        dice, iou = 1.0, 1.0
                    elif p.sum() == 0 or g.sum() == 0:
                        dice, iou = 0.0, 0.0
                    else:
                        inter = np.sum(p & g)
                        dice = 2.0 * inter / (p.sum() + g.sum() + 1e-10)
                        iou = inter / (p.sum() + g.sum() - inter + 1e-10)
                    hd95, asd = compute_hd95_asd(p, g, spacing)
                    dice_s[c].append(dice); iou_s[c].append(iou)
                    hd95_s[c].append(hd95); asd_s[c].append(asd)

    def safe_mean(v):
        v = np.array(v, dtype=float); v = v[np.isfinite(v)]
        return float(np.mean(v)) if v.size else float("nan")

    res = {}
    for name, d in [("dice", dice_s), ("iou", iou_s), ("hd95", hd95_s), ("asd", asd_s)]:
        per = [safe_mean(d[c]) for c in fg]
        scale = 100.0 if name in ("dice", "iou") else 1.0
        res[name] = [x * scale for x in per] + [float(np.nanmean(per)) * scale]
    return res


def print_fold_result(res):
    for name in ("dice", "iou", "hd95", "asd"):
        K, T, C, Avg = res[name]
        print(f"{name.upper():5s} | K: {K:.2f} | T: {T:.2f} | C: {C:.2f} | Avg: {Avg:.2f}")


random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print(f"Dataset: {DATASET}")
case_to_slices, case_presence = build_pool_index(POOL_IMAGES, POOL_MASKS)
print(f"Total cases in pool: {len(case_to_slices)}")

folds = stratified_kfold(case_presence, k=NUM_FOLDS, seed=SEED)
for idx, f in enumerate(folds):
    kc = sum(1 for cid in f if 1 in case_presence[cid])
    tc = sum(1 for cid in f if 2 in case_presence[cid])
    cc = sum(1 for cid in f if 3 in case_presence[cid])
    fc = sum(1 for cid in f if case_presence[cid] == {1, 2, 3})
    print(f"Fold {idx}: cases={len(f)} | kidney={kc} tumor={tc} cyst={cc} full={fc}")

MASKS_MAP = {i: m for i, m in zip(POOL_IMAGES, POOL_MASKS)}

fold_results = []
histories = {}
for k in FOLDS_TO_RUN:
    print("\n" + "=" * 100)
    print(f"Starting Fold {k}/{NUM_FOLDS-1}")
    val_cases = folds[k]
    train_cases = [cid for i, f in enumerate(folds) if i != k for cid in f]

    entries_train = build_flat_entries(collect_names_for_cases(train_cases, case_to_slices), MASKS_MAP)
    entries_val = build_flat_entries(collect_names_for_cases(val_cases, case_to_slices), MASKS_MAP)

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for e in entries_train:
        mpath = os.path.join(e["msk_dir"], corresponding_mask_name(e["msk_dir"], e["name"]))
        mask = np.array(Image.open(mpath))
        for c in range(NUM_CLASSES):
            pixel_counts[c] += (mask == c).sum()

    train_loader = DataLoader(FlatSegmentationDatasetCV(entries_train, transform=get_transforms()),
                              batch_size=BATCH_SIZE_TRAIN, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(FlatSegmentationDatasetCV(entries_val, transform=get_transforms()),
                            batch_size=BATCH_SIZE_VAL, shuffle=False,
                            num_workers=0, pin_memory=True)

    ce_class_weights = compute_ce_class_weights_from_counts(pixel_counts, power=0.5, min_w=0.05, max_w=5.0)
    dice_class_weights = [0.5, 10.0, 12.0, 24.0]

    model = HybridSegmentationModel(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = DiceCELoss(dice_class_weights=dice_class_weights, ce_class_weights=ce_class_weights).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    model, history = train_model(model, train_loader, val_loader, optimizer, criterion,
                                 DEVICE, NUM_EPOCHS, accumulation_steps=ACCUM_STEPS)
    histories[k] = history
    with open(os.path.join(OUT_DIR, f"history_fold{k}.json"), "w") as f:
        json.dump(history, f)

    res = evaluate_model(model, val_loader, DEVICE, spacing=(1.0, 1.0))
    print_fold_result(res)
    fold_results.append(res)

plot_curves(histories, DATASET, OUT_DIR)

print("\n" + "=" * 100)
print(f"CV Summary ({DATASET}) | mean ± SD across {len(fold_results)} folds")
for name in ("dice", "iou", "hd95", "asd"):
    arr = np.array([r[name] for r in fold_results])
    m, s = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
    print(f"{name.upper():5s} | K: {m[0]:.2f}±{s[0]:.2f} | T: {m[1]:.2f}±{s[1]:.2f} | "
          f"C: {m[2]:.2f}±{s[2]:.2f} | Avg: {m[3]:.2f}±{s[3]:.2f}")

tr_acc = np.array([histories[k]["train_acc"][-1] for k in histories])
va_acc = np.array([histories[k]["val_acc"][-1] for k in histories])
print(f"Final-epoch pixel accuracy | Train: {tr_acc.mean():.4f}±{tr_acc.std():.4f} | "
      f"Val: {va_acc.mean():.4f}±{va_acc.std():.4f}")