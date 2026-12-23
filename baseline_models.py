import os
import re
import sys
import json
import random
import zipfile
import importlib
import urllib.request
from collections import defaultdict
from typing import List, Dict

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

DATASET = 'K21'

BASE = r'C:\Users\CSE-AI-Lab\Desktop\12.03.25'
if DATASET == 'K21':
    POOL_IMAGES = [BASE + r'\KiTS21_224\images']
    POOL_MASKS = [BASE + r'\KiTS21_224\masks']
else:
    POOL_IMAGES = [BASE + r'\KiTS23_224\images']
    POOL_MASKS = [BASE + r'\KiTS23_224\masks']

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

PRETRAINED = True
BASELINE_WEIGHTED_LOSS = True

BASELINES = ["U-Net", "scSE-UNet", "TransUNet", "Swin-UNet", "nnU-Net", "SegFormer"]
BASELINES_TO_RUN = [0, 1, 2, 3, 4, 5]

ASSET_DIR = 'baseline_assets'
OUT_DIR = f'results_baselines_{DATASET}'
os.makedirs(ASSET_DIR, exist_ok=True)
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


def download(urls, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    last = None
    for u in urls:
        try:
            urllib.request.urlretrieve(u, dest)
            return dest
        except Exception as e:
            last = e
    raise RuntimeError(f"Download failed for {dest}: {last}")


def fetch_repo(name, urls):
    root = os.path.join(ASSET_DIR, name)
    if not os.path.isdir(root):
        zpath = download(urls, os.path.join(ASSET_DIR, name + '.zip'))
        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)
    sub = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    return os.path.join(root, sub[0])


_MODS = {}


def load_repo_module(key, repo_root, modname):
    if key in _MODS:
        return _MODS[key]
    for m in [k for k in sys.modules if k == 'networks' or k.startswith('networks.')]:
        del sys.modules[m]
    sys.path.insert(0, os.path.abspath(repo_root))
    try:
        mod = importlib.import_module(modname)
    finally:
        sys.path.remove(os.path.abspath(repo_root))
    _MODS[key] = mod
    return mod


class OutputResize(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        out = self.m(x)
        if out.shape[-2:] != (224, 224):
            out = F.interpolate(out, size=(224, 224), mode='bilinear', align_corners=False)
        return out


class SegFormerWrap(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        if PRETRAINED:
            self.m = SegformerForSemanticSegmentation.from_pretrained('nvidia/mit-b2', num_labels=NUM_CLASSES)
        else:
            self.m = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained('nvidia/mit-b2', num_labels=NUM_CLASSES))

    def forward(self, x):
        return self.m(pixel_values=x).logits


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1),
            nn.InstanceNorm2d(cout, eps=1e-5, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1),
            nn.InstanceNorm2d(cout, eps=1e-5, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class NNUNet2D(nn.Module):
    def __init__(self, cin=3, num_classes=4, features=(32, 64, 128, 256, 512, 512), strides=(1, 2, 2, 2, 2, 2)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = cin
        for f, s in zip(features, strides):
            self.enc.append(ConvBlock(c, f, s))
            c = f
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(features[i], features[i - 1], strides[i], strides[i]))
            self.dec.append(ConvBlock(features[i - 1] * 2, features[i - 1], 1))
        self.head = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        x = skips[-1]
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            x = dec(torch.cat([x, skips[-2 - j]], dim=1))
        return self.head(x)


def build_transunet():
    root = fetch_repo('transunet', [
        'https://github.com/Beckschen/TransUNet/archive/refs/heads/main.zip',
        'https://github.com/Beckschen/TransUNet/archive/refs/heads/master.zip',
    ])
    mod = load_repo_module('transunet', root, 'networks.vit_seg_modeling')
    cfg = mod.CONFIGS['R50-ViT-B_16']
    cfg.n_classes = NUM_CLASSES
    cfg.n_skip = 3
    cfg.patches.grid = (14, 14)
    net = mod.VisionTransformer(cfg, img_size=224, num_classes=NUM_CLASSES)
    if PRETRAINED:
        npz = download(['https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz'],
                       os.path.join(ASSET_DIR, 'R50+ViT-B_16.npz'))
        net.load_from(weights=np.load(npz))
    return net


def build_swinunet():
    root = fetch_repo('swinunet', [
        'https://github.com/HuCaoFighting/Swin-Unet/archive/refs/heads/main.zip',
        'https://github.com/HuCaoFighting/Swin-Unet/archive/refs/heads/master.zip',
    ])
    mod = load_repo_module('swinunet', root, 'networks.swin_transformer_unet_skip_expand_decoder_sys')
    net = mod.SwinTransformerSys(
        img_size=224, patch_size=4, in_chans=3, num_classes=NUM_CLASSES,
        embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
        window_size=7, mlp_ratio=4.0, qkv_bias=True, qk_scale=None,
        drop_rate=0.0, drop_path_rate=0.2, ape=False, patch_norm=True, use_checkpoint=False)
    if PRETRAINED:
        pth = download(['https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'],
                       os.path.join(ASSET_DIR, 'swin_tiny_patch4_window7_224.pth'))
        sd = torch.load(pth, map_location='cpu')['model']
        model_dict = net.state_dict()
        full = dict(sd)
        for k, v in sd.items():
            if "layers." in k:
                cur = 3 - int(k[7:8])
                full["layers_up." + str(cur) + k[8:]] = v
        for k in list(full.keys()):
            if k not in model_dict or full[k].shape != model_dict[k].shape:
                del full[k]
        net.load_state_dict(full, strict=False)
    return net


def build_baseline(name):
    if name == "U-Net":
        import segmentation_models_pytorch as smp
        m = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet' if PRETRAINED else None,
                     in_channels=3, classes=NUM_CLASSES)
    elif name == "scSE-UNet":
        import segmentation_models_pytorch as smp
        m = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet' if PRETRAINED else None,
                     decoder_attention_type='scse', in_channels=3, classes=NUM_CLASSES)
    elif name == "TransUNet":
        m = build_transunet()
    elif name == "Swin-UNet":
        m = build_swinunet()
    elif name == "nnU-Net":
        m = NNUNet2D(3, NUM_CLASSES)
    elif name == "SegFormer":
        m = SegFormerWrap()
    else:
        raise ValueError(name)
    return OutputResize(m)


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
            correct += (outputs.argmax(dim=1) == masks).sum().item()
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
                correct += (outputs.argmax(dim=1) == masks).sum().item()
                total_px += masks.numel()

        train_loss = total_train_loss / max(1, len(train_loader))
        train_acc = correct / max(1, total_px)
        val_loss, val_acc = validate_model(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    return model, history


def plot_curves(histories, title, filename):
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
    axes[0].set_title(f"{title} loss")
    axes[1].set_title(f"{title} accuracy")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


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


def summarize(fold_results):
    out = {}
    for name in ("dice", "iou", "hd95", "asd"):
        arr = np.array([r[name] for r in fold_results])
        out[name] = {"mean": np.nanmean(arr, axis=0).tolist(), "sd": np.nanstd(arr, axis=0).tolist()}
    return out


def print_summary(title, summ):
    print("\n" + "-" * 100)
    print(title)
    for name in ("dice", "iou", "hd95", "asd"):
        m, s = summ[name]["mean"], summ[name]["sd"]
        print(f"{name.upper():5s} | K: {m[0]:.2f}±{s[0]:.2f} | T: {m[1]:.2f}±{s[1]:.2f} | "
              f"C: {m[2]:.2f}±{s[2]:.2f} | Avg: {m[3]:.2f}±{s[3]:.2f}")


random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print(f"Dataset: {DATASET}")
case_to_slices, case_presence = build_pool_index(POOL_IMAGES, POOL_MASKS)
print(f"Total cases in pool: {len(case_to_slices)}")

folds = stratified_kfold(case_presence, k=NUM_FOLDS, seed=SEED)
MASKS_MAP = {i: m for i, m in zip(POOL_IMAGES, POOL_MASKS)}

fold_data = {}
for k in FOLDS_TO_RUN:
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
    fold_data[k] = (entries_train, entries_val, pixel_counts)

all_summaries = {}
for bi in BASELINES_TO_RUN:
    name = BASELINES[bi]
    print("\n" + "=" * 100)
    print(f"Baseline {bi+1}/{len(BASELINES)}: {name}")

    fold_results = []
    histories = {}
    for k in FOLDS_TO_RUN:
        print("\n" + "-" * 60)
        print(f"{name} | Fold {k}/{NUM_FOLDS-1}")
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

        entries_train, entries_val, pixel_counts = fold_data[k]

        train_loader = DataLoader(FlatSegmentationDatasetCV(entries_train, transform=get_transforms()),
                                  batch_size=BATCH_SIZE_TRAIN, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(FlatSegmentationDatasetCV(entries_val, transform=get_transforms()),
                                batch_size=BATCH_SIZE_VAL, shuffle=False,
                                num_workers=0, pin_memory=True)

        if BASELINE_WEIGHTED_LOSS:
            dice_w = [0.5, 10.0, 12.0, 24.0]
            ce_w = compute_ce_class_weights_from_counts(pixel_counts, power=0.5, min_w=0.05, max_w=5.0)
        else:
            dice_w, ce_w = None, None

        model = build_baseline(name).to(DEVICE)
        if k == FOLDS_TO_RUN[0]:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{name} parameters: {n_params/1e6:.1f}M")
        criterion = DiceCELoss(dice_class_weights=dice_w, ce_class_weights=ce_w).to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

        model, history = train_model(model, train_loader, val_loader, optimizer, criterion,
                                     DEVICE, NUM_EPOCHS, accumulation_steps=ACCUM_STEPS)
        histories[k] = history

        res = evaluate_model(model, val_loader, DEVICE, spacing=(1.0, 1.0))
        fold_results.append(res)

        del model, optimizer, criterion
        torch.cuda.empty_cache()

    summ = summarize(fold_results)
    all_summaries[name] = {"summary": summ, "folds": fold_results, "histories": {str(k): v for k, v in histories.items()}}
    print_summary(name, summ)
    plot_curves(histories, f"{name} ({DATASET})", os.path.join(OUT_DIR, f"curves_{name}_{DATASET}.png"))

    with open(os.path.join(OUT_DIR, "baseline_results.json"), "w") as f:
        json.dump(all_summaries, f, indent=2)

print("\n" + "=" * 100)
print(f"BASELINE SUMMARY ({DATASET}) | mean ± SD across {len(FOLDS_TO_RUN)} folds")
for name, v in all_summaries.items():
    print_summary(name, v["summary"])
print(f"\nSaved to {os.path.join(OUT_DIR, 'baseline_results.json')}")
