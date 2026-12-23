import os
import numpy as np
import nibabel as nib
from PIL import Image
from tqdm import tqdm

DATASET = 'K21'

RAW_ROOT = {
    'K21': r'C:\path\to\kits21\kits21\data',
    'K23': r'C:\path\to\kits23\dataset',
}
OUT_ROOT = {
    'K21': r'C:\Users\CSE-AI-Lab\Desktop\12.03.25\KiTS21_224',
    'K23': r'C:\Users\CSE-AI-Lab\Desktop\12.03.25\KiTS23_224',
}
SEG_NAME = {
    'K21': 'aggregated_MAJ_seg.nii.gz',
    'K23': 'segmentation.nii.gz',
}
IMG_NAME = 'imaging.nii.gz'

WIN_LO = -79
WIN_HI = 304
SIZE = 224
JPG_QUALITY = 95

img_out = os.path.join(OUT_ROOT[DATASET], 'images')
msk_out = os.path.join(OUT_ROOT[DATASET], 'masks')
os.makedirs(img_out, exist_ok=True)
os.makedirs(msk_out, exist_ok=True)

cases = sorted([d for d in os.listdir(RAW_ROOT[DATASET])
                if d.startswith('case_') and os.path.isdir(os.path.join(RAW_ROOT[DATASET], d))])

total_slices = 0
slice_counts = {1: 0, 2: 0, 3: 0}
used_cases = 0

for case in tqdm(cases, desc=f"Preprocessing {DATASET}"):
    case_dir = os.path.join(RAW_ROOT[DATASET], case)
    ipath = os.path.join(case_dir, IMG_NAME)
    spath = os.path.join(case_dir, SEG_NAME[DATASET])
    if not (os.path.exists(ipath) and os.path.exists(spath)):
        continue

    vol = np.asanyarray(nib.load(ipath).dataobj)
    seg = np.asanyarray(nib.load(spath).dataobj).astype(np.uint8)
    if vol.shape != seg.shape:
        print(f"Shape mismatch, skipped: {case} {vol.shape} vs {seg.shape}")
        continue

    used_cases += 1
    for i in range(vol.shape[0]):
        m = np.where(seg[i] > 3, 0, seg[i]).astype(np.uint8)

        s = np.clip(vol[i].astype(np.float32), WIN_LO, WIN_HI)
        s = ((s - WIN_LO) / (WIN_HI - WIN_LO) * 255.0).astype(np.uint8)

        s_img = Image.fromarray(s, mode='L').resize((SIZE, SIZE), Image.BILINEAR)
        m_img = Image.fromarray(m, mode='L').resize((SIZE, SIZE), Image.NEAREST)

        stem = f"{case}_slice_{i:04d}"
        s_img.save(os.path.join(img_out, stem + "_image.jpg"), quality=JPG_QUALITY)
        m_img.save(os.path.join(msk_out, stem + "_mask.png"))

        total_slices += 1
        mm = np.array(m_img)
        for c in (1, 2, 3):
            if (mm == c).any():
                slice_counts[c] += 1

print(f"\nDataset: {DATASET}")
print(f"Cases used: {used_cases}")
print(f"Slices saved: {total_slices}")
print(f"Slices with kidney: {slice_counts[1]} | tumor: {slice_counts[2]} | cyst: {slice_counts[3]}")
print(f"Images: {img_out}")
print(f"Masks:  {msk_out}")
