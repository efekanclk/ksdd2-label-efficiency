"""Ortak yükleme ve değerlendirme fonksiyonları. Bütün notebook'lar bu dosyayı kullanır."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

H, W = 640, 232     # KSDD2 standart protokolü (Božič ve ark. 2021)
PAD_W = 256         # U-Net için 32'ye bölünebilir genişlik
DRIVE = "/content/drive/MyDrive/ksdd2"
_trapz = getattr(np, "trapezoid", None) or np.trapz

def load_img(path, gray=False):
    im = Image.open(path).convert("L" if gray else "RGB").resize((W, H), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0

def load_mask(path):
    m = Image.open(path).convert("L").resize((W, H), Image.NEAREST)
    return np.asarray(m) > 0

def pad_w(x):
    """(B, C, H, W) tensörü 232'den 256 genişliğe yansıma dolgusuyla tamamlar"""
    p = (PAD_W - W) // 2
    return F.pad(x, (p, PAD_W - W - p, 0, 0), mode="reflect")

def unpad_w(x):
    p = (PAD_W - W) // 2
    return x[..., p:p + W]

def normalize(maps, lo, hi):
    return np.clip((maps - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)

def dice_per_image(maps, masks, thr):
    pred = maps >= thr
    inter = (pred & masks).sum((1, 2))
    return 2 * inter / (pred.sum((1, 2)) + masks.sum((1, 2)) + 1e-8)

def best_threshold(val_maps, val_masks):
    pos = val_masks.any((1, 2))
    ths = np.linspace(0.01, 0.99, 99)
    scores = [dice_per_image(val_maps[pos], val_masks[pos], t).mean() for t in ths]
    return float(ths[int(np.argmax(scores))])

def pixel_metrics(maps, masks, bins=1000):
    """Piksel AUROC ve AP, 1000 eşikli histogram yöntemiyle (skorlar 0-1 arası)"""
    s = np.minimum((maps * bins).astype(np.int16), bins - 1)
    pos = np.bincount(s[masks], minlength=bins)
    neg = np.bincount(s[~masks], minlength=bins)
    tp = np.cumsum(pos[::-1])          # eşik yüksekten düşüğe
    fp = np.cumsum(neg[::-1])
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    precision = tp / np.maximum(tp + fp, 1)
    auroc = float(_trapz(np.r_[0, tpr], np.r_[0, fpr]))
    ap = float(np.sum(np.diff(np.r_[0, tpr]) * precision))
    return auroc, ap

def evaluate(maps, masks, thr):
    labels = masks.any((1, 2)).astype(int)
    img_scores = maps.reshape(len(maps), -1).max(1)
    pix_auroc, pix_ap = pixel_metrics(maps, masks)
    pos = labels == 1
    return {
        "img_ap": float(average_precision_score(labels, img_scores)),   # AP_det
        "pix_ap": pix_ap,                                                # AP_loc
        "img_auroc": float(roc_auc_score(labels, img_scores)),
        "pix_auroc": pix_auroc,
        "dice": float(dice_per_image(maps[pos], masks[pos], thr).mean()),
        "thr": thr,
    }
