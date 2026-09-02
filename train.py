import argparse
import copy
import csv
import itertools
import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.func import functional_call
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from matplotlib import colormaps
from PIL import Image

from model import build_model, count_parameters


USER_CONFIG = {
    "data_path": "G:/hzs/combined_dataset.npz",
    "data_key": "data",
    "label_key": "labels",

    # 回归：unet /sdunet_adjusted / pinet 
    "model": "unet",
    # 半监督：supervised / consistency / mean_teacher / rankup / ucvme / main_ours
    "framework": "supervised",

    "save_root": "./supervised",
    "run_name": "",
    "split_file": "",

    "seed": 2026,
    "val_ratio": 0.1,
    "test_ratio": 0.1,
    "labeled_ratio": 1.0,

    "epochs": 220,
    "batch_size": 4,
    "eval_batch_size": 1,
    "num_workers": 2,
    "lr": 1e-4,
    "unc_lr": 2e-4,
    "weight_decay": 1e-5,
    "grad_clip": 10.0,
    "patience": 40,
    "base_channels": 64,
    "use_amp": False,

    "norm_eps": 1e-6,

    "lambda_ssim": 5,

    "w_ulb": 1.0,
    "w_rank": 0.3,
    "rank_sup_weight": 0.2,
    "rank_margin": 0.03,
    "rank_temperature": 1.0,
    "main_ours_beta": 0.10,
    "ucvme_uncertainty_weight": 0.10,
    "main_ours_outer_interval": 5,
    "ema_decay": 0.99,
    "rampup_epochs": 10,

    "train_h": 0,
    "train_w": 0,

    "use_labeled_augment": True,
    "labeled_aug_prob": 0.5,
    "weak_aug_prob": 0.3,
    "strong_aug_prob": 0.6,

    "gpu": "0",

    "save_best_visuals": True,
    "max_save_images": -1,

    "run_full_grid": False,
    "run_all_models": True,
    "run_all_frameworks": False,
    "model_list": ["unet", "sdunet_adjusted", "pinet", "gpr_transunet"],
    "framework_list": ["supervised", "consistency", "mean_teacher", "rankup", "ucvme", "main_ours"],
}

MODEL_CHOICES = ["unet", "sdunet", "sdunet_adjusted", "sdunet_original", "pinet", "gpr_transunet"]
FRAMEWORK_CHOICES = ["supervised", "consistency", "mean_teacher", "rankup", "ucvme", "main_ours"]



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_chw_tensor(arr: np.ndarray) -> torch.Tensor:
    t = torch.as_tensor(arr, dtype=torch.float32)
    while t.ndim > 3 and t.shape[0] == 1:
        t = t.squeeze(0)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[0] not in (1, 3) and t.shape[-1] in (1, 3):
            t = t.permute(2, 0, 1)
    else:
        raise ValueError(f"Unexpected array shape: {tuple(t.shape)}")
    return t.contiguous()


def resize_if_needed(x: torch.Tensor, size: Optional[Tuple[int, int]]) -> torch.Tensor:
    if size is None:
        return x
    if x.ndim == 3:
        x = x.unsqueeze(0)
        y = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return y.squeeze(0)
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def align_prediction(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return pred


def to_builtin(obj):
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if torch.is_tensor(obj):
        if obj.ndim == 0:
            return obj.item()
        return obj.detach().cpu().tolist()
    return obj



def normalize_minmax(x: torch.Tensor, data_min: torch.Tensor, data_max: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (x - data_min) / (data_max - data_min + eps)


def denormalize_minmax(x: torch.Tensor, data_min: torch.Tensor, data_max: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * (data_max - data_min + eps) + data_min


def clamp_with_shared_range(x: torch.Tensor, data_min: torch.Tensor, data_max: torch.Tensor) -> torch.Tensor:
    return torch.max(torch.min(x, data_max), data_min)


@torch.no_grad()
def compute_train_minmax(data_arr, indices: np.ndarray, train_size: Optional[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    global_min = None
    global_max = None
    for idx in indices:
        x = to_chw_tensor(data_arr[int(idx)])
        x = resize_if_needed(x, train_size)
        cur_min = x.amin(dim=tuple(range(1, x.ndim)))
        cur_max = x.amax(dim=tuple(range(1, x.ndim)))
        global_min = cur_min if global_min is None else torch.minimum(global_min, cur_min)
        global_max = cur_max if global_max is None else torch.maximum(global_max, cur_max)
    return global_min.view(-1, 1, 1), global_max.view(-1, 1, 1)

def add_awgn_noise(x: torch.Tensor, snr_db: float) -> torch.Tensor:
    signal_power = torch.mean(x ** 2, dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = torch.sqrt(noise_power)
    return x + torch.randn_like(x) * noise_std


class LabeledAugment:
    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() > self.prob:
            return x, y
        out_x, out_y = x.clone(), y.clone()

        if random.random() < 0.5:
            scale = random.uniform(0.92, 1.08)
            out_x = out_x * scale

        if random.random() < 0.35:
            out_x = add_awgn_noise(out_x, random.uniform(5.0, 10.0))

        if random.random() < 0.5:
            out_x = torch.flip(out_x, dims=[2])
            out_y = torch.flip(out_y, dims=[2])

        if random.random() < 0.3:
            shift = random.randint(-3, 3)
            out_x = torch.roll(out_x, shifts=shift, dims=1)
            out_y = torch.roll(out_y, shifts=shift, dims=1)

        return out_x, out_y


class WeakInputAugment:
    def __init__(self, prob: float = 0.6):
        self.prob = prob

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.prob:
            return x
        out = x.clone()
        if random.random() < 0.6:
            out = out * random.uniform(0.95, 1.05)
        if random.random() < 0.35:
            out = add_awgn_noise(out, random.uniform(8.0, 20.0))
        if random.random() < 0.2:
            shift = random.randint(-2, 2)
            out = torch.roll(out, shifts=shift, dims=1)
        return out


class StrongInputAugment:
    def __init__(self, prob: float = 0.9):
        self.prob = prob

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.prob:
            return x
        out = x.clone()

        if random.random() < 0.8:
            out = out * random.uniform(0.9, 1.1)

        if random.random() < 0.7:
            out = add_awgn_noise(out, random.uniform(-2.0, 12.0))

        if random.random() < 0.3:
            _, _, w = out.shape
            num_cols = max(1, int(w * random.uniform(0.01, 0.05)))
            cols = random.sample(range(w), k=min(num_cols, w))
            out[:, :, cols] = 0.0

        if random.random() < 0.25:
            _, h, w = out.shape
            mask_h = max(1, int(h * random.uniform(0.08, 0.2)))
            mask_w = max(1, int(w * random.uniform(0.02, 0.08)))
            top = random.randint(0, max(0, h - mask_h))
            left = random.randint(0, max(0, w - mask_w))
            out[:, top:top + mask_h, left:left + mask_w] = 0.0

        if random.random() < 0.35:
            shift = random.randint(-4, 4)
            out = torch.roll(out, shifts=shift, dims=1)

        return out



class NPZRegressionDataset(Dataset):
    def __init__(
        self,
        data_arr,
        label_arr,
        indices: np.ndarray,
        x_min: Optional[torch.Tensor] = None,
        x_max: Optional[torch.Tensor] = None,
        y_min: Optional[torch.Tensor] = None,
        y_max: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-6,
        train_size: Optional[Tuple[int, int]] = None,
        labeled_augment: Optional[LabeledAugment] = None,
        unlabeled: bool = False,
    ):
        self.data_arr = data_arr
        self.label_arr = label_arr
        self.indices = np.asarray(indices, dtype=np.int64)
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.norm_eps = norm_eps
        self.train_size = train_size
        self.labeled_augment = labeled_augment
        self.unlabeled = unlabeled

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        ridx = int(self.indices[idx])
        x = to_chw_tensor(self.data_arr[ridx])
        x = resize_if_needed(x, self.train_size)

        if self.x_min is not None and self.x_max is not None:
            x = normalize_minmax(x, self.x_min, self.x_max, self.norm_eps)

        if self.unlabeled:
            return x, ridx

        y = to_chw_tensor(self.label_arr[ridx])
        y = resize_if_needed(y, self.train_size)
        if self.y_min is not None and self.y_max is not None:
            y = normalize_minmax(y, self.y_min, self.y_max, self.norm_eps)

        if self.labeled_augment is not None:
            x, y = self.labeled_augment(x, y)

        return x, y, ridx


def gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum().clamp_min(1e-12)
    w = g[:, None] * g[None, :]
    w = w.expand(channels, 1, window_size, window_size).contiguous()
    return w


def _conv2d_same(x: torch.Tensor, window: torch.Tensor, padding: int, groups: int) -> torch.Tensor:
    if min(x.shape[-2:]) > padding:
        x = F.pad(x, (padding, padding, padding, padding), mode="reflect")
        return F.conv2d(x, window, padding=0, groups=groups)
    return F.conv2d(x, window, padding=padding, groups=groups)


def _normalize_for_ssim_shared_range(
    x: torch.Tensor,
    data_min: torch.Tensor,
    data_max: torch.Tensor,
    eps: float = 1e-6,
    clamp: bool = True,
) -> torch.Tensor:
    x = normalize_minmax(x.float(), data_min.float(), data_max.float(), eps)
    if clamp:
        x = x.clamp(0.0, 1.0)
    return x


def ssim_map(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_min: Optional[torch.Tensor] = None,
    data_max: Optional[torch.Tensor] = None,
    window_size: int = 11,
    sigma: float = 1.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    pred = pred.float()
    target = target.float()

    if data_min is None or data_max is None:
        data_min = torch.zeros((1, pred.shape[1], 1, 1), device=pred.device, dtype=pred.dtype)
        data_max = torch.ones((1, pred.shape[1], 1, 1), device=pred.device, dtype=pred.dtype)
    else:
        if data_min.ndim == 3:
            data_min = data_min.unsqueeze(0)
        if data_max.ndim == 3:
            data_max = data_max.unsqueeze(0)
        data_min = data_min.to(device=pred.device, dtype=pred.dtype)
        data_max = data_max.to(device=pred.device, dtype=pred.dtype)

    pred = _normalize_for_ssim_shared_range(pred, data_min, data_max, eps=eps, clamp=True)
    target = _normalize_for_ssim_shared_range(target, data_min, data_max, eps=eps, clamp=True)

    channels = pred.shape[1]
    window = gaussian_window(window_size, sigma, channels, pred.device, pred.dtype)
    pad = window_size // 2

    mu1 = _conv2d_same(pred, window, pad, channels)
    mu2 = _conv2d_same(target, window, pad, channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _conv2d_same(pred * pred, window, pad, channels) - mu1_sq
    sigma2_sq = _conv2d_same(target * target, window, pad, channels) - mu2_sq
    sigma12 = _conv2d_same(pred * target, window, pad, channels) - mu1_mu2

    sigma1_sq = sigma1_sq.clamp_min(0.0)
    sigma2_sq = sigma2_sq.clamp_min(0.0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return num / den.clamp_min(1e-6)


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_min: Optional[torch.Tensor] = None,
    data_max: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    return ssim_map(pred, target, data_min=data_min, data_max=data_max, eps=eps).mean()


def dssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_min: Optional[torch.Tensor] = None,
    data_max: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    return 0.5 * (1.0 - ssim(pred, target, data_min=data_min, data_max=data_max, eps=eps))


def supervised_regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_ssim: float,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    loss = F.mse_loss(pred, target)
    if lambda_ssim > 0:
        zero = torch.zeros((1, pred.shape[1], 1, 1), device=pred.device, dtype=pred.dtype)
        one = torch.ones((1, pred.shape[1], 1, 1), device=pred.device, dtype=pred.dtype)
        loss = loss + lambda_ssim * dssim_loss(pred, target, data_min=zero, data_max=one, eps=norm_eps)
    return loss


def sigmoid_rampup(current: int, rampup_length: int) -> float:
    if rampup_length <= 0:
        return 1.0
    current = float(np.clip(current, 0.0, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def update_ema_variables(model: nn.Module, ema_model: nn.Module, alpha: float, global_step: int):
    alpha = min(1.0 - 1.0 / float(global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1.0 - alpha)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.data.copy_(buffer.data)


def pooled_scalar_score(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).mean(dim=1)


def pairwise_differences(scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_i, idx_j = torch.triu_indices(scores.numel(), scores.numel(), offset=1, device=scores.device)
    diffs = scores[idx_i] - scores[idx_j]
    return idx_i, idx_j, diffs


def ranking_auxiliary_loss_from_targets(
    pred: torch.Tensor,
    target: torch.Tensor,
    margin: float,
    temperature: float,
) -> torch.Tensor:
    score_pred = pooled_scalar_score(pred)
    score_true = pooled_scalar_score(target)
    _, _, true_diffs = pairwise_differences(score_true)
    _, _, pred_diffs = pairwise_differences(score_pred)
    mask = true_diffs.abs() > margin
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    labels = (true_diffs[mask] > 0).float()
    logits = pred_diffs[mask] / max(temperature, 1e-6)
    return F.binary_cross_entropy_with_logits(logits, labels)


def ranking_pseudo_loss(
    pred_w: torch.Tensor,
    pred_s: torch.Tensor,
    margin: float,
    temperature: float,
) -> torch.Tensor:
    score_w = pooled_scalar_score(pred_w.detach())
    score_s = pooled_scalar_score(pred_s)
    _, _, weak_diffs = pairwise_differences(score_w)
    _, _, strong_diffs = pairwise_differences(score_s)
    mask = weak_diffs.abs() > margin
    if mask.sum() == 0:
        return pred_s.new_tensor(0.0)
    labels = (weak_diffs[mask] > 0).float()
    logits = strong_diffs[mask] / max(temperature, 1e-6)
    return F.binary_cross_entropy_with_logits(logits, labels)


def heteroscedastic_consistency_loss(
    pred_student: torch.Tensor,
    pred_teacher: torch.Tensor,
    log_var: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    mse_map = (pred_student - pred_teacher.detach()) ** 2
    return torch.mean(0.5 * torch.exp(-log_var) * mse_map + beta * log_var)


def _to_2d_numpy(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().float()
    if x.ndim == 3:
        if x.shape[0] == 1:
            return x[0].numpy()
        return x.mean(dim=0).numpy()
    if x.ndim == 2:
        return x.numpy()
    raise ValueError(f"Unexpected tensor shape for image export: {tuple(x.shape)}")


def _save_jet_png(arr: np.ndarray, path: Path, vmin: float, vmax: float) -> None:
    arr = np.asarray(arr, dtype=np.float32)
    denom = max(vmax - vmin, 1e-8)
    norm = np.clip((arr - vmin) / denom, 0.0, 1.0)
    rgb = (colormaps["jet"](norm)[..., :3] * 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


@dataclass
class EvalResult:
    mse: float
    mae: float
    rmse: float
    r2: float
    ssim: float


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_min: torch.Tensor,
    y_max: torch.Tensor,
    norm_eps: float,
    save_dir: Optional[Path] = None,
    split_name: str = "eval",
    save_images: bool = False,
    max_save_images: int = -1,
) -> EvalResult:
    model.eval()
    all_pred, all_true = [], []
    ssim_vals: List[float] = []
    per_sample_rows: List[Dict] = []

    y_min_dev = y_min.to(device=device)
    y_max_dev = y_max.to(device=device)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        pred_png_dir = save_dir / "pred_png"
        gt_png_dir = save_dir / "gt_png"
        pred_npy_dir = save_dir / "pred_npy"
        gt_npy_dir = save_dir / "gt_npy"
        for d in [pred_png_dir, gt_png_dir, pred_npy_dir, gt_npy_dir]:
            d.mkdir(parents=True, exist_ok=True)

    saved_count = 0

    for x, y, ridx in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = align_prediction(model(x), y)

        pred_denorm = denormalize_minmax(pred, y_min_dev, y_max_dev, norm_eps)
        y_denorm = denormalize_minmax(y, y_min_dev, y_max_dev, norm_eps)

        pred_cpu = pred_denorm.detach().cpu()
        y_cpu = y_denorm.detach().cpu()

        all_pred.append(pred_cpu.reshape(pred_cpu.shape[0], -1).numpy())
        all_true.append(y_cpu.reshape(y_cpu.shape[0], -1).numpy())

        for b in range(pred_cpu.shape[0]):
            pred_b = pred_cpu[b:b + 1]
            true_b = y_cpu[b:b + 1]

            mse_i = float(F.mse_loss(pred_b, true_b).item())
            mae_i = float(torch.mean(torch.abs(pred_b - true_b)).item())
            rmse_i = float(math.sqrt(mse_i))
            ssim_i = float(ssim(pred_b, true_b, data_min=y_min, data_max=y_max, eps=norm_eps).item())

            pred_flat = pred_b.reshape(-1).numpy()
            true_flat = true_b.reshape(-1).numpy()
            try:
                r2_i = float(r2_score(true_flat, pred_flat))
            except Exception:
                r2_i = float("nan")

            ssim_vals.append(ssim_i)
            sample_id = int(ridx[b])
            per_sample_rows.append({
                "split": split_name,
                "sample_id": sample_id,
                "mse": mse_i,
                "mae": mae_i,
                "rmse": rmse_i,
                "r2": r2_i,
                "ssim": ssim_i,
            })

            should_save = save_dir is not None and save_images and (max_save_images < 0 or saved_count < max_save_images)
            if should_save:
                pred_img = _to_2d_numpy(pred_cpu[b])
                true_img = _to_2d_numpy(y_cpu[b])
                vmin = float(min(pred_img.min(), true_img.min()))
                vmax = float(max(pred_img.max(), true_img.max()))
                stem = f"{sample_id:05d}"

                _save_jet_png(pred_img, pred_png_dir / f"{stem}_pred.png", vmin=vmin, vmax=vmax)
                _save_jet_png(true_img, gt_png_dir / f"{stem}_gt.png", vmin=vmin, vmax=vmax)
                np.save(pred_npy_dir / f"{stem}_pred.npy", pred_img)
                np.save(gt_npy_dir / f"{stem}_gt.npy", true_img)
                saved_count += 1

    y_pred = np.concatenate(all_pred, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    mse = mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))
    mae = mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))
    rmse = math.sqrt(mse)
    try:
        r2 = r2_score(y_true.reshape(-1), y_pred.reshape(-1))
    except Exception:
        r2 = float("nan")

    result = EvalResult(mse=mse, mae=mae, rmse=rmse, r2=r2, ssim=float(np.mean(ssim_vals)))

    if save_dir is not None:
        save_csv(per_sample_rows, save_dir / f"{split_name}_per_sample_metrics.csv")
        save_json(asdict(result), save_dir / f"{split_name}_metrics.json")

    return result


def create_or_load_ssl_split(
    n_total: int,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    labeled_ratio: float,
    split_file: Path,
) -> Dict[str, np.ndarray]:
    if split_file.exists():
        data = np.load(split_file)
        needed = ["train", "val", "test", "labeled", "unlabeled"]
        if all(k in data for k in needed):
            return {k: data[k] for k in needed}

    idx = np.arange(n_total)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_test = max(1, int(round(n_total * test_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    n_test = min(n_test, n_total - 2)
    n_val = min(n_val, n_total - n_test - 1)

    idx_test = idx[:n_test]
    idx_val = idx[n_test:n_test + n_val]
    idx_train = idx[n_test + n_val:]

    n_labeled = max(1, int(round(len(idx_train) * labeled_ratio)))
    n_labeled = min(n_labeled, len(idx_train))
    idx_labeled = idx_train[:n_labeled]
    idx_unlabeled = idx_train[n_labeled:]

    split = {
        "train": idx_train,
        "val": idx_val,
        "test": idx_test,
        "labeled": idx_labeled,
        "unlabeled": idx_unlabeled,
    }
    split_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(split_file, **split)
    return split


def build_loaders(args: argparse.Namespace, save_root: Path):
    npz = np.load(args.data_path, mmap_mode="r")
    data_arr = npz[args.data_key]
    label_arr = npz[args.label_key]

    split_file = Path(args.split_file) if args.split_file else save_root / f"common_ssl_split_seed{args.seed}_lb{args.labeled_ratio:.3f}.npz"
    split = create_or_load_ssl_split(len(data_arr), args.seed, args.val_ratio, args.test_ratio, args.labeled_ratio, split_file)

    train_size = None
    if args.train_h and args.train_w:
        train_size = (args.train_h, args.train_w)

    x_min, x_max = compute_train_minmax(data_arr, split["train"], train_size)
    y_min, y_max = compute_train_minmax(label_arr, split["train"], train_size)

    labeled_augment = LabeledAugment(prob=args.labeled_aug_prob) if args.use_labeled_augment else None

    train_lb_ds = NPZRegressionDataset(
        data_arr,
        label_arr,
        split["labeled"],
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        norm_eps=args.norm_eps,
        train_size=train_size,
        labeled_augment=labeled_augment,
        unlabeled=False,
    )
    train_ulb_ds = None
    if len(split["unlabeled"]) > 0:
        train_ulb_ds = NPZRegressionDataset(
            data_arr,
            label_arr,
            split["unlabeled"],
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            norm_eps=args.norm_eps,
            train_size=train_size,
            labeled_augment=None,
            unlabeled=True,
        )

    val_ds = NPZRegressionDataset(
        data_arr,
        label_arr,
        split["val"],
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        norm_eps=args.norm_eps,
        train_size=train_size,
    )
    test_ds = NPZRegressionDataset(
        data_arr,
        label_arr,
        split["test"],
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        norm_eps=args.norm_eps,
        train_size=train_size,
    )

    drop_last_lb = len(train_lb_ds) >= args.batch_size
    loader_lb = DataLoader(
        train_lb_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last_lb,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    loader_ulb = None
    if train_ulb_ds is not None and len(train_ulb_ds) > 0:
        drop_last_ulb = len(train_ulb_ds) >= args.batch_size
        loader_ulb = DataLoader(
            train_ulb_ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=drop_last_ulb,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    loader_val = DataLoader(val_ds, batch_size=max(1, args.eval_batch_size), shuffle=False, num_workers=args.num_workers, pin_memory=True)
    loader_test = DataLoader(test_ds, batch_size=max(1, args.eval_batch_size), shuffle=False, num_workers=args.num_workers, pin_memory=True)

    unc_sampler = torch.utils.data.RandomSampler(train_lb_ds)
    loader_unc = DataLoader(
        train_lb_ds,
        batch_size=args.batch_size,
        sampler=unc_sampler,
        drop_last=drop_last_lb,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    sample_x = to_chw_tensor(data_arr[int(split["train"][0])])
    sample_y = to_chw_tensor(label_arr[int(split["train"][0])])
    if train_size is not None:
        sample_x = resize_if_needed(sample_x, train_size)
        sample_y = resize_if_needed(sample_y, train_size)

    meta = {
        "in_channels": int(sample_x.shape[0]),
        "out_channels": int(sample_y.shape[0]),
        "input_hw": list(sample_x.shape[-2:]),
        "target_hw": list(sample_y.shape[-2:]),
        "x_min": x_min.cpu().tolist(),
        "x_max": x_max.cpu().tolist(),
        "y_min": y_min.cpu().tolist(),
        "y_max": y_max.cpu().tolist(),
        "norm_eps": float(args.norm_eps),
        "split_file": str(split_file),
        "n_train": int(len(split["train"])),
        "n_labeled": int(len(split["labeled"])),
        "n_unlabeled": int(len(split["unlabeled"])),
        "n_val": int(len(split["val"])),
        "n_test": int(len(split["test"])),
    }
    return loader_lb, loader_ulb, loader_unc, loader_val, loader_test, meta, split



class DenseUncertaintyLearner(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2, ensure_ascii=False)


def save_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_one_epoch_supervised(model, loader_lb, optimizer, scaler, device, args) -> Dict[str, float]:
    model.train()
    meters = {"sup": 0.0, "unsup": 0.0, "total": 0.0}
    total_num = 0

    for x, y, _ in tqdm(loader_lb, desc="train-supervised", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        amp_context = torch.amp.autocast("cuda") if scaler is not None else nullcontext()
        with amp_context:
            pred = align_prediction(model(x), y)
            loss_sup = supervised_regression_loss(pred, y, args.lambda_ssim, args.norm_eps)
            loss = loss_sup

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        batch_size = x.shape[0]
        total_num += batch_size
        meters["sup"] += float(loss_sup.item()) * batch_size
        meters["total"] += float(loss.item()) * batch_size

    return {k: v / max(1, total_num) for k, v in meters.items()}


def _forward_with_params(model: nn.Module, params: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    params_and_buffers = {**params, **dict(model.named_buffers())}
    return functional_call(model, params_and_buffers, (x,))


def _paperlike_main_ours_outer_step(
    model: nn.Module,
    unc_model: nn.Module,
    x_l: torch.Tensor,
    y_l: torch.Tensor,
    x_u_w: torch.Tensor,
    x_u_s: torch.Tensor,
    x_unc: torch.Tensor,
    y_unc: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    optimizer_unc: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> None:
    current_lr = float(optimizer.param_groups[0]["lr"])

    with torch.no_grad():
        pred_u_w = model(x_u_w)
    pred_u_s = model(x_u_s)
    pred_u_s = align_prediction(pred_u_s, pred_u_w)

    pred_l = align_prediction(model(x_l), y_l)
    loss_lb_inner = supervised_regression_loss(pred_l, y_l, args.lambda_ssim, args.norm_eps)

    unc_input = torch.cat([pred_u_s.detach() - pred_u_w.detach(), pred_u_s.detach()], dim=1)
    log_var = unc_model(unc_input.detach())
    if log_var.shape[-2:] != pred_u_s.shape[-2:]:
        log_var = F.interpolate(log_var, size=pred_u_s.shape[-2:], mode="bilinear", align_corners=False)
    loss_ulb_inner = heteroscedastic_consistency_loss(pred_u_s, pred_u_w, log_var, args.main_ours_beta)
    inner_loss = loss_lb_inner + args.w_ulb * loss_ulb_inner

    named_params = list(model.named_parameters())
    grads = torch.autograd.grad(inner_loss, [p for _, p in named_params], create_graph=True, allow_unused=True)
    updated_params = {}
    for (name, p), g in zip(named_params, grads):
        updated_params[name] = p if g is None else (p - current_lr * g)

    pred_unc = _forward_with_params(model, updated_params, x_unc)
    pred_unc = align_prediction(pred_unc, y_unc)
    outer_loss = supervised_regression_loss(pred_unc, y_unc, args.lambda_ssim, args.norm_eps)

    optimizer_unc.zero_grad(set_to_none=True)
    outer_loss.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(unc_model.parameters(), args.grad_clip)
    optimizer_unc.step()


def train_one_epoch_ssl(
    model: nn.Module,
    ema_model: Optional[nn.Module],
    unc_model: Optional[nn.Module],
    loader_lb: DataLoader,
    loader_ulb: DataLoader,
    loader_unc: Optional[DataLoader],
    optimizer: torch.optim.Optimizer,
    optimizer_unc: Optional[torch.optim.Optimizer],
    scaler: Optional[object],
    device: torch.device,
    args: argparse.Namespace,
    weak_aug: WeakInputAugment,
    strong_aug: StrongInputAugment,
    epoch: int,
    global_step: int,
) -> Tuple[Dict[str, float], int]:
    model.train()
    if ema_model is not None:
        ema_model.train()
    if unc_model is not None:
        unc_model.train()

    meters = {"sup": 0.0, "unsup": 0.0, "total": 0.0}
    total_num = 0
    ramp = args.w_ulb if args.framework == "main_ours" else args.w_ulb * sigmoid_rampup(epoch, args.rampup_epochs)

    lb_iter = itertools.cycle(loader_lb)
    unc_iter = itertools.cycle(loader_unc) if loader_unc is not None else None

    for step_idx, (x_u, _) in enumerate(tqdm(loader_ulb, desc=f"train-{args.framework}", leave=False), start=1):
        x_l, y_l, _ = next(lb_iter)
        x_l = x_l.to(device, non_blocking=True)
        y_l = y_l.to(device, non_blocking=True)
        x_u = x_u.to(device, non_blocking=True)

        x_u_w = torch.stack([weak_aug(sample) for sample in x_u], dim=0)
        x_u_s = torch.stack([strong_aug(sample) for sample in x_u], dim=0)

        optimizer.zero_grad(set_to_none=True)
        if optimizer_unc is not None and args.framework != "main_ours":
            optimizer_unc.zero_grad(set_to_none=True)

        amp_context = torch.amp.autocast("cuda") if scaler is not None else nullcontext()
        with amp_context:
            pred_l = align_prediction(model(x_l), y_l)
            loss_sup = supervised_regression_loss(pred_l, y_l, args.lambda_ssim, args.norm_eps)
            loss_unsup = x_l.new_tensor(0.0)

            if args.framework == "consistency":
                with torch.no_grad():
                    pred_u_w = model(x_u_w)
                pred_u_s = model(x_u_s)
                pred_u_s = align_prediction(pred_u_s, pred_u_w)
                loss_unsup = F.mse_loss(pred_u_s, pred_u_w.detach())

            elif args.framework == "mean_teacher":
                assert ema_model is not None
                with torch.no_grad():
                    pred_teacher = ema_model(x_u_w)
                pred_student = model(x_u_s)
                pred_student = align_prediction(pred_student, pred_teacher)
                loss_unsup = F.mse_loss(pred_student, pred_teacher.detach())

            elif args.framework == "rankup":
                loss_rank_sup = ranking_auxiliary_loss_from_targets(
                    pred_l, y_l, margin=args.rank_margin, temperature=args.rank_temperature
                )
                loss_sup = loss_sup + args.rank_sup_weight * loss_rank_sup

                with torch.no_grad():
                    pred_u_w = model(x_u_w)
                pred_u_s = model(x_u_s)
                pred_u_s = align_prediction(pred_u_s, pred_u_w)
                loss_cons = F.mse_loss(pred_u_s, pred_u_w.detach())
                loss_rank_u = ranking_pseudo_loss(
                    pred_u_w, pred_u_s, margin=args.rank_margin, temperature=args.rank_temperature
                )
                loss_unsup = loss_cons + args.w_rank * loss_rank_u

            elif args.framework == "ucvme":
                assert unc_model is not None
                with torch.no_grad():
                    pred_u_w = model(x_u_w)
                pred_u_s = model(x_u_s)
                pred_u_s = align_prediction(pred_u_s, pred_u_w)

                log_var_w = unc_model(pred_u_w.detach())
                log_var_s = unc_model(pred_u_s)
                if log_var_w.shape[-2:] != pred_u_s.shape[-2:]:
                    log_var_w = F.interpolate(log_var_w, size=pred_u_s.shape[-2:], mode="bilinear", align_corners=False)
                if log_var_s.shape[-2:] != pred_u_s.shape[-2:]:
                    log_var_s = F.interpolate(log_var_s, size=pred_u_s.shape[-2:], mode="bilinear", align_corners=False)

                loss_reg_u = heteroscedastic_consistency_loss(pred_u_s, pred_u_w, log_var_s, args.main_ours_beta)
                loss_unc_u = F.mse_loss(log_var_s, log_var_w.detach())
                loss_unsup = loss_reg_u + args.ucvme_uncertainty_weight * loss_unc_u

            elif args.framework == "main_ours":
                assert unc_model is not None
                with torch.no_grad():
                    pred_u_w = model(x_u_w)
                pred_u_s = model(x_u_s)
                pred_u_s = align_prediction(pred_u_s, pred_u_w)

                # In the main update, unc_model acts as a meta-learned weight generator
                # and should be treated as fixed. Detaching here prevents autograd version
                # conflicts when the outer-step updates unc_model before backward() on loss.
                unc_input = torch.cat([pred_u_s.detach() - pred_u_w.detach(), pred_u_s.detach()], dim=1)
                with torch.no_grad():
                    log_var = unc_model(unc_input)
                    if log_var.shape[-2:] != pred_u_s.shape[-2:]:
                        log_var = F.interpolate(log_var, size=pred_u_s.shape[-2:], mode="bilinear", align_corners=False)
                loss_unsup = heteroscedastic_consistency_loss(pred_u_s, pred_u_w, log_var.detach(), args.main_ours_beta)

            else:
                raise ValueError(f"Unsupported SSL framework: {args.framework}")

            loss = loss_sup + ramp * loss_unsup

        if args.framework == "main_ours" and optimizer_unc is not None and unc_iter is not None and (step_idx % int(args.main_ours_outer_interval) == 0):
            x_unc, y_unc, _ = next(unc_iter)
            x_unc = x_unc.to(device, non_blocking=True)
            y_unc = y_unc.to(device, non_blocking=True)
            _paperlike_main_ours_outer_step(
                model=model,
                unc_model=unc_model,
                x_l=x_l,
                y_l=y_l,
                x_u_w=x_u_w,
                x_u_s=x_u_s,
                x_unc=x_unc,
                y_unc=y_unc,
                optimizer=optimizer,
                optimizer_unc=optimizer_unc,
                args=args,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if unc_model is not None and args.framework != "main_ours":
                    torch.nn.utils.clip_grad_norm_(unc_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            if optimizer_unc is not None and args.framework != "main_ours":
                scaler.step(optimizer_unc)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if unc_model is not None and args.framework != "main_ours":
                    torch.nn.utils.clip_grad_norm_(unc_model.parameters(), args.grad_clip)
            optimizer.step()
            if optimizer_unc is not None and args.framework != "main_ours":
                optimizer_unc.step()

        if args.framework == "mean_teacher" and ema_model is not None:
            update_ema_variables(model, ema_model, args.ema_decay, global_step)

        batch_size = x_l.shape[0]
        total_num += batch_size
        meters["sup"] += float(loss_sup.item()) * batch_size
        meters["unsup"] += float(loss_unsup.item()) * batch_size
        meters["total"] += float(loss.item()) * batch_size
        global_step += 1

    return {k: v / max(1, total_num) for k, v in meters.items()}, global_step



def build_default_args() -> argparse.Namespace:
    return argparse.Namespace(**USER_CONFIG)


def parse_cli_overrides(defaults: argparse.Namespace) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Integrated regression-model × SSL-framework benchmark (normalized I/O, fixed SSIM)")

    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--data_key", type=str, default=None)
    p.add_argument("--label_key", type=str, default=None)
    p.add_argument("--model", type=str, default=None, choices=MODEL_CHOICES)
    p.add_argument("--framework", type=str, default=None, choices=FRAMEWORK_CHOICES)
    p.add_argument("--save_root", type=str, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--split_file", type=str, default=None)

    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--val_ratio", type=float, default=None)
    p.add_argument("--test_ratio", type=float, default=None)
    p.add_argument("--labeled_ratio", type=float, default=None)

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--unc_lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--base_channels", type=int, default=None)
    p.add_argument("--norm_eps", type=float, default=None)
    p.add_argument("--lambda_ssim", type=float, default=None)
    p.add_argument("--w_ulb", type=float, default=None)
    p.add_argument("--w_rank", type=float, default=None)
    p.add_argument("--rank_sup_weight", type=float, default=None)
    p.add_argument("--rank_margin", type=float, default=None)
    p.add_argument("--rank_temperature", type=float, default=None)
    p.add_argument("--main_ours_beta", type=float, default=None)
    p.add_argument("--ucvme_uncertainty_weight", type=float, default=None)
    p.add_argument("--main_ours_outer_interval", type=int, default=None)
    p.add_argument("--ema_decay", type=float, default=None)
    p.add_argument("--rampup_epochs", type=int, default=None)

    p.add_argument("--train_h", type=int, default=None)
    p.add_argument("--train_w", type=int, default=None)
    p.add_argument("--labeled_aug_prob", type=float, default=None)
    p.add_argument("--weak_aug_prob", type=float, default=None)
    p.add_argument("--strong_aug_prob", type=float, default=None)
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--max_save_images", type=int, default=None)

    p.add_argument("--use_amp", dest="use_amp", action="store_true")
    p.add_argument("--no_use_amp", dest="use_amp", action="store_false")
    p.set_defaults(use_amp=None)

    p.add_argument("--save_best_visuals", dest="save_best_visuals", action="store_true")
    p.add_argument("--no_save_best_visuals", dest="save_best_visuals", action="store_false")
    p.set_defaults(save_best_visuals=None)

    p.add_argument("--use_labeled_augment", dest="use_labeled_augment", action="store_true")
    p.add_argument("--no_use_labeled_augment", dest="use_labeled_augment", action="store_false")
    p.set_defaults(use_labeled_augment=None)

    p.add_argument("--run_full_grid", dest="run_full_grid", action="store_true")
    p.add_argument("--no_run_full_grid", dest="run_full_grid", action="store_false")
    p.set_defaults(run_full_grid=None)

    p.add_argument("--run_all_models", dest="run_all_models", action="store_true")
    p.add_argument("--no_run_all_models", dest="run_all_models", action="store_false")
    p.set_defaults(run_all_models=None)

    p.add_argument("--run_all_frameworks", dest="run_all_frameworks", action="store_true")
    p.add_argument("--no_run_all_frameworks", dest="run_all_frameworks", action="store_false")
    p.set_defaults(run_all_frameworks=None)

    p.add_argument("--model_list", nargs="+", default=None, choices=MODEL_CHOICES)
    p.add_argument("--framework_list", nargs="+", default=None, choices=FRAMEWORK_CHOICES)

    cli = p.parse_args()
    merged = vars(defaults).copy()
    for k, v in vars(cli).items():
        if v is not None:
            merged[k] = v

    required = ["data_path", "save_root", "seed", "model", "framework"]
    missing = [k for k in required if merged.get(k) in (None, "")]
    if missing and not (merged.get("run_full_grid") or merged.get("run_all_models") or merged.get("run_all_frameworks")):
        raise ValueError(f"Missing required config fields: {missing}. 请先在 USER_CONFIG 中填写。")

    return argparse.Namespace(**merged)



def build_run_name(args: argparse.Namespace) -> str:
    return args.run_name or f"{args.model}__{args.framework}__seed{args.seed}__lb{args.labeled_ratio:.3f}"


def run_one_experiment(args: argparse.Namespace) -> Dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = build_run_name(args)
    save_dir = Path(args.save_root) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    loader_lb, loader_ulb, loader_unc, loader_val, loader_test, meta, split = build_loaders(args, Path(args.save_root))
    model = build_model(args.model, meta["in_channels"], meta["out_channels"], base_channels=args.base_channels).to(device)

    y_min = torch.tensor(meta["y_min"], dtype=torch.float32)
    y_max = torch.tensor(meta["y_max"], dtype=torch.float32)

    ema_model = None
    unc_model = None
    optimizer_unc = None

    if args.framework == "mean_teacher":
        ema_model = copy.deepcopy(model).to(device)
        for p in ema_model.parameters():
            p.requires_grad = False
    elif args.framework == "ucvme":
        unc_model = DenseUncertaintyLearner(in_channels=meta["out_channels"], out_channels=meta["out_channels"]).to(device)
        optimizer_unc = torch.optim.AdamW(unc_model.parameters(), lr=args.unc_lr, weight_decay=args.weight_decay)
    elif args.framework == "main_ours":
        unc_model = DenseUncertaintyLearner(in_channels=meta["out_channels"] * 2, out_channels=meta["out_channels"]).to(device)
        optimizer_unc = torch.optim.AdamW(unc_model.parameters(), lr=args.unc_lr, weight_decay=args.weight_decay)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and args.use_amp) else None

    weak_aug = WeakInputAugment(prob=args.weak_aug_prob)
    strong_aug = StrongInputAugment(prob=args.strong_aug_prob)

    meta["model"] = args.model
    meta["framework"] = args.framework
    meta["num_params"] = count_parameters(model)
    meta["device"] = str(device)
    save_json(vars(args), save_dir / "config.json")
    save_json(meta, save_dir / "model_meta.json")
    np.savez(save_dir / "split_indices.npz", **split)

    history: List[Dict] = []
    best_val_rmse = float("inf")
    best_epoch = -1
    best_test = None
    no_improve = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        if args.framework == "supervised":
            train_stats = train_one_epoch_supervised(model, loader_lb, optimizer, scaler, device, args)
        else:
            if loader_ulb is None or len(loader_ulb) == 0:
                raise RuntimeError("No unlabeled samples remain. Please lower labeled_ratio or use supervised framework.")
            train_stats, global_step = train_one_epoch_ssl(
                model=model,
                ema_model=ema_model,
                unc_model=unc_model,
                loader_lb=loader_lb,
                loader_ulb=loader_ulb,
                loader_unc=loader_unc,
                optimizer=optimizer,
                optimizer_unc=optimizer_unc,
                scaler=scaler,
                device=device,
                args=args,
                weak_aug=weak_aug,
                strong_aug=strong_aug,
                epoch=epoch,
                global_step=global_step,
            )

        scheduler.step()

        eval_model = ema_model if (args.framework == "mean_teacher" and ema_model is not None) else model
        val_res = evaluate(eval_model, loader_val, device, y_min, y_max, args.norm_eps, split_name="val")
        test_res = evaluate(eval_model, loader_test, device, y_min, y_max, args.norm_eps, split_name="test")

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_sup": train_stats["sup"],
            "train_unsup": train_stats["unsup"],
            "train_total": train_stats["total"],
            "val_mse": val_res.mse,
            "val_mae": val_res.mae,
            "val_rmse": val_res.rmse,
            "val_r2": val_res.r2,
            "val_ssim": val_res.ssim,
            "test_mse": test_res.mse,
            "test_mae": test_res.mae,
            "test_rmse": test_res.rmse,
            "test_r2": test_res.r2,
            "test_ssim": test_res.ssim,
        }
        history.append(row)
        save_csv(history, save_dir / "history.csv")
        print(json.dumps(to_builtin({"run": run_name, **row}), ensure_ascii=False))

        improved = val_res.rmse < best_val_rmse
        if improved:
            best_val_rmse = val_res.rmse
            best_epoch = epoch
            best_test = asdict(test_res)
            no_improve = 0
            ckpt = {
                "epoch": epoch,
                "model_state": eval_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
                "meta": meta,
                "best_val": asdict(val_res),
                "best_test": best_test,
            }
            if unc_model is not None:
                ckpt["unc_state"] = unc_model.state_dict()
            torch.save(ckpt, save_dir / "best_model.pth")
            save_json({"best_epoch": best_epoch, "best_val": asdict(val_res), "best_test": best_test}, save_dir / "best_metrics.json")

            if args.save_best_visuals:
                best_vis_dir = save_dir / "best_visuals"
                if best_vis_dir.exists():
                    shutil.rmtree(best_vis_dir)
                val_best = evaluate(
                    eval_model,
                    loader_val,
                    device,
                    y_min,
                    y_max,
                    args.norm_eps,
                    save_dir=best_vis_dir / "val",
                    split_name="val",
                    save_images=True,
                    max_save_images=args.max_save_images,
                )
                test_best = evaluate(
                    eval_model,
                    loader_test,
                    device,
                    y_min,
                    y_max,
                    args.norm_eps,
                    save_dir=best_vis_dir / "test",
                    split_name="test",
                    save_images=True,
                    max_save_images=args.max_save_images,
                )
                save_json({
                    "best_epoch": best_epoch,
                    "best_val": asdict(val_best),
                    "best_test": asdict(test_best),
                }, best_vis_dir / "best_visual_summary.json")
        else:
            no_improve += 1

        if no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} for {run_name}.")
            break

    return {
        "run_name": run_name,
        "model": args.model,
        "framework": args.framework,
        "best_epoch": best_epoch,
        "num_params": meta["num_params"],
        **({f"best_test_{k}": v for k, v in best_test.items()} if best_test is not None else {}),
    }



def expand_jobs(args: argparse.Namespace) -> List[argparse.Namespace]:
    jobs = []

    if args.run_full_grid:
        for model_name in args.model_list:
            for framework_name in args.framework_list:
                one = argparse.Namespace(**vars(args))
                one.model = model_name
                one.framework = framework_name
                one.run_name = ""
                jobs.append(one)
        return jobs

    if args.run_all_models:
        for model_name in args.model_list:
            one = argparse.Namespace(**vars(args))
            one.model = model_name
            one.run_name = ""
            jobs.append(one)
        return jobs

    if args.run_all_frameworks:
        for framework_name in args.framework_list:
            one = argparse.Namespace(**vars(args))
            one.framework = framework_name
            one.run_name = ""
            jobs.append(one)
        return jobs

    return [args]


def run_jobs(args: argparse.Namespace) -> None:
    save_root = Path(args.save_root)
    save_root.mkdir(parents=True, exist_ok=True)

    common_split = Path(args.split_file) if args.split_file else save_root / f"common_ssl_split_seed{args.seed}_lb{args.labeled_ratio:.3f}.npz"
    summary_rows = []

    for one_args in expand_jobs(args):
        one_args.split_file = str(common_split)
        summary_rows.append(run_one_experiment(one_args))

    save_csv(summary_rows, save_root / "ssl_compare_summary.csv")
    print(f"\nAll requested runs finished. Summary saved to: {save_root / 'ssl_compare_summary.csv'}")


def main():
    defaults = build_default_args()
    args = parse_cli_overrides(defaults)

    print("=" * 80)
    print("now exp config：")
    print(json.dumps(to_builtin(vars(args)), indent=2, ensure_ascii=False))
    print("=" * 80)

    run_jobs(args)


if __name__ == "__main__":
    main()
