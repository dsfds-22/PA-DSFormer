"""Train either frozen model using the seed-42 protocol."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import BoundaryDataset, build_train_sampler
from models import build_model, config
from sampling import DSConv


def _copy_if_shape_matches(target_state, key, value, loaded):
    if key in target_state and tuple(target_state[key].shape) == tuple(value.shape):
        target_state[key].copy_(value)
        loaded.append(key)
        return True
    return False


def _squeeze_conv1x1(weight):
    if weight.ndim == 4 and weight.shape[-2:] == (1, 1):
        return weight[:, :, 0, 0]
    return weight


def load_segformer_pretrained_backbone(model, checkpoint_path, strict_variant=True):
    checkpoint_path = Path(checkpoint_path)
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source_state = raw.get("state_dict") if isinstance(raw, dict) and "state_dict" in raw else raw
    if not isinstance(source_state, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    backbone = model.backbone if hasattr(model, "backbone") else model.module.backbone
    target_state = backbone.state_dict()
    loaded = []
    skipped = []

    stage_prefixes = ["1", "2", "3", "4"]
    for stage_idx, stage_no in enumerate(stage_prefixes):
        src_base = f"layers.{stage_idx}.0"
        dst_base = f"patch_embed{stage_no}"
        direct_pairs = [
            (f"{src_base}.projection.weight", f"{dst_base}.proj.weight"),
            (f"{src_base}.projection.bias", f"{dst_base}.proj.bias"),
            (f"{src_base}.norm.weight", f"{dst_base}.norm.weight"),
            (f"{src_base}.norm.bias", f"{dst_base}.norm.bias"),
        ]
        for src_key, dst_key in direct_pairs:
            if src_key in source_state:
                if not _copy_if_shape_matches(target_state, dst_key, source_state[src_key], loaded):
                    skipped.append((src_key, dst_key))

    for stage_idx, stage_no in enumerate(stage_prefixes):
        block_prefix = f"blocks{stage_no}"
        block_count = len(getattr(backbone, block_prefix))
        for block_idx in range(block_count):
            src_base = f"layers.{stage_idx}.1.{block_idx}"
            dst_base = f"{block_prefix}.{block_idx}"
            pairs = [
                (f"{src_base}.norm1.weight", f"{dst_base}.norm1.weight"),
                (f"{src_base}.norm1.bias", f"{dst_base}.norm1.bias"),
                (f"{src_base}.attn.attn.out_proj.weight", f"{dst_base}.attn.proj.weight"),
                (f"{src_base}.attn.attn.out_proj.bias", f"{dst_base}.attn.proj.bias"),
                (f"{src_base}.attn.sr.weight", f"{dst_base}.attn.sr.weight"),
                (f"{src_base}.attn.sr.bias", f"{dst_base}.attn.sr.bias"),
                (f"{src_base}.attn.norm.weight", f"{dst_base}.attn.norm.weight"),
                (f"{src_base}.attn.norm.bias", f"{dst_base}.attn.norm.bias"),
                (f"{src_base}.norm2.weight", f"{dst_base}.norm2.weight"),
                (f"{src_base}.norm2.bias", f"{dst_base}.norm2.bias"),
                (f"{src_base}.ffn.layers.0.bias", f"{dst_base}.mlp.fc1.bias"),
                (f"{src_base}.ffn.layers.1.weight", f"{dst_base}.mlp.dwconv.dwconv.weight"),
                (f"{src_base}.ffn.layers.1.bias", f"{dst_base}.mlp.dwconv.dwconv.bias"),
                (f"{src_base}.ffn.layers.4.bias", f"{dst_base}.mlp.fc2.bias"),
            ]
            for src_key, dst_key in pairs:
                if src_key in source_state:
                    src_value = source_state[src_key]
                    if not _copy_if_shape_matches(target_state, dst_key, src_value, loaded):
                        skipped.append((src_key, dst_key))

            conv_linear_pairs = [
                (f"{src_base}.ffn.layers.0.weight", f"{dst_base}.mlp.fc1.weight"),
                (f"{src_base}.ffn.layers.4.weight", f"{dst_base}.mlp.fc2.weight"),
            ]
            for src_key, dst_key in conv_linear_pairs:
                if src_key in source_state:
                    src_value = _squeeze_conv1x1(source_state[src_key])
                    if not _copy_if_shape_matches(target_state, dst_key, src_value, loaded):
                        skipped.append((src_key, dst_key))

            in_proj_w_key = f"{src_base}.attn.attn.in_proj_weight"
            in_proj_b_key = f"{src_base}.attn.attn.in_proj_bias"
            if in_proj_w_key in source_state:
                in_proj_weight = source_state[in_proj_w_key]
                dim = in_proj_weight.shape[0] // 3
                q_weight = in_proj_weight[:dim]
                kv_weight = torch.cat([in_proj_weight[dim : 2 * dim], in_proj_weight[2 * dim :]], dim=0)
                if not _copy_if_shape_matches(target_state, f"{dst_base}.attn.q.weight", q_weight, loaded):
                    skipped.append((in_proj_w_key, f"{dst_base}.attn.q.weight"))
                if not _copy_if_shape_matches(target_state, f"{dst_base}.attn.kv.weight", kv_weight, loaded):
                    skipped.append((in_proj_w_key, f"{dst_base}.attn.kv.weight"))
            if in_proj_b_key in source_state:
                in_proj_bias = source_state[in_proj_b_key]
                dim = in_proj_bias.shape[0] // 3
                q_bias = in_proj_bias[:dim]
                kv_bias = torch.cat([in_proj_bias[dim : 2 * dim], in_proj_bias[2 * dim :]], dim=0)
                if not _copy_if_shape_matches(target_state, f"{dst_base}.attn.q.bias", q_bias, loaded):
                    skipped.append((in_proj_b_key, f"{dst_base}.attn.q.bias"))
                if not _copy_if_shape_matches(target_state, f"{dst_base}.attn.kv.bias", kv_bias, loaded):
                    skipped.append((in_proj_b_key, f"{dst_base}.attn.kv.bias"))

    backbone.load_state_dict(target_state, strict=True)

    source_block_keys = [k for k in source_state if ".1." in k and k.endswith("norm1.weight")]
    expected_blocks = sum(len(getattr(backbone, f"blocks{i}")) for i in range(1, 5))
    if strict_variant and len(source_block_keys) != expected_blocks:
        raise ValueError(
            f"Checkpoint block count ({len(source_block_keys)}) does not match model "
            f"variant {backbone.variant} ({expected_blocks}). Use the matching B1/B2 config."
        )

    return {
        "checkpoint": str(checkpoint_path),
        "loaded": len(loaded),
        "skipped": len(skipped),
        "loaded_keys": loaded,
        "skipped_keys": skipped[:20],
    }


def dice_loss_with_logits(logits, targets, valid=None, eps=1e-6):
    probs = torch.sigmoid(logits)
    if valid is not None:
        probs = probs * valid
        targets = targets * valid
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def bce_dice_loss(logits, targets, valid):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
    dice = dice_loss_with_logits(logits, targets, valid)
    return bce + dice, bce.detach(), dice.detach()


def compute_loss(outputs, batch, valid, loss_weights):
    logits = outputs["band"] if isinstance(outputs, dict) else outputs
    band_loss, band_bce, band_dice = bce_dice_loss(
        logits, batch["band"], valid
    )
    total = float(loss_weights.get("band", 1.0)) * band_loss
    result = {
        "loss": total.detach(),
        "band_loss": band_loss.detach(),
        "band_bce": band_bce,
        "band_dice_loss": band_dice,
    }
    return total, result


@torch.no_grad()
def compute_metrics(logits, targets, valid, threshold=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs > threshold).float() * valid
    target = (targets > 0.5).float() * valid
    dims = (1, 2, 3)
    inter = (pred * target).sum(dims)
    union = ((pred + target) > 0).float().sum(dims)
    pred_sum = pred.sum(dims)
    target_sum = target.sum(dims)
    iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))
    dice = torch.where(
        (pred_sum + target_sum) > 0,
        (2 * inter) / (pred_sum + target_sum).clamp_min(1),
        torch.ones_like(inter),
    )
    return {"iou": iou.mean().item(), "dice": dice.mean().item()}


def seed_everything(seed, deterministic=False):
    seed = int(seed)
    deterministic = bool(deterministic)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Must be set before the first CUDA/cuBLAS operation in this process.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=False)


def rate(policy,t,batches,plan=None):
    plan = plan or {}
    if policy != "T2":
        raise ValueError(policy)
    warm=float(plan.get("warmup_epochs",5))*batches
    total=float(plan.get("epochs",80))*batches
    start=float(plan.get("start_lr",1e-5))
    peak=float(plan.get("peak_lr",1e-4))
    floor=float(plan.get("min_lr",1e-6))
    power=float(plan.get("power",1.0))
    assert 0<=t<total
    if t<warm:
        return start+(peak-start)*t/max(warm-1,1)
    progress=(total-1-t)/max(total-warm,1)
    return max(floor,floor+(peak-floor)*(progress**power))

class TimedLR:
    def __init__(self,loader,optimizer,policy,epoch,plan=None):
        self.loader,self.optimizer,self.policy,self.epoch,self.plan=loader,optimizer,policy,epoch,plan
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        for i,batch in enumerate(self.loader):
            lr=rate(self.policy,(self.epoch-1)*len(self)+i,len(self),self.plan)
            for group in self.optimizer.param_groups:
                group["lr"]=lr
            yield batch

def average_totals(totals, steps):
    return {k: float(v) / max(steps, 1) for k, v in totals.items()}


def add_loss_items(totals, loss_items):
    for key, value in loss_items.items():
        totals[key] = totals.get(key, 0.0) + float(value.item())


def train_one_epoch(model, loader, optimizer, scaler, device, amp_enabled, epoch, log_interval, max_steps, loss_weights):
    model.train()
    totals = {}
    steps = 0
    pbar = tqdm(loader, desc=f"train {epoch}", ncols=100)
    for step, batch in enumerate(pbar, start=1):
        images = batch["image"].to(device, non_blocking=True)
        batch["band"] = batch["band"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(images)
            loss, loss_items = compute_loss(outputs, batch, valid, loss_weights)
        if not torch.isfinite(loss):
            values = {
                key: float(value.detach().cpu())
                for key, value in loss_items.items()
            }
            raise FloatingPointError(
                f"Non-finite training loss at epoch={epoch}, step={step}: "
                f"{values}"
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        add_loss_items(totals, loss_items)
        steps += 1
        if step % log_interval == 0:
            pbar.set_postfix(loss=totals["loss"] / steps)
        if max_steps and step >= max_steps:
            break
    return average_totals(totals, steps)


@torch.no_grad()
def validate(model, loader, device, amp_enabled, max_steps, loss_weights):
    model.eval()
    totals = {"iou": 0.0, "dice": 0.0}
    steps = 0
    for step, batch in enumerate(tqdm(loader, desc="val", ncols=100), start=1):
        images = batch["image"].to(device, non_blocking=True)
        batch["band"] = batch["band"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(images)
            _, loss_items = compute_loss(outputs, batch, valid, loss_weights)
        if not all(torch.isfinite(value) for value in loss_items.values()):
            values = {
                key: float(value.detach().cpu())
                for key, value in loss_items.items()
            }
            raise FloatingPointError(
                f"Non-finite validation loss at step={step}: {values}"
            )
        metrics = compute_metrics(outputs, batch["band"], valid)
        add_loss_items(totals, loss_items)
        totals["iou"] += metrics["iou"]
        totals["dice"] += metrics["dice"]
        steps += 1
        if max_steps and step >= max_steps:
            break
    return average_totals(totals, steps)


def initialize(name, pretrained):
    cfg = config(name)
    if hashlib.sha256(Path(pretrained).read_bytes()).hexdigest() != cfg["pretrained_sha256"]:
        raise ValueError("Unexpected MiT-B1 digest")
    seed = cfg["initialization_seed"]
    seed_everything(seed, cfg["train"]["deterministic"])
    model = build_model(name)
    loaded = load_segformer_pretrained_backbone(model, pretrained)
    if set(loaded["loaded_keys"]) != set(model.backbone.state_dict()) or loaded["skipped"]:
        raise RuntimeError("Incomplete MiT-B1 initialization")
    if name == "A4":
        # Both directions used the same frozen single-branch initialization.
        # Replay the CPU random draws preceding it in the seed-42 source.
        # Two historical prediction stacks consumed these draws. Neither
        # stack is part of the released models or their computation graphs.
        torch.manual_seed(seed)
        build_model("A0")
        c = cfg["model"]["decoder_dim"]
        for _ in range(2):
            torch.empty(c * c * 9 + c + c + 1).uniform_()
        state = DSConv(c, c, 9, 1, 0, True, "cpu").state_dict()
        for branch in (model.snake.x, model.snake.y):
            branch.load_state_dict(state, strict=True)
    seed_everything(cfg["train"]["seed"], cfg["train"]["deterministic"])
    return model


def loaders(root, cfg):
    t = cfg["train"]
    train = BoundaryDataset(root, "train", cfg["dataset"])
    val = BoundaryDataset(root, "val", cfg["dataset"])
    sampler, _ = build_train_sampler(train, t["sampling"], t["seed"])
    # Author-confirmed count: original development train.csv (3002 rows) minus 041_000339.
    if (len(train), len(sampler), len(val)) != (3001, 3001, 524):
        raise ValueError("Unexpected training or validation sample count")
    common = dict(batch_size=t["batch_size"], num_workers=t["num_workers"],
                  pin_memory=t["pin_memory"], drop_last=t["drop_last"])
    return DataLoader(train, sampler=sampler, **common), DataLoader(val, shuffle=False, **common)


def train(name, root, pretrained, output):
    if not torch.cuda.is_available():
        raise RuntimeError("The archived training recipe requires CUDA")
    cfg = config(name)
    t = cfg["train"]
    model = initialize(name, pretrained)
    training, validation = loaders(root, cfg)
    options = t["optimizer"].copy()
    if options.pop("name") != "AdamW":
        raise ValueError("Expected AdamW")
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"],
                                  weight_decay=t["weight_decay"], **options)
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"])
    output.mkdir(parents=True, exist_ok=False)
    best = -float("inf")
    with (output / "metrics.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "loss", "val_loss", "val_iou", "val_dice", "lr_last", "best"])
        for epoch in range(1, t["epochs"] + 1):
            timed = TimedLR(training, optimizer, cfg["policy"], epoch, cfg["schedule"])
            tr = train_one_epoch(model, timed, optimizer, scaler, "cuda", t["amp"], epoch,
                                 t["log_interval"], t["max_train_steps"], cfg["loss"])
            vm = validate(model, validation, "cuda", t["amp"], t["max_val_steps"], cfg["loss"])
            if vm["iou"] > best:
                best = vm["iou"]
                torch.save(model.state_dict(), output / "best.pth")
            torch.save(model.state_dict(), output / "last.pth")
            writer.writerow([epoch, tr["loss"], vm["loss"], vm["iou"], vm["dice"],
                             optimizer.param_groups[0]["lr"], best])
            stream.flush()
            print(f"Epoch {epoch}  Val IoU {vm['iou']:.6f}  Best {best:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["A0", "A4"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.model, args.data, args.pretrained, args.out)
