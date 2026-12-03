"""Extract frozen DINOv2 features for cell candidates and image tiles."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import CAP, WIDTH


DINO_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
IMAGE_SIZE = 1024
TILE_SIZE = 224
GRID = 4


class DINOInput(nn.Module):
    """Correct image illumination and normalize crops for DINOv2."""

    def __init__(self):
        super().__init__()
        positions = torch.arange(-28, 29, dtype=torch.float32)
        gaussian = torch.exp(-0.5 * (positions / 8).square())
        gaussian = (gaussian / gaussian.sum()).repeat(3, 1)
        self.register_buffer("horizontal", gaussian[:, None, None, :])
        self.register_buffer("vertical", gaussian[:, None, :, None])
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def correct_illumination(self, frame):

        image = frame.float().div_(255)
        background = F.avg_pool2d(image, 8)
        background = F.conv2d(
            F.pad(background, (28, 28, 0, 0), mode="reflect"), self.horizontal, groups=3
        )
        background = F.conv2d(
            F.pad(background, (0, 0, 28, 28), mode="reflect"), self.vertical, groups=3
        )
        mean = background.mean(dim=(2, 3), keepdim=True)
        background = F.interpolate(
            background, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        return (image * mean / background.clamp_min(1 / 255)).clamp_(0, 1)

    def forward(self, patches):
        return (patches - self.mean) / self.std


def read_frame(path):
    """Read a 1024 x 1024 image as an RGB channel-first tensor."""
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Invalid 1024x1024 frame: {path}")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def load_dino(directory, device):
    """Load the pinned DINOv2 encoder and freeze its parameters."""
    encoder = torch.hub.load(
        f"facebookresearch/dinov2:{DINO_COMMIT}",
        "dinov2_vitb14",
        pretrained=False,
        trust_repo=True,
        skip_validation=True,
    )
    state = torch.load(
        directory / "dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True
    )
    encoder.load_state_dict(state)

    return encoder.eval().requires_grad_(False).to(device)


def cached_candidates(cache, location, image_path):
    """Load candidates in cache order, excluding group 2 before applying the cap."""
    split, index = location
    with np.load(cache / split / f"{index:06d}.npz", allow_pickle=False) as values:
        if values["path"].item() != image_path:
            raise ValueError(f"Candidate cache mismatch: {image_path}")

        chosen = np.flatnonzero(values["groups"] != 2)[:CAP]
        return values["centers"][chosen], values["sides"][chosen]


def cell_crops(corrected, centers, sides):
    """Crop context windows with reflection padding and resize to 224 x 224."""
    expanded = F.pad(corrected[None], (112, 112, 112, 112), mode="reflect")
    patches = []
    for (y, x), side in zip(centers.tolist(), sides.tolist(), strict=True):
        y, x, half = y + 112, x + 112, side // 2
        patch = expanded[:, :, y - half : y + half, x - half : x + half]
        patches.append(
            F.interpolate(
                patch, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False
            )
        )
    return torch.cat(patches)


def tiles_at(image, positions):
    """Stack image tiles at the specified top-left coordinates."""
    return torch.stack(
        [image[:, y : y + TILE_SIZE, x : x + TILE_SIZE] for y, x in positions]
    )


def extract(args):
    """Extract aligned cell features and grid or random tile features."""
    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    cache_meta = json.loads((args.candidates.parent / "config.json").read_bytes())
    if cache_meta["manifest_sha256"] != hashlib.sha256(source_bytes).hexdigest():
        raise ValueError("Omnipose cache and source manifest differ")
    origin = {
        row["path"]: (split, i)
        for split, rows in source["splits"].items()
        for i, row in enumerate(rows)
    }
    selected = json.loads(args.manifest.read_bytes())["splits"][args.split]
    paths = np.array([row["path"] for row in selected])
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate images in feature manifest")
    device = torch.device(args.device)
    cv2.setNumThreads(1)
    front = DINOInput().eval().to(device)
    encoder = load_dino(args.weights.resolve(), device)

    offsets = [round(i * (IMAGE_SIZE - TILE_SIZE) / (GRID - 1)) for i in range(GRID)]
    grid_positions = [(y, x) for y in offsets for x in offsets]

    random_positions = (
        np.random.default_rng(20261129).integers(
            0, IMAGE_SIZE - TILE_SIZE + 1, size=(len(paths), 16, 2), dtype=np.int16
        )
        if args.split == "train"
        else None
    )

    instances = np.zeros((len(paths), CAP, WIDTH), dtype=np.float16)

    valid = np.zeros((len(paths), CAP), dtype=bool)
    grid = np.empty((len(paths), WIDTH), dtype=np.float32)
    random_features = (
        np.empty((len(paths), 16, WIDTH), dtype=np.float16)
        if random_positions is not None
        else None
    )

    def encode(patches):

        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            output = encoder(front(patches))
        return F.normalize(output.float(), dim=-1).half().cpu().numpy()

    with torch.inference_mode():
        for i, path in enumerate(paths):
            frame = read_frame(args.images / path)[None].to(device)
            corrected = front.correct_illumination(frame)[0]
            centers, sides = cached_candidates(args.candidates, origin[path], path)
            if len(centers):
                instances[i, : len(centers)] = encode(
                    cell_crops(corrected, centers, sides)
                )
                valid[i, : len(centers)] = True

            grid[i] = encode(tiles_at(corrected, grid_positions)).mean(
                axis=0, dtype=np.float32
            )
            if random_positions is not None:
                random_features[i] = encode(tiles_at(corrected, random_positions[i]))
            if (i + 1) % 128 == 0 or i + 1 == len(paths):
                print(f"{args.split}: {i + 1}/{len(paths)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / f"{args.split}-instances.npz",
        paths=paths,
        instances=instances,
        valid=valid,
    )
    np.savez_compressed(
        args.output / f"{args.split}-grid-tiles.npz", paths=paths, pooled=grid
    )
    if random_positions is not None:
        np.savez_compressed(
            args.output / "train-random-tiles.npz",
            paths=paths,
            tiles=random_features,
            positions=random_positions,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "manifest", "images", "candidates", "weights", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    extract(parser.parse_args())
