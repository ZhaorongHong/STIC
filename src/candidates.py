"""Generate Omnipose candidate coordinates in PHOEBI manifest order."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
import torch

from features import read_frame


HALO_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
OTHER_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
RING_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
MODEL_NAME = "bact_phase_omni"


def profile(gray, mask):
    """Measure contour coverage and local intensity contrast."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return (0.0, 0.0, 0.0)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return (0.0, 0.0, 0.0)
    ellipse = cv2.fitEllipse(contour)
    (_, _), (short, long), _ = ellipse
    if short < 2 or long < 2:
        return (0.0, 0.0, 0.0)
    (cx, cy), (w, h), angle = ellipse
    theta = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    phi = np.deg2rad(angle)
    u, v = (np.cos(theta), np.sin(theta))
    values = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1)

    def sample(scale):
        x = cx + scale * (w / 2 * u * np.cos(phi) - h / 2 * v * np.sin(phi))
        y = cy + scale * (w / 2 * u * np.sin(phi) + h / 2 * v * np.cos(phi))
        return cv2.remap(
            values,
            x.astype(np.float32).reshape(1, -1),
            y.astype(np.float32).reshape(1, -1),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ).ravel()

    inside, edge, outside = (sample(0.65), sample(1.0), sample(1.5))
    response = np.minimum(inside - edge, outside - edge)
    coverage = float((response > 1.0).mean())
    positive = float(np.maximum(response, 0).mean())
    elongation = float(max(w, h) / max(min(w, h), 1))
    return (coverage, positive, elongation)


def radial_features(gray, body):
    """Measure radial intensity and dispersion around a segmented object."""
    points = np.argwhere(body)
    if len(points) < 5:
        return (0.0, 0.0, 0.0)
    cy, cx = points.mean(axis=0)
    yy, xx = np.indices(gray.shape)
    radius = np.hypot(yy - cy, xx - cx)
    value = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    means = []
    for r in range(0, 32, 2):
        zone = (radius >= r) & (radius < r + 2)
        means.append(float(np.median(value[zone])))
    means = np.asarray(means)
    center = float(np.mean(means[:2]))
    surround = float(np.mean(means[8:13]))
    dark = surround - center
    steps = np.diff(means[:13])
    monotone = float((steps >= -0.5).mean())
    diffuse = max(dark, 0) * monotone
    return (dark, monotone, diffuse)


def dark_components(gray):
    """Identify connected dark regions in a local image patch."""
    smoothed = cv2.GaussianBlur(gray, (0, 0), 1)
    background = cv2.GaussianBlur(smoothed, (0, 0), 12)
    delta = background.astype(np.float32) - smoothed.astype(np.float32)
    binary = np.uint8(delta > max(4.0, float(np.quantile(delta, 0.9))))
    count, _, stats, centers = cv2.connectedComponentsWithStats(binary)

    components = [
        centers[k]
        for k in range(1, count)
        if 5 <= stats[k, 4] <= 400
        and abs(centers[k, 0] - 56) <= 40
        and abs(centers[k, 1] - 56) <= 40
    ]
    return np.array(components, dtype=float).reshape(-1, 2)


def regions(labels, gray, limit=32):
    """Filter instances and select candidates in spatially balanced order."""

    areas = np.bincount(labels.ravel())
    quadrants = [[] for _ in range(4)]
    height, width = labels.shape
    for idx, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None or areas[idx] < 20:
            continue
        sy, sx = box
        y = (sy.start + sy.stop) // 2
        x = (sx.start + sx.stop) // 2

        if not (56 <= y < height - 56 and 56 <= x < width - 56):
            continue
        sub = labels[y - 56 : y + 56, x - 56 : x + 56]
        body = (sub == idx).astype(np.uint8)
        halo = cv2.dilate(body, HALO_KERNEL).astype(bool)
        other = cv2.dilate(
            ((sub != 0) & (sub != idx)).astype(np.uint8), OTHER_KERNEL
        ).astype(bool)

        ring = cv2.dilate(body, RING_KERNEL).astype(bool) & ~halo & ~other
        if ring.sum() < 48:
            continue
        patch = gray[y - 56 : y + 56, x - 56 : x + 56]
        coverage, contrast, _ = profile(patch, body)
        boundary = coverage * np.tanh(contrast / 3)
        diffuse = radial_features(patch, body)[2]

        if boundary >= 0.03 or diffuse < 20:
            group = 0
        elif diffuse >= 40 and len(dark_components(patch)) < 2:
            group = 2
        else:
            group = 1

        side = int(
            np.clip(max(sy.stop - sy.start, sx.stop - sx.start) * 1.5 + 32, 112, 224)
        )
        side += side % 2
        quadrant = 2 * (y >= height // 2) + (x >= width // 2)
        quadrants[quadrant].append((int(ring.sum()), y, x, side, group))

    for candidates in quadrants:
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    return [
        candidates[i]
        for i in range(max(map(len, quadrants)))
        for candidates in quadrants
        if i < len(candidates)
    ][:limit]


@torch.inference_mode()
def generate(args):
    """Segment images and cache candidate coordinates with source-manifest checks."""
    if args.model_cache is not None:
        weights = args.model_cache.resolve()
        if not (weights / "bact_phase_omnitorch_0").is_file():
            raise FileNotFoundError(f"Omnipose model weights not found in {weights}")
        os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(weights)
    from cellpose_omni import models

    raw = args.source.read_bytes()
    manifest = json.loads(raw)
    metadata = {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "model": MODEL_NAME}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = args.output.parent / "config.json"
    if config.exists():
        existing = json.loads(config.read_bytes())
        if any(existing.get(k) != v for k, v in metadata.items()):
            raise ValueError("Candidate output belongs to a different source or model")
    else:
        config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    device = torch.device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    model = models.CellposeModel(
        gpu=device.type == "cuda",
        model_type=MODEL_NAME,
        net_avg=False,
        device=device,
        nchan=2,
        nclasses=3,
        dim=2,
        omni=True,
    )
    model.net.eval()
    for split in args.splits:
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        rows = manifest["splits"][split]
        index_list = range(len(rows)) if args.indices is None else args.indices
        for index in index_list:
            image_path = rows[index]["path"]
            path = folder / f"{index:06d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as existing:
                    if existing["path"].item() != image_path:
                        raise ValueError(
                            f"Existing candidate file has wrong image ID: {path}"
                        )
                continue
            rgb = read_frame(args.images / image_path).permute(1, 2, 0).numpy()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

            masks = model.eval(
                gray,
                channels=None,
                diameter=0,
                omni=True,
                net_avg=False,
                tile=True,
                flow_threshold=0,
                verbose=False,
                show_progress=False,
            )[0]
            if np.shape(masks) != gray.shape:
                raise ValueError(f"Unexpected Omnipose mask size: {image_path}")
            chosen = regions(np.asarray(masks, dtype=np.int32), gray)
            centers = np.array(
                [(y, x) for _, y, x, _, _ in chosen], dtype=np.int16
            ).reshape(-1, 2)
            sides = np.array([side for _, _, _, side, _ in chosen], dtype=np.int16)
            groups = np.array([group for _, _, _, _, group in chosen], dtype=np.int8)

            temporary = path.with_suffix(".partial.npz")
            np.savez_compressed(
                temporary, path=image_path, centers=centers, sides=sides, groups=groups
            )
            temporary.replace(path)
            if index % 128 == 0 or index + 1 == len(rows):
                print(split, index + 1, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "images", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--splits",
        choices=("train", "val", "test"),
        nargs="+",
        default=("train", "val", "test"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--model-cache", type=Path, help="Directory containing bact_phase_omnitorch_0."
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        help="Optional source row indices for a small extraction.",
    )
    generate(parser.parse_args())
