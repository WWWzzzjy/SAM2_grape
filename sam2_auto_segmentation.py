"""SAM2 automatic segmentation for hyperspectral pseudo-RGB images.

This module implements the 3.2.1 SAM2 automatic segmentation stage:
HSI cube -> pseudo RGB -> SAM2 segment-everything -> candidate masks.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


ENVI_DTYPE_MAP = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    5: np.float64,
    6: np.complex64,
    9: np.complex128,
    12: np.uint16,
    13: np.uint32,
    14: np.int64,
    15: np.uint64,
}


def load_hsi_data(hsi_path: str | Path, wavelength_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a H x W x B hyperspectral cube and its wavelengths.

    Supported inputs:
    - ``.npy`` / ``.npz`` HSI arrays plus ``.npy`` / ``.npz`` / ``.txt`` /
      ``.csv`` / ENVI ``.hdr`` wavelengths.
    - ENVI raw data such as ``.dat`` plus its paired ``.hdr`` header.

    Returns:
        (hsi, wavelengths_nm)
    """

    hsi_path = Path(hsi_path)
    wavelength_path = Path(wavelength_path)
    _require_file(hsi_path, "HSI data")
    _require_file(wavelength_path, "wavelength/header")

    if hsi_path.suffix.lower() in {".npy", ".npz"}:
        hsi = _load_numpy_array(hsi_path, preferred_keys=("hsi", "cube", "data"))
        wavelengths = _load_wavelengths(wavelength_path)
    else:
        if wavelength_path.suffix.lower() != ".hdr":
            raise ValueError(
                "Raw hyperspectral data requires an ENVI .hdr file as wavelength_path "
                f"to determine shape/interleave/dtype, got: {wavelength_path}"
            )
        header = _parse_envi_header(wavelength_path)
        hsi = _load_envi_data(hsi_path, header)
        wavelengths = _wavelengths_from_envi_header(header)

    if hsi.ndim != 3:
        raise ValueError(
            f"HSI data must be a 3D array with shape H x W x B, got shape {hsi.shape} from {hsi_path}"
        )

    wavelengths = np.asarray(wavelengths, dtype=np.float64).reshape(-1)
    if wavelengths.ndim != 1:
        raise ValueError(f"wavelengths must be one-dimensional, got shape {wavelengths.shape}")
    if not np.all(np.isfinite(wavelengths)):
        raise ValueError("wavelengths contain NaN or infinite values")

    bands = hsi.shape[2]
    if len(wavelengths) != bands:
        raise ValueError(
            "wavelength length must match the spectral band count: "
            f"len(wavelengths)={len(wavelengths)}, B={bands}"
        )

    return hsi, wavelengths


def make_true_color_rgb(
    hsi: np.ndarray,
    wavelengths: Sequence[float],
    r_nm: float = 630,
    g_nm: float = 530,
    b_nm: float = 470,
    percentile_clip: Tuple[float, float] = (1, 99),
) -> Tuple[np.ndarray, Dict[str, Dict[str, float | int]]]:
    """Build a true-color pseudo RGB image by nearest wavelength bands."""

    _validate_hsi_cube(hsi)
    wavelengths_arr = np.asarray(wavelengths, dtype=np.float64).reshape(-1)
    if len(wavelengths_arr) != hsi.shape[2]:
        raise ValueError(
            f"wavelength length ({len(wavelengths_arr)}) does not match HSI bands ({hsi.shape[2]})"
        )

    targets = {"r": r_nm, "g": g_nm, "b": b_nm}
    selected: Dict[str, Dict[str, float | int]] = {}
    channels = []
    for name, target_nm in targets.items():
        band_idx = _nearest_band_index(wavelengths_arr, target_nm)
        selected[name] = {
            "band_index": int(band_idx),
            "wavelength_nm": float(wavelengths_arr[band_idx]),
            "target_nm": float(target_nm),
        }
        channels.append(_scale_to_uint8(hsi[:, :, band_idx], percentile_clip))

    rgb = np.stack(channels, axis=-1).astype(np.uint8, copy=False)
    return rgb, selected


def make_pca_rgb(
    hsi: np.ndarray,
    n_components: int = 3,
    standardize: bool = True,
    percentile_clip: Tuple[float, float] = (1, 99),
) -> Tuple[np.ndarray, List[float]]:
    """Build a pseudo RGB image from the first three PCA components."""

    _validate_hsi_cube(hsi)
    if n_components < 3:
        raise ValueError(f"n_components must be at least 3 to form RGB, got {n_components}")
    if hsi.shape[2] < 3:
        raise ValueError(f"HSI data must contain at least 3 spectral bands, got {hsi.shape[2]}")

    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError(
            "make_pca_rgb requires scikit-learn. Install it with: pip install scikit-learn"
        ) from exc

    height, width, bands = hsi.shape
    spectra = np.asarray(hsi, dtype=np.float64).reshape(-1, bands)

    if not np.all(np.isfinite(spectra)):
        raise ValueError("HSI data contains NaN or infinite values; PCA cannot be fitted safely")

    if standardize:
        spectra_for_pca = StandardScaler().fit_transform(spectra)
    else:
        spectra_for_pca = spectra

    pca = PCA(n_components=n_components, svd_solver="arpack", random_state=0)
    scores = pca.fit_transform(spectra_for_pca)

    rgb_channels = [
        _scale_to_uint8(scores[:, idx].reshape(height, width), percentile_clip) for idx in range(3)
    ]
    rgb = np.stack(rgb_channels, axis=-1).astype(np.uint8, copy=False)
    return rgb, [float(x) for x in pca.explained_variance_ratio_[:3]]


def run_sam2_auto_mask(
    image_rgb: np.ndarray,
    sam2_checkpoint: str | Path,
    model_cfg: str | Path,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.88,
    stability_score_thresh: float = 0.95,
    min_mask_region_area: int = 100,
    device: Optional[str] = None,
    **generator_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Run SAM2 segment-everything automatic mask generation."""

    _validate_rgb_image(image_rgb)
    if points_per_side <= 0:
        raise ValueError(f"points_per_side must be positive, got {points_per_side}")

    checkpoint = Path(sam2_checkpoint)
    _require_file(checkpoint, "SAM2 checkpoint")
    model_cfg_str = str(model_cfg)

    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
    except ImportError as exc:
        raise ImportError(
            "SAM2 is not importable. Install the official SAM2 package and make sure "
            "`sam2.automatic_mask_generator` is available."
        ) from exc

    selected_device = device or _select_torch_device()
    sam2_model = build_sam2(model_cfg_str, str(checkpoint), device=selected_device)

    mask_generator_params = {
        "points_per_side": points_per_side,
        "pred_iou_thresh": pred_iou_thresh,
        "stability_score_thresh": stability_score_thresh,
        "min_mask_region_area": min_mask_region_area,
        "output_mode": "binary_mask",
    }
    mask_generator_params.update(generator_kwargs)

    try:
        mask_generator = SAM2AutomaticMaskGenerator(sam2_model, **mask_generator_params)
    except TypeError as exc:
        raise TypeError(
            "Failed to initialize SAM2AutomaticMaskGenerator with the provided parameters. "
            "Please check that your SAM2 version supports segment-everything automatic masks."
        ) from exc

    masks = mask_generator.generate(np.ascontiguousarray(image_rgb))
    return _normalize_sam2_masks(masks, image_rgb.shape[:2])


def visualize_masks(
    image_rgb: np.ndarray,
    masks: Sequence[Mapping[str, Any]],
    save_path: str | Path,
    draw_bbox: bool = False,
    alpha: float = 0.45,
) -> None:
    """Overlay candidate masks on RGB image and save a PNG visualization."""

    _validate_rgb_image(image_rgb)
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image, ImageDraw = _get_pil()

    overlay = image_rgb.astype(np.float32, copy=True)
    drawable_masks = sorted(
        enumerate(masks),
        key=lambda item: float(item[1].get("area", 0) or 0),
        reverse=True,
    )

    for display_idx, (_, mask_record) in enumerate(drawable_masks):
        segmentation = mask_record.get("segmentation")
        if segmentation is None:
            continue
        mask = np.asarray(segmentation, dtype=bool)
        if mask.shape != image_rgb.shape[:2]:
            continue
        color = np.asarray(_color_for_index(display_idx), dtype=np.float32)
        overlay[mask] = overlay[mask] * (1.0 - alpha) + color * alpha

    image = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    if draw_bbox:
        draw = ImageDraw.Draw(image)
        for display_idx, (_, mask_record) in enumerate(drawable_masks):
            bbox = mask_record.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue
            x, y, w, h = [float(v) for v in bbox]
            color = tuple(_color_for_index(display_idx))
            draw.rectangle([x, y, x + w, y + h], outline=color, width=2)

    image.save(save_path)


def run_ablation_experiments(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Run the four required RGB-mode and points-per-side ablations."""

    required = ["hsi_path", "wavelength_path", "sam2_checkpoint", "model_cfg", "output_dir"]
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"run_ablation_experiments missing required config keys: {missing}")

    hsi, wavelengths = load_hsi_data(config["hsi_path"], config["wavelength_path"])
    output_dir = Path(config["output_dir"])
    experiments = [
        ("true_color", 32),
        ("true_color", 64),
        ("pca_rgb", 32),
        ("pca_rgb", 64),
    ]

    rgb_cache: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
    results = []
    for rgb_mode, points_per_side in experiments:
        if rgb_mode not in rgb_cache:
            rgb_cache[rgb_mode] = _make_rgb_for_mode(hsi, wavelengths, rgb_mode, config)

        rgb, rgb_metadata = rgb_cache[rgb_mode]
        experiment_dir = output_dir / f"{rgb_mode}_pps{points_per_side}"
        experiment_result = run_single_experiment(
            image_rgb=rgb,
            rgb_mode=rgb_mode,
            rgb_metadata=rgb_metadata,
            config=config,
            points_per_side=points_per_side,
            output_dir=experiment_dir,
        )
        results.append(experiment_result)

    return results


def run_single_experiment(
    image_rgb: np.ndarray,
    rgb_mode: str,
    rgb_metadata: Mapping[str, Any],
    config: Mapping[str, Any],
    points_per_side: Optional[int] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run SAM2 for one prepared RGB image and save all required artifacts."""

    pps = int(points_per_side if points_per_side is not None else config.get("points_per_side", 32))
    experiment_dir = Path(output_dir or config["output_dir"])
    experiment_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = experiment_dir / "rgb.png"
    masks_path = experiment_dir / "masks.pkl"
    summary_path = experiment_dir / "masks_summary.csv"
    overlay_path = experiment_dir / "overlay.png"
    config_path = experiment_dir / "config.json"

    Image, _ = _get_pil()
    Image.fromarray(image_rgb).save(rgb_path)

    masks = run_sam2_auto_mask(
        image_rgb=image_rgb,
        sam2_checkpoint=config["sam2_checkpoint"],
        model_cfg=config["model_cfg"],
        points_per_side=pps,
        pred_iou_thresh=float(config.get("pred_iou_thresh", 0.88)),
        stability_score_thresh=float(config.get("stability_score_thresh", 0.95)),
        min_mask_region_area=int(config.get("min_mask_region_area", 100)),
        device=config.get("device"),
    )

    save_masks_pickle(masks, masks_path)
    save_masks_summary_csv(masks, summary_path)
    visualize_masks(
        image_rgb,
        masks,
        overlay_path,
        draw_bbox=bool(config.get("draw_bbox", False)),
        alpha=float(config.get("overlay_alpha", 0.45)),
    )

    experiment_config = _build_experiment_config(
        config=config,
        rgb_mode=rgb_mode,
        rgb_metadata=rgb_metadata,
        points_per_side=pps,
        image_rgb=image_rgb,
        num_masks=len(masks),
    )
    write_json(experiment_config, config_path)

    return {
        "output_dir": str(experiment_dir),
        "rgb_path": str(rgb_path),
        "masks_path": str(masks_path),
        "summary_path": str(summary_path),
        "overlay_path": str(overlay_path),
        "config_path": str(config_path),
        "num_masks": len(masks),
    }


def run_single_from_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Load one HSI sample, generate one RGB mode, and run SAM2 once."""

    required = ["hsi_path", "wavelength_path", "sam2_checkpoint", "model_cfg", "output_dir"]
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"run_single_from_config missing required config keys: {missing}")

    hsi, wavelengths = load_hsi_data(config["hsi_path"], config["wavelength_path"])
    rgb_mode = str(config.get("rgb_mode", "true_color"))
    rgb, rgb_metadata = _make_rgb_for_mode(hsi, wavelengths, rgb_mode, config)
    return run_single_experiment(
        image_rgb=rgb,
        rgb_mode=rgb_mode,
        rgb_metadata=rgb_metadata,
        config=config,
        points_per_side=int(config.get("points_per_side", 32)),
        output_dir=config["output_dir"],
    )


def save_masks_pickle(masks: Sequence[Mapping[str, Any]], save_path: str | Path) -> None:
    """Save the complete SAM2 mask list for downstream modules."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(list(masks), f, protocol=pickle.HIGHEST_PROTOCOL)


def save_masks_summary_csv(masks: Sequence[Mapping[str, Any]], save_path: str | Path) -> None:
    """Save compact mask metadata as CSV."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mask_id",
                "area",
                "bbox_x",
                "bbox_y",
                "bbox_w",
                "bbox_h",
                "predicted_iou",
                "stability_score",
            ],
        )
        writer.writeheader()
        for mask_id, mask in enumerate(masks):
            bbox = mask.get("bbox") or [None, None, None, None]
            bbox = list(bbox)[:4] + [None] * max(0, 4 - len(bbox))
            writer.writerow(
                {
                    "mask_id": mask_id,
                    "area": _csv_scalar(mask.get("area")),
                    "bbox_x": _csv_scalar(bbox[0]),
                    "bbox_y": _csv_scalar(bbox[1]),
                    "bbox_w": _csv_scalar(bbox[2]),
                    "bbox_h": _csv_scalar(bbox[3]),
                    "predicted_iou": _csv_scalar(mask.get("predicted_iou")),
                    "stability_score": _csv_scalar(mask.get("stability_score")),
                }
            )


def write_json(data: Mapping[str, Any], save_path: str | Path) -> None:
    """Write JSON with numpy scalar/array conversion."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(_to_builtin(data), f, indent=2, ensure_ascii=False)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate hyperspectral pseudo-RGB images and run SAM2 automatic segmentation."
    )
    parser.add_argument("--hsi_path", required=True, help="Path to HSI cube (.npy/.npz/.dat).")
    parser.add_argument(
        "--wavelength_path",
        required=True,
        help="Path to wavelengths (.npy/.npz/.txt/.csv) or ENVI .hdr header.",
    )
    parser.add_argument("--sam2_checkpoint", required=True, help="Path to SAM2 checkpoint.")
    parser.add_argument("--model_cfg", required=True, help="SAM2 model config path or config name.")
    parser.add_argument("--output_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--rgb_mode",
        choices=("true_color", "pca_rgb"),
        default="true_color",
        help="RGB synthesis mode for a single run.",
    )
    parser.add_argument(
        "--run_ablation",
        action="store_true",
        help="Run true_color/pca_rgb with points_per_side 32 and 64.",
    )
    parser.add_argument("--points_per_side", type=int, default=32)
    parser.add_argument("--pred_iou_thresh", type=float, default=0.88)
    parser.add_argument("--stability_score_thresh", type=float, default=0.95)
    parser.add_argument("--min_mask_region_area", type=int, default=100)
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda, mps, cpu.")
    parser.add_argument("--draw_bbox", action="store_true", help="Draw bounding boxes on overlay.png.")
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--r_nm", type=float, default=630)
    parser.add_argument("--g_nm", type=float, default=530)
    parser.add_argument("--b_nm", type=float, default=470)
    parser.add_argument(
        "--pca_no_standardize",
        action="store_true",
        help="Disable StandardScaler before PCA.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = vars(args)
    config["pca_standardize"] = not config.pop("pca_no_standardize")

    if args.run_ablation:
        results = run_ablation_experiments(config)
    else:
        results = [run_single_from_config(config)]

    print(json.dumps(_to_builtin(results), indent=2, ensure_ascii=False))


def _require_file(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} file does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{name} path is not a file: {path}")


def _load_numpy_array(path: Path, preferred_keys: Sequence[str]) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            for key in preferred_keys:
                if key in loaded.files:
                    return np.asarray(loaded[key])
            if len(loaded.files) == 1:
                return np.asarray(loaded[loaded.files[0]])
            raise ValueError(
                f"{path} contains multiple arrays {loaded.files}; expected one of {preferred_keys}"
            )
        finally:
            loaded.close()
    return np.asarray(loaded)


def _load_wavelengths(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".npy", ".npz"}:
        return _load_numpy_array(path, preferred_keys=("wavelengths", "wavelength", "bands"))
    if suffix == ".hdr":
        return _wavelengths_from_envi_header(_parse_envi_header(path))
    if suffix in {".txt", ".csv"}:
        try:
            return np.loadtxt(path, delimiter="," if suffix == ".csv" else None)
        except ValueError:
            return np.genfromtxt(path, delimiter=",")
    raise ValueError(
        f"Unsupported wavelength file format: {path}. Use .npy, .npz, .txt, .csv, or .hdr."
    )


def _parse_envi_header(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]
    if not lines or lines[0].lower() != "envi":
        raise ValueError(f"{path} does not look like an ENVI header")

    header: Dict[str, Any] = {}
    idx = 1
    while idx < len(lines):
        line = lines[idx]
        if "=" not in line:
            idx += 1
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        key = key.lower()
        if value.startswith("{") and not value.endswith("}"):
            values = [value]
            idx += 1
            while idx < len(lines):
                values.append(lines[idx])
                if lines[idx].endswith("}"):
                    break
                idx += 1
            value = " ".join(values)
        header[key] = _parse_envi_value(value)
        idx += 1

    for key in ("samples", "lines", "bands", "data type", "interleave"):
        if key not in header:
            raise ValueError(f"ENVI header {path} is missing required field: {key}")
    return header


def _parse_envi_value(value: str) -> Any:
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        parts = [part.strip() for part in inner.split(",") if part.strip()]
        parsed_parts = []
        for part in parts:
            try:
                parsed_parts.append(float(part))
            except ValueError:
                parsed_parts.append(part)
        return parsed_parts
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _load_envi_data(data_path: Path, header: Mapping[str, Any]) -> np.ndarray:
    samples = int(header["samples"])
    lines = int(header["lines"])
    bands = int(header["bands"])
    dtype_code = int(header["data type"])
    if dtype_code not in ENVI_DTYPE_MAP:
        raise ValueError(f"Unsupported ENVI data type code: {dtype_code}")

    dtype = np.dtype(ENVI_DTYPE_MAP[dtype_code])
    byte_order = int(header.get("byte order", 0))
    if byte_order == 0:
        dtype = dtype.newbyteorder("<")
    elif byte_order == 1:
        dtype = dtype.newbyteorder(">")
    else:
        raise ValueError(f"Unsupported ENVI byte order: {byte_order}")

    header_offset = int(header.get("header offset", 0))
    expected_bytes = header_offset + samples * lines * bands * dtype.itemsize
    actual_bytes = data_path.stat().st_size
    if actual_bytes < expected_bytes:
        raise ValueError(
            f"ENVI data file is smaller than expected: {actual_bytes} bytes < {expected_bytes} bytes"
        )

    interleave = str(header["interleave"]).lower()
    if interleave == "bsq":
        raw_shape = (bands, lines, samples)
        transpose_order = (1, 2, 0)
    elif interleave == "bil":
        raw_shape = (lines, bands, samples)
        transpose_order = (0, 2, 1)
    elif interleave == "bip":
        raw_shape = (lines, samples, bands)
        transpose_order = None
    else:
        raise ValueError(f"Unsupported ENVI interleave: {interleave}")

    cube = np.memmap(data_path, dtype=dtype, mode="r", offset=header_offset, shape=raw_shape)
    if transpose_order is None:
        return cube
    return np.transpose(cube, transpose_order)


def _wavelengths_from_envi_header(header: Mapping[str, Any]) -> np.ndarray:
    if "wavelength" not in header:
        raise ValueError("ENVI header does not contain a wavelength field")

    wavelengths = np.asarray(header["wavelength"], dtype=np.float64)
    units = str(header.get("wavelength units", "")).strip().lower()
    if units in {"um", "micrometer", "micrometers", "micron", "microns", "µm"}:
        if np.nanmax(wavelengths) <= 20:
            wavelengths = wavelengths * 1000.0
    return wavelengths


def _validate_hsi_cube(hsi: np.ndarray) -> None:
    if not isinstance(hsi, np.ndarray):
        raise TypeError(f"hsi must be a numpy array, got {type(hsi)!r}")
    if hsi.ndim != 3:
        raise ValueError(f"hsi must have shape H x W x B, got {hsi.shape}")
    if min(hsi.shape) <= 0:
        raise ValueError(f"hsi has invalid empty dimension: {hsi.shape}")


def _validate_rgb_image(image_rgb: np.ndarray) -> None:
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError(f"image_rgb must be a numpy array, got {type(image_rgb)!r}")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"image_rgb must have shape H x W x 3, got {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        raise ValueError(f"image_rgb must be uint8, got {image_rgb.dtype}")


def _nearest_band_index(wavelengths: np.ndarray, target_nm: float) -> int:
    return int(np.argmin(np.abs(wavelengths - target_nm)))


def _scale_to_uint8(
    image: np.ndarray,
    percentile_clip: Tuple[float, float] = (1, 99),
) -> np.ndarray:
    low_pct, high_pct = percentile_clip
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError(f"percentile_clip must satisfy 0 <= low < high <= 100, got {percentile_clip}")

    arr = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        raise ValueError("Cannot normalize an image channel with no finite values")

    low, high = np.percentile(arr[finite], [low_pct, high_pct])
    if high <= low:
        low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)

    arr = np.nan_to_num(arr, nan=low, posinf=high, neginf=low)
    arr = np.clip((arr - low) / (high - low), 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _make_rgb_for_mode(
    hsi: np.ndarray,
    wavelengths: np.ndarray,
    rgb_mode: str,
    config: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if rgb_mode == "true_color":
        rgb, selected = make_true_color_rgb(
            hsi,
            wavelengths,
            r_nm=float(config.get("r_nm", 630)),
            g_nm=float(config.get("g_nm", 530)),
            b_nm=float(config.get("b_nm", 470)),
            percentile_clip=tuple(config.get("percentile_clip", (1, 99))),  # type: ignore[arg-type]
        )
        return rgb, {"selected_wavelengths": selected}

    if rgb_mode == "pca_rgb":
        rgb, explained = make_pca_rgb(
            hsi,
            n_components=3,
            standardize=bool(config.get("pca_standardize", True)),
            percentile_clip=tuple(config.get("percentile_clip", (1, 99))),  # type: ignore[arg-type]
        )
        return rgb, {"pca_explained_variance_ratio": explained}

    raise ValueError(f"Unsupported rgb_mode: {rgb_mode}. Use 'true_color' or 'pca_rgb'.")


def _select_torch_device() -> str:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("run_sam2_auto_mask requires torch because SAM2 runs on PyTorch") from exc

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_pil() -> Tuple[Any, Any]:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError(
            "Saving PNG images requires Pillow. Install it with: pip install pillow"
        ) from exc
    return Image, ImageDraw


def _normalize_sam2_masks(
    masks: Iterable[MutableMapping[str, Any]],
    expected_hw: Tuple[int, int],
) -> List[Dict[str, Any]]:
    normalized = []
    for idx, mask in enumerate(masks):
        if "segmentation" not in mask:
            raise ValueError(f"SAM2 mask #{idx} does not contain the required 'segmentation' key")

        segmentation = np.asarray(mask["segmentation"], dtype=bool)
        if segmentation.shape != expected_hw:
            raise ValueError(
                f"SAM2 mask #{idx} has segmentation shape {segmentation.shape}, expected {expected_hw}"
            )

        record = dict(mask)
        record["segmentation"] = segmentation
        if "area" not in record or record["area"] is None:
            record["area"] = int(segmentation.sum())
        if "bbox" in record and record["bbox"] is not None:
            record["bbox"] = [float(x) for x in record["bbox"]]
        normalized.append(record)
    return normalized


def _build_experiment_config(
    config: Mapping[str, Any],
    rgb_mode: str,
    rgb_metadata: Mapping[str, Any],
    points_per_side: int,
    image_rgb: np.ndarray,
    num_masks: int,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "hsi_path": str(config["hsi_path"]),
        "wavelength_path": str(config["wavelength_path"]),
        "rgb_mode": rgb_mode,
        "sam2_checkpoint": str(config["sam2_checkpoint"]),
        "model_cfg": str(config["model_cfg"]),
        "points_per_side": int(points_per_side),
        "pred_iou_thresh": float(config.get("pred_iou_thresh", 0.88)),
        "stability_score_thresh": float(config.get("stability_score_thresh", 0.95)),
        "min_mask_region_area": int(config.get("min_mask_region_area", 100)),
        "image_shape": list(image_rgb.shape),
        "num_masks": int(num_masks),
    }
    if config.get("device"):
        record["device"] = str(config["device"])
    record.update(dict(rgb_metadata))
    return record


def _color_for_index(index: int) -> Tuple[int, int, int]:
    import colorsys

    hue = (0.618033988749895 * (index + 1)) % 1.0
    saturation = 0.65
    value = 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
    return int(red * 255), int(green * 255), int(blue * 255)


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def _csv_scalar(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return json.dumps(_to_builtin(value), ensure_ascii=False)
    return value


if __name__ == "__main__":
    main()
