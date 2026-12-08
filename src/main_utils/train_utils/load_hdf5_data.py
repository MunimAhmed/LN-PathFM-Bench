# src/main_utils/train_utils/load_hdf5_data.py

import logging
import numpy as np
from h5py import File
from typing import Any, Dict, Tuple, Union
from main_utils.train_utils import DataLoadingError

def _read_1d_anywhere(f: File, name: str) -> np.ndarray:
    """
    Read a 1D dataset by:
      - explicit path: 'labels/class' or 'meta/sex'
      - implicit name: searches /labels then /meta
    """
    key = name.strip("/")

    # Explicit path support
    if "/" in key:
        if key not in f:
            raise DataLoadingError(f"Dataset '{name}' not found at path '/{key}'.")
        arr = f[key][:]
        if arr.ndim != 1:
            raise DataLoadingError(f"Expected 1D array for '/{key}', got shape {arr.shape}")
        return arr

    # Implicit search
    if "labels" in f and key in f["labels"]:
        arr = f["labels"][key][:]
    elif "meta" in f and key in f["meta"]:
        arr = f["meta"][key][:]
    else:
        raise DataLoadingError(f"Dataset '{name}' not found under '/labels' or '/meta'.")

    if arr.ndim != 1:
        where = "/labels" if ("labels" in f and key in f["labels"]) else "/meta"
        raise DataLoadingError(f"Expected 1D array for '{where}/{key}', got shape {arr.shape}")

    return arr

def _read_first_existing(f: File, candidates) -> np.ndarray:
    """Try candidates (names or paths) in order; return first that exists."""
    last_err = None
    for c in candidates:
        try:
            return _read_1d_anywhere(f, c)
        except Exception as e:
            last_err = e
    raise DataLoadingError(f"None of the candidates exist: {candidates}. Last error: {last_err}")

def load_hdf5_data(
    config: Any
) -> Tuple[
    np.ndarray,
    Union[np.ndarray, Dict[str, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int
]:
    """
    Loads indices and labels (plus metadata) from HDF5.

    Supports heads that live in either:
      - /labels/<head>
      - /meta/<head>

    Also supports explicit head paths in config, e.g.:
      - 'labels/class'
      - 'meta/sex'
    """
    try:
        with File(config.paths.hdf5_path, "r") as f:
            if "images" not in f:
                raise DataLoadingError("HDF5 must contain 'images' dataset.")
            if "labels" not in f and "meta" not in f:
                raise DataLoadingError("HDF5 must contain at least one of: 'labels' or 'meta' groups.")

            total_samples = f["images"].shape[0]
            all_indices = np.arange(total_samples)

            # -------------------------
            # Load labels / heads
            # -------------------------
            if not getattr(config.model, "multihead", False):
                head = config.model.label  # can be 'class' or 'sex' or 'meta/sex' etc.
                arr = _read_1d_anywhere(f, head)
                if arr.shape[0] != total_samples:
                    raise DataLoadingError(f"Head '{head}' length {arr.shape[0]} != N {total_samples}")
                all_labels = arr
                logging.info(f"[Data Loading] Loaded {total_samples} labels for single-head '{head}'")
            else:
                names = config.multihead.labels  # list of heads or paths
                all_labels = {}
                missing = []
                for n in names:
                    try:
                        arr = _read_1d_anywhere(f, n)
                        if arr.shape[0] != total_samples:
                            raise DataLoadingError(f"Head '{n}' length {arr.shape[0]} != N {total_samples}")
                        all_labels[n] = arr
                    except Exception:
                        missing.append(n)

                if missing:
                    raise DataLoadingError(f"Missing / invalid heads: {missing}")

                logging.info(f"[Data Loading] Loaded {total_samples} samples for multi-head: {names}")

            # -------------------------
            # Load standard metadata outputs (wsi, stain, center)
            # -------------------------
            # WSI: usually /labels/wsi, but allow /meta/wsi too
            all_wsis = _read_first_existing(f, ["labels/wsi", "meta/wsi", "wsi"])

            # Stain: depends on what you stored.
            # If you no longer have numeric /labels/stain, you can use meta/stain_compressed or meta/stain_str codes.
            all_stains = _read_first_existing(
                f,
                ["labels/stain", "meta/stain", "stain", "stain_str"]
            )
            all_stains_compressed = _read_first_existing(
                f,
                ["labels/stain_compressed","meta/stain_compressed", "stain_compressed"]
            )

            # Center: you stored it as codes, often in /meta/center.
            # If not present, fall back to scanner (older files).
            all_centers = _read_first_existing(
                f,
                ["labels/center", "meta/center", "labels/scanner", "meta/scanner", "center", "scanner"]
            )

            all_sexes = _read_first_existing(
                f,
                ["labels/sex", "meta/sex", "sex"]
            )
            all_ages = _read_first_existing(
                f,
                ["labels/age", "meta/age", "age"]
            )
            all_biopsy_ids = _read_first_existing(
                f,
                ["labels/biopsy_id", "meta/biopsy_id", "biopsy_id"]
            )
            all_section_levels = _read_first_existing(
                f,
                ["labels/section_level", "meta/section_level", "section_level"] 
            )

    except FileNotFoundError:
        logging.error(f"[Data Loading] File not found: {config.paths.hdf5_path}")
        raise
    except DataLoadingError:
        raise
    except Exception as e:
        logging.error(f"[Data Loading] Error reading HDF5: {e}", exc_info=True)
        raise DataLoadingError(f"Error reading HDF5 file: {e}") from e

    return (
        all_indices,
        all_labels,
        all_wsis,
        all_biopsy_ids,
        all_stains,
        all_stains_compressed,
        all_centers,
        all_section_levels,
        all_sexes,
        all_ages,
        total_samples,
    )
