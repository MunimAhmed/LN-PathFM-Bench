# src/main_utils/datasets_utils/HDF5Dataset.py

import h5py
import numpy as np
from torch.utils.data import Dataset
from PIL import Image


class HDF5Dataset(Dataset):
    """
    PyTorch Dataset for loading images + multi-head targets from an HDF5 file.

    Supported HDF5 layout (both are allowed):
        /images                    - uint8 images, shape (N, H, W, C)
        /labels/{head_name}        - label heads (e.g., class, wsi)
        /meta/{head_name}          - metadata heads (e.g., stain_compressed, sex, age, ...)

    `label_names` may be:
        - plain head names: "class", "stain_compressed"  (auto-resolves labels->meta)
        - explicit paths:  "labels/class", "meta/stain_compressed"

    Args:
        hdf5_file (str): Path to the .h5/.hdf5 file.
        indices (list[int]): List of sample indices to include.
        transform (callable, optional): torchvision/PIL transform.
        processor (callable, optional): e.g., HF processor returning tensors.
        for_vision (bool): If True, use 'processor' instead of 'transform'.
        cache_in_memory (bool): If True, load all selected samples into RAM at init.
        label_names (list[str]): Names (or paths) of heads to load (must be non-empty).
    """

    def __init__(
        self,
        hdf5_file: str,
        indices: list[int],
        transform=None,
        processor=None,
        for_vision: bool = False,
        cache_in_memory: bool = False,
        label_names: list[str] = None,
    ):
        if not label_names:
            raise ValueError("You must pass at least one head in label_names")

        self.hdf5_file = hdf5_file
        self.indices = indices
        self.transform = transform
        self.processor = processor
        self.for_vision = for_vision
        self.cache_in_memory = cache_in_memory
        self.label_names = list(label_names)

        # Runtime handles (not pickle-safe)
        self.file = None
        self.images = None
        self._head_to_ds = None          # head -> h5py.Dataset
        self._head_to_path = None        # head -> resolved path (for debugging)

        # In-memory cache
        self.cached_data = None

        if self.cache_in_memory:
            self._open_file()
            self._cache_data()
            self.close()  # close after caching

    # ------------------------- HDF5 open/resolve -------------------------

    def _open_file(self):
        """Open HDF5 and resolve requested heads from /labels and/or /meta."""
        if self.file is not None:
            return

        self.file = h5py.File(self.hdf5_file, "r", libver="latest", swmr=True)

        if "images" not in self.file:
            raise KeyError(f"Missing required dataset '/images' in {self.hdf5_file}")

        self.images = self.file["images"]

        labels_group = self.file.get("labels", None)
        meta_group = self.file.get("meta", None)

        self._head_to_ds = {}
        self._head_to_path = {}

        missing = []

        for head in self.label_names:
            ds, path = self._resolve_head_dataset(head, labels_group, meta_group)
            if ds is None:
                missing.append(head)
            else:
                self._head_to_ds[head] = ds
                self._head_to_path[head] = path

        if missing:
            labels_keys = list(labels_group.keys()) if labels_group is not None else []
            meta_keys = list(meta_group.keys()) if meta_group is not None else []
            raise KeyError(
                "Some requested heads were not found in the HDF5.\n"
                f"Missing: {missing}\n"
                f"Available under /labels: {labels_keys}\n"
                f"Available under /meta:   {meta_keys}\n"
                "Tip: you can also pass explicit paths like 'meta/stain_compressed'."
            )

    def _resolve_head_dataset(self, head, labels_group, meta_group):
        """
        Resolve a head name to a dataset handle.
        Priority:
          1) explicit path 'labels/x' or 'meta/x' or any valid HDF5 path
          2) /labels/{head}
          3) /meta/{head}
        """
        # Explicit path support: "labels/class", "meta/stain_compressed", "/meta/age", etc.
        if "/" in head:
            path = head if head.startswith("/") else "/" + head
            if path in self.file:
                return self.file[path], path
            return None, None

        # Auto-resolve: prefer /labels then /meta
        if labels_group is not None and head in labels_group:
            return labels_group[head], f"/labels/{head}"
        if meta_group is not None and head in meta_group:
            return meta_group[head], f"/meta/{head}"

        return None, None

    # ------------------------- caching -------------------------

    def _cache_data(self):
        """Load all selected (image, labels) pairs into memory."""
        print("Caching HDF5 into memory...")
        self.cached_data = []

        # `self.indices` contains the *actual* indices in the HDF5
        for actual_idx in self.indices:
            img_np = self.images[actual_idx]  # uint8 HWC
            lbl = {h: self._read_value(self._head_to_ds[h], actual_idx) for h in self.label_names}
            self.cached_data.append((img_np, lbl))

        print("Cache complete.")

    @staticmethod
    def _read_value(ds: h5py.Dataset, idx: int):
        """
        Read ds[idx] and normalize scalars to Python types.
        This helps default_collate produce int64 for ints by default.
        """
        v = ds[idx]
        # h5py returns numpy scalars/arrays; normalize scalars to python
        if isinstance(v, np.ndarray):
            return v
        # numpy scalar (np.int32, np.int64, np.float32, etc.)
        if hasattr(v, "item"):
            return v.item()
        return v

    # ------------------------- Dataset API -------------------------

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        # idx is position inside self.indices
        if self.cache_in_memory:
            img_np, lbl = self.cached_data[idx]
        else:
            if self.file is None:
                self._open_file()
            actual_idx = self.indices[idx]
            img_np = self.images[actual_idx]
            lbl = {h: self._read_value(self._head_to_ds[h], actual_idx) for h in self.label_names}

        img = Image.fromarray(img_np.astype("uint8"), "RGB")

        if self.for_vision and self.processor is not None:
            img = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        elif self.transform is not None:
            img = self.transform(img)

        return img, lbl

    # ------------------------- lifecycle / multiprocessing -------------------------

    def close(self):
        if getattr(self, "file", None) is not None:
            try:
                self.file.close()
            finally:
                self.file = None
                self.images = None
                self._head_to_ds = None
                self._head_to_path = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        # Drop HDF5 handles for safe pickling
        state["file"] = None
        state["images"] = None
        state["_head_to_ds"] = None
        state["_head_to_path"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Re-open in worker processes if not caching
        if not self.cache_in_memory:
            self._open_file()
