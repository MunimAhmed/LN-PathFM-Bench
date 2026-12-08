"""Working copies of the multi-resolution crops for the input-resolution study.

The source files hold the same 9,674 glomeruli as the 224-px file (data/images_224_new.hdf5), but their image
datasets are LZF-compressed in chunks of 128 images: reading one image decompresses ~128
images. Training reads single images in random order, so each variant is rewritten here
with one image per chunk (uncompressed). Labels, meta and meta_vocab are copied unchanged.

Variants ($LNPFM_DATA/resolution/<name>.h5):
  r384, r512, r1024   lossless copies of images_{384,512,1024}_new.hdf5 (pixel-equal, verified)
  up512               control C1: the 224 crops upsampled to 512 (bilinear, cv2.INTER_LINEAR)
  r224b               control C2: the 1024 crops downsampled to 224 (area, cv2.INTER_AREA)

    python -m resolution.prepare_data [--only r384 ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from resolution.common import DATA_DIR, SOURCE_224, SOURCE_BY_SIZE, VARIANTS

BLOCK = 128
META_KEYS = ("labels/class", "labels/wsi", "meta/biopsy_id", "meta/center", "meta/stain_compressed",
             "meta/stain_str", "meta/section_level", "meta/age", "meta/sex")


def _resize_block(block: np.ndarray, size: int, interp: int) -> np.ndarray:
    return np.stack([cv2.resize(im, (size, size), interpolation=interp) for im in block])


def build(name: str) -> dict:
    spec = VARIANTS[name]
    src_path = SOURCE_224 if spec["source"] == 224 else SOURCE_BY_SIZE[spec["source"]]
    out = DATA_DIR / f"{name}.h5"
    tmp = out.with_suffix(".h5.tmp")
    size = spec["size"]
    t0 = time.time()
    with h5py.File(src_path, "r") as src, h5py.File(SOURCE_224, "r") as ref:
        n = src["images"].shape[0]
        assert n == ref["images"].shape[0] == 9674, n
        for k in META_KEYS:                                       # row alignment with the 224 benchmark file
            assert np.array_equal(src[k][:], ref[k][:]), f"{name}: {k} differs from the 224 file"
        with h5py.File(tmp, "w") as dst:
            dst.attrs["source"] = str(src_path)
            dst.attrs["transform"] = spec["transform"]
            dst.attrs["protocol"] = "input-resolution study"
            img = dst.create_dataset("images", shape=(n, size, size, 3), dtype="uint8", chunks=(1, size, size, 3))
            for g in ("labels", "meta", "meta_vocab"):
                src.copy(src[g], dst, name=g)
            diff_sum, diff_max = 0.0, 0
            for s in range(0, n, BLOCK):
                block = src["images"][s:s + BLOCK]
                if spec["transform"] == "copy":
                    new = block
                elif spec["transform"] == "upsample_linear":
                    new = _resize_block(block, size, cv2.INTER_LINEAR)
                elif spec["transform"] == "downsample_area":
                    new = _resize_block(block, size, cv2.INTER_AREA)
                    orig = ref["images"][s:s + BLOCK].astype(np.int16)
                    d = np.abs(new.astype(np.int16) - orig)
                    diff_sum += float(d.sum()); diff_max = max(diff_max, int(d.max()))
                else:
                    raise ValueError(spec["transform"])
                img[s:s + len(new)] = new
            # verification pass (re-read from the new file)
            for s in range(0, n, BLOCK):
                got = img[s:s + BLOCK]
                if spec["transform"] == "copy":
                    assert np.array_equal(got, src["images"][s:s + BLOCK]), f"{name}: pixel mismatch at {s}"
                else:
                    assert got.shape[1:] == (size, size, 3)
    tmp.rename(out)
    rec = {"name": name, "file": str(out), "source": str(src_path), "size": size, "transform": spec["transform"],
           "n_images": n, "seconds": round(time.time() - t0, 1),
           "label_sha256": hashlib.sha256(h5py.File(out, "r")["labels/class"][:].tobytes()).hexdigest()}
    if spec["transform"] == "downsample_area":
        rec["mean_abs_diff_vs_original_224"] = diff_sum / (n * size * size * 3)
        rec["max_abs_diff_vs_original_224"] = diff_max
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(VARIANTS), default=None)
    a = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in a.only or sorted(VARIANTS):
        rec_path = DATA_DIR / f"{name}.manifest.json"       # one record per variant (jobs run in parallel)
        if (DATA_DIR / f"{name}.h5").exists() and rec_path.exists():
            print("exists", name); continue
        rec = build(name)
        rec_path.write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec))


if __name__ == "__main__":
    main()
