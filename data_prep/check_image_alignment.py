"""Check that row i shows the same glomerulus in every image HDF5 (224, 384, 512, 1024 px).

The four files were downloaded separately from the same export. `derive_metadata.py --check` shows that their labels
and metadata follow the export order. This script checks the pixels. For sampled rows, each larger image is resized to
224 px and compared with the 224 file at the same row (matched), the next row (neighbor: usually the same slide)
and a random row. A row passes when the matched pair is the closest of the three.

  python data_prep/check_image_alignment.py data/images_224_new.hdf5 data/images_384_new.hdf5 ... [--n 400]
"""
import argparse
import sys

import h5py
import numpy as np
from PIL import Image


def small(img, size):
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    fails = 0
    with h5py.File(a.reference, "r") as ref:
        n, size = ref["images"].shape[0], ref["images"].shape[1]
        rows = np.sort(rng.choice(n - 1, a.n, replace=False))
        rand = rng.integers(0, n, a.n)
        ref_img = {int(i): ref["images"][i].astype(np.float32) for i in np.unique(np.r_[rows, rows + 1, rand])}
        for path in a.others:
            with h5py.File(path, "r") as f:
                assert f["images"].shape[0] == n, (path, f["images"].shape)
                d_match, d_next, d_rand, win = [], [], [], 0
                for i, r in zip(rows, rand):
                    x = small(f["images"][i], size)
                    m = np.abs(x - ref_img[int(i)]).mean()
                    nb = np.abs(x - ref_img[int(i) + 1]).mean()
                    rd = np.abs(x - ref_img[int(r)]).mean() if r != i else np.inf
                    d_match.append(m); d_next.append(nb); d_rand.append(rd)
                    win += m < nb and m < rd
                ok = win == len(rows)
                fails += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {path}: matched row closest in {win}/{len(rows)} rows; "
                      f"mean |diff| matched {np.mean(d_match):.1f}, next row {np.mean(d_next):.1f}, "
                      f"random row {np.mean([d for d in d_rand if np.isfinite(d)]):.1f} (0-255 scale)")
    sys.exit(int(fails > 0))


if __name__ == "__main__":
    main()
