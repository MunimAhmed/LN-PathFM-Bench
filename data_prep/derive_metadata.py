"""Per-crop metadata of the benchmark image HDF5, derived from the Labelbox export.

`create_hdf5.py` writes the images and `labels/{class,wsi}` but not the `meta/` and `meta_vocab/` groups the
benchmark reads (`meta/biopsy_id` defines every split). The original script that added them is not
available; this module is a reconstruction. It derives the same fields from the export's slide file names,
with the same crop filtering and order as `create_hdf5.py`. `--check` shows that it reproduces the original file
exactly, field by field (see data/README.md).

  meta/biopsy_id        case name parsed from the slide name; integer code = first-seen order in the export
  meta/center           A = "C"/"NC" ndpi slides, B = KAMBHAM svs slides, C = CHANG tif slides
  meta/stain_str        stain token of the slide name (pas, he, evg, masg, jones, ms, tri, mge; first-seen order)
  meta/stain_compressed pas / he / tri (evg, masg, mge, tri) / jones (jones, ms)
  meta/section_level    section number in the slide name (-1 where the name has none)
  meta/age, meta/sex    per-biopsy clinical values; NOT in the export. They are read from a controlled clinical
                        table (--clinical), one row per biopsy: biopsy,age,sex

Usage (compute node):
  python data_prep/derive_metadata.py --export export.ndjson --check data/images_224_new.hdf5
  python data_prep/derive_metadata.py --export ... --clinical data/controlled/biopsy_clinical.csv \
      --write-meta data/images_224_new.hdf5        # an HDF5 just written by create_hdf5.py (no meta group yet)
  python data_prep/derive_metadata.py --export ... --extract-clinical data/images_224_new.hdf5 \
      --clinical data/controlled/biopsy_clinical.csv   # recover the clinical table from an existing HDF5

Outputs contain case names, ages and sexes: keep them in data/ (git-ignored, controlled access).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_KEY = "cl2g9y96l00yc0z7pauqha415"        # Labelbox project of the glomerulus labels
CLASS = {"No Proliferation": 0, "Proliferation": 1}
STAIN_TOKENS = ("pas", "he", "evg", "masg", "jones", "ms", "tri", "mge")
COMPRESSED = {"pas": "pas", "he": "he", "evg": "tri", "masg": "tri", "mge": "tri", "tri": "tri",
              "jones": "jones", "ms": "jones"}
COMPRESSED_VOCAB = ["pas", "he", "tri", "jones"]   # order of the original meta_vocab/stain_compressed
CENTER_VOCAB = ["A", "B", "C"]
SEX_VOCAB = ["f", "m", "UNKNOWN"]


# ------------------------------------------------------------------ export -> crops (same rules as create_hdf5.py)
def read_crops(export_path):
    """Crops kept by create_hdf5.py, in its order: classified, not 'Indeterminate', with an image URL."""
    rows = []
    with open(export_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = json.loads(line)
            try:
                cls = rec["projects"][PROJECT_KEY]["labels"][0]["annotations"]["classifications"]
            except (KeyError, IndexError):
                continue
            if not cls:
                continue
            answer = cls[0]["radio_answer"]["name"]
            if answer == "Indeterminate" or not rec["data_row"].get("row_data"):
                continue
            ext = rec["data_row"].get("external_id", "")
            if answer not in CLASS:
                raise ValueError(f"unexpected class {answer!r} for {ext!r}")
            rows.append((ext, CLASS[answer]))
    return rows


def slide_of(external_id):
    for sep in ("_Glomerulus", "_None"):
        if sep in external_id:
            return external_id.split(sep)[0]
    raise ValueError(f"cannot find the slide name in {external_id!r}")


def parse_slide(slide):
    """(case name, center, stain token, section level) of one slide file name."""
    if slide.startswith("KAMBHAM"):
        m = re.fullmatch(r"KAMBHAM_(\d+)_([A-Za-z]+)_(\d+)\.svs", slide)
        return f"KAMBHAM{m[1]}", "B", m[2].lower(), int(m[3])
    if slide.startswith("CHANG"):
        m = re.fullmatch(r"CHANG_(\d+)_([A-Za-z]+)\.tif", slide)
        return f"CHANG{m[1]}", "C", m[2].lower(), -1
    m = re.match(r"(N?C ?\d+\.\d+)\s*(.*)\.ndpi$", slide)           # center A: "C YY.NNNNN ..." / "NC YY.NN ..."
    case, rest = m[1], m[2]
    words = re.findall(r"[a-z]+", rest.lower())
    stain = next(w for w in words if w in STAIN_TOKENS)
    sec = re.search(rf"\b{stain}\s*-\s*(\d+)", rest.lower())        # "pas -8", "evg-3"; none -> -1 (data/README.md)
    return case, "A", stain, int(sec[1]) if sec else -1


def first_seen_codes(values):
    vocab = {}
    codes = np.array([vocab.setdefault(v, len(vocab)) for v in values], dtype=np.int64)
    return codes, list(vocab)


def derive(export_path):
    """One row per HDF5 crop, in HDF5 order."""
    crops = read_crops(export_path)
    df = pd.DataFrame(crops, columns=["external_id", "class"])
    df["slide"] = df.external_id.map(slide_of)
    parsed = df.slide.map(parse_slide)
    df["biopsy"], df["center"], df["stain_str"], df["section_level"] = zip(*parsed)
    df["stain_compressed"] = df.stain_str.map(COMPRESSED)
    df["wsi"], _ = first_seen_codes(df.slide)
    df["biopsy_code"], biopsy_vocab = first_seen_codes(df.biopsy)
    df["stain_str_code"], stain_vocab = first_seen_codes(df.stain_str)
    df["center_code"] = df.center.map(CENTER_VOCAB.index)
    df["stain_compressed_code"] = df.stain_compressed.map(COMPRESSED_VOCAB.index)
    return df, {"biopsy_id": biopsy_vocab, "stain_str": stain_vocab, "center": CENTER_VOCAB,
                "stain_compressed": COMPRESSED_VOCAB, "sex": SEX_VOCAB}


# ------------------------------------------------------------------ checks and writers
def _vocab(f, key):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in f[f"meta_vocab/{key}"][:]]


def check(df, vocab, h5_path):
    import h5py
    fails = 0

    def report(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    with h5py.File(h5_path, "r") as f:
        n = f["images"].shape[0]
        report("number of crops", n == len(df), f"HDF5 {n}, export {len(df)}")
        if n != len(df):
            return 1
        report("labels/class (crop order and label)", np.array_equal(f["labels/class"][:], df["class"].to_numpy()))
        report("labels/wsi (slide of each crop)", np.array_equal(f["labels/wsi"][:], df.wsi.to_numpy()))
        for key, col in [("biopsy_id", "biopsy_code"), ("stain_str", "stain_str_code"), ("center", "center_code"),
                         ("stain_compressed", "stain_compressed_code")]:
            report(f"meta/{key}", np.array_equal(f[f"meta/{key}"][:].astype(np.int64), df[col].to_numpy()))
            report(f"meta_vocab/{key}", _vocab(f, key) == vocab[key])
        report("meta/section_level", np.array_equal(f["meta/section_level"][:], df.section_level.to_numpy()))
        bid = f["meta/biopsy_id"][:]
        for key in ("age", "sex"):
            v = f[f"meta/{key}"][:]
            const = all(len(np.unique(v[bid == b])) == 1 for b in np.unique(bid))
            report(f"meta/{key} constant within each biopsy (clinical, not derivable from the export)", const)
        report("each slide belongs to one biopsy",
               df.groupby("wsi").biopsy.nunique().max() == 1)
    print(f"{'ALL CHECKS PASSED' if not fails else f'{fails} CHECK(S) FAILED'}: {h5_path}")
    return int(fails > 0)


def extract_clinical(h5_path, out_csv):
    import h5py
    with h5py.File(h5_path, "r") as f:
        bid, age, sex = f["meta/biopsy_id"][:], f["meta/age"][:], f["meta/sex"][:]
        names, sexv = _vocab(f, "biopsy_id"), _vocab(f, "sex")
    first = pd.DataFrame({"code": bid, "age": age, "sex": sex}).drop_duplicates("code").sort_values("code")
    out = pd.DataFrame({"biopsy": [names[c] for c in first.code], "age": first.age.to_numpy(),
                        "sex": [sexv[s] for s in first.sex]})
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(out)} biopsies). CONTROLLED: case names, ages and sexes.")


def write_meta(df, vocab, clinical_csv, h5_path):
    import h5py
    clin = pd.read_csv(clinical_csv).set_index("biopsy")
    missing = sorted(set(df.biopsy) - set(clin.index))
    if missing:
        sys.exit(f"clinical table lacks {len(missing)} biopsies, e.g. {missing[:3]}")
    with h5py.File(h5_path, "r+") as f:
        if "meta" in f or "meta_vocab" in f:
            sys.exit(f"{h5_path} already has meta/meta_vocab; refusing to overwrite (validate it with --check)")
        n = f["images"].shape[0]
        if n != len(df) or not np.array_equal(f["labels/class"][:], df["class"].to_numpy()):
            sys.exit("crop count or label order differs from the export; this is not a create_hdf5.py output")
        meta, mv = f.create_group("meta"), f.create_group("meta_vocab")
        meta["biopsy_id"] = df.biopsy_code.to_numpy(np.int32)
        meta["center"] = df.center_code.to_numpy(np.int32)
        meta["stain_str"] = df.stain_str_code.to_numpy(np.int32)
        meta["stain_compressed"] = df.stain_compressed_code.to_numpy(np.int32)
        meta["section_level"] = df.section_level.to_numpy(np.int64)
        meta["age"] = df.biopsy.map(clin.age).to_numpy(np.int64)
        meta["sex"] = df.biopsy.map(clin.sex).map(SEX_VOCAB.index).to_numpy(np.int32)
        text = h5py.string_dtype()
        for key, values in vocab.items():
            mv.create_dataset(key, data=np.array(values, dtype=object), dtype=text)
    print(f"wrote meta/ and meta_vocab/ to {h5_path}; now run --check on it")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="Labelbox export (export_labelbox1.ndjson)")
    ap.add_argument("--check", metavar="HDF5", help="compare every derived field with this HDF5")
    ap.add_argument("--write-meta", metavar="HDF5", help="add meta/ and meta_vocab/ to an HDF5 without them")
    ap.add_argument("--clinical", metavar="CSV", help="controlled table biopsy,age,sex")
    ap.add_argument("--extract-clinical", metavar="HDF5", help="write --clinical from an existing HDF5")
    ap.add_argument("--table", metavar="CSV", help="also write the per-crop table (controlled)")
    a = ap.parse_args()
    df, vocab = derive(a.export)
    print(f"{len(df)} crops, {df.wsi.max() + 1} slides, {len(vocab['biopsy_id'])} biopsies from {a.export}")
    if a.table:
        df.drop(columns=["external_id"]).to_csv(a.table, index=False)
    rc = 0
    if a.extract_clinical:
        extract_clinical(a.extract_clinical, a.clinical)
    if a.write_meta:
        write_meta(df, vocab, a.clinical, a.write_meta)
    if a.check:
        rc = check(df, vocab, a.check)
    sys.exit(rc)


if __name__ == "__main__":
    main()
