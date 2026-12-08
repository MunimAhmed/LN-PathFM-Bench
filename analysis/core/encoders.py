"""The 23 encoders of the benchmark: keys, families, architectures, matched pairs and the names used in the tables.

Three spellings of the natural-image ViT names appear in the summary tables, as published:
NAME ('ViT-L/16 MAE', the encoder tables), SHORT ('ViT-L/16') and LABEL ('ViT-L/16 (MAE)', figure labels).
All other encoders have one name.
"""

FM_KEYS = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon", "prov_gigapath", "hibou",
           "glopath")
VIT_KEYS = ("vit_tiny_augreg", "vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline")
CNN_KEYS = ("mobilenetv3_small_100", "efficientnet_b0", "resnet18", "densenet201", "efficientnet_b5", "resnet101",
            "resnet152")
TRANSFORMER_KEYS = FM_KEYS + VIT_KEYS
ALL_KEYS = TRANSFORMER_KEYS + CNN_KEYS
# depth curves: the FMs and their size-matched references (not ViT-Ti/16)
DEPTH_KEYS = FM_KEYS + ("vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline")

FM, VIT, CNN = "Pathology foundation model", "Natural-image ViT", "ImageNet CNN"
FAMILY = {**{k: FM for k in FM_KEYS}, **{k: VIT for k in VIT_KEYS}, **{k: CNN for k in CNN_KEYS}}
FAMILY_SHORT = {FM: "Pathology FM", VIT: "Natural-image ViT", CNN: "ImageNet CNN"}

SHORT = {
    "uni2": "UNI2-h", "virchow2": "Virchow2", "phikon": "Phikon-v2", "hoptimus": "H-Optimus-0",
    "prov_gigapath": "Prov-GigaPath", "conch": "CONCH", "gpfm": "GPFM", "midnight": "Midnight", "mstar": "mSTAR",
    "hibou": "Hibou-L", "glopath": "GloPath",
    "vit_base_mae": "ViT-B/16", "vit_large_baseline": "ViT-L/16", "vit_huge_mae": "ViT-H/14",
    "vit_giant_baseline": "ViT-g/14", "vit_tiny_augreg": "ViT-Ti/16",
    "mobilenetv3_small_100": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b5": "EfficientNet-B5", "resnet18": "ResNet-18", "resnet101": "ResNet-101",
    "resnet152": "ResNet-152", "densenet201": "DenseNet-201",
}
_PRETRAINING = {"vit_base_mae": "MAE", "vit_large_baseline": "MAE", "vit_huge_mae": "MAE",
                "vit_giant_baseline": "DINOv2", "vit_tiny_augreg": "supervised"}
NAME = {**SHORT, **{k: f"{SHORT[k]} {v}" for k, v in _PRETRAINING.items()}}
LABEL = {**SHORT, **{k: f"{SHORT[k]} ({v})" for k, v in _PRETRAINING.items()}}

ARCH = {
    "uni2": "ViT-H/14", "virchow2": "ViT-H/14", "phikon": "ViT-L/16", "hoptimus": "ViT-g/14",
    "prov_gigapath": "ViT-g/16", "midnight": "ViT-g/14", "gpfm": "ViT-L/14", "mstar": "ViT-L/16",
    "hibou": "ViT-L/14", "conch": "ViT-B/16", "glopath": "ViT-B/16",
    "vit_large_baseline": "ViT-L/16", "vit_giant_baseline": "ViT-g/14", "vit_base_mae": "ViT-B/16",
    "vit_huge_mae": "ViT-H/14", "vit_tiny_augreg": "ViT-Ti/16",
    **{k: SHORT[k] for k in CNN_KEYS},
}

# each FM against the natural-image ViT of the same size class
PAIRS = (
    ("phikon", "vit_large_baseline", "ViT-L size class (MAE)"),
    ("mstar", "vit_large_baseline", "ViT-L size class (MAE)"),
    ("gpfm", "vit_large_baseline", "ViT-L size class (MAE)"),
    ("hibou", "vit_large_baseline", "ViT-L size class (MAE)"),
    ("uni2", "vit_huge_mae", "ViT-H size class (MAE)"),
    ("virchow2", "vit_huge_mae", "ViT-H size class (MAE)"),
    ("hoptimus", "vit_giant_baseline", "ViT-g size class (DINOv2 giant reference)"),
    ("prov_gigapath", "vit_giant_baseline", "ViT-g size class (DINOv2 giant reference)"),
    ("midnight", "vit_giant_baseline", "ViT-g size class (DINOv2 giant reference)"),
    ("conch", "vit_base_mae", "ViT-B size class (MAE)"),
    ("glopath", "vit_base_mae", "ViT-B size class (MAE)"),
)

CNN_RUN = {k: f"default_config_{k}_grouped" for k in CNN_KEYS}   # src/train.py runs of the CNN baselines
