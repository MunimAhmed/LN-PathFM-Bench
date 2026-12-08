"""Shared setup for the supplementary figure scripts: paths, house style and saving."""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the main figure folder
with plt.rc_context():          # print_style sets the main-figure type sizes on import; these figures use their own
    import print_style  # noqa: E402
HS = print_style.HS
RESULTS = print_style.RESULTS
DATA = Path(os.environ.get("LNPFM_DATA", print_style.ROOT / "data"))
OUT = print_style.OUT / "supplementary"

# per-model line colours used where every encoder gets its own line
MODEL_COLOR = {
    "UNI2-h": "#1B4F72", "Virchow2": "#2E86C1", "Phikon-v2": "#D4A017", "H-Optimus-0": "#0E6655",
    "Prov-GigaPath": "#5B2C6F", "Midnight": "#884EA0", "GPFM": "#148F77", "mSTAR": "#28B463", "Hibou-L": "#8E44AD",
    "GloPath": "#B5651D", "CONCH": "#C2185B", "ViT-B/16": "#17A589", "ViT-L/16": "#1ABC9C", "ViT-H/14": "#B7950B",
    "ViT-g/14": "#0B5345", "EfficientNet-B0": "#F5B041", "EfficientNet-B5": "#D35400", "ResNet-18": "#E67E22",
    "ResNet-101": "#A04000", "ResNet-152": "#6E2C00", "DenseNet-201": "#922B21",
}


def apply_style():
    HS.apply_house_style()


def save(fig, name):
    """Write NAME.pdf and NAME.png (400 dpi) to OUT, trimmed to the drawn content."""
    OUT.mkdir(parents=True, exist_ok=True)
    for t in fig.findobj(Text):             # 5 pt floor (exponents are drawn at 70% of the declared size)
        if t.get_text():
            floor = 7.3 if "$" in t.get_text() else max(HS.FS_MIN, 5.2)
            if t.get_fontsize() < floor:
                t.set_fontsize(floor)
    fig.canvas.draw()
    kw = dict(bbox_inches="tight", facecolor="white", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=400, **kw)
    fig.savefig(OUT / f"{name}.pdf", dpi=400, **kw)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")
