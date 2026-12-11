from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

here = Path(__file__).resolve().parent
source = here.parent / "data" / "instrument_images"
fig_dir = here.parent / "results" / "figures"
fig_dir.mkdir(exist_ok=True)


#----------------------------------------------------
#source images and crops (left, top, right, bottom)
#----------------------------------------------------

layout_full = Image.open(source / "3DLayout2.jpg").crop((200, 30, 420, 535))
layout_zoom = Image.open(source / "3DLayout2-top2.jpg").crop((150, 25, 540, 400))
photo_prism = ImageOps.exif_transpose(Image.open(source / "IMG_5164.jpeg")).crop((600, 760, 1200, 1360))
photo_lens = Image.open(source / "collimating_lens.jpeg").crop((480, 600, 880, 1000))


#----------------------------------------------------
#composite
#----------------------------------------------------

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [0.44, 1.04, 1.0, 1.0], "wspace": 0.06})
for ax, img in zip(axes, [layout_full, layout_zoom, photo_prism, photo_lens]):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])

note = {"fontsize": 6, "color": "#B03000", "fontweight": "bold"}
arrow = {"arrowstyle": "-", "color": "#B03000", "lw": 0.6}
axes[0].annotate("fiber", xy=(75, 485), xytext=(165, 420), ha="center", arrowprops=arrow, **note)
axes[0].annotate("collimator", xy=(80, 258), xytext=(165, 330), ha="center", arrowprops=arrow, **note)
axes[0].annotate("disperser\nand camera", xy=(130, 120), xytext=(140, 220), ha="center", arrowprops=arrow, **note)
axes[1].text(70, 10, "echelle (79 gr/mm, 63.5$\\degree$)", ha="left", va="top", **note)
axes[1].text(210, 165, "F2 prism", ha="left", va="center", **note)
axes[1].text(220, 335, "camera lens", ha="right", va="center", **note)
axes[1].text(370, 330, "CCD", ha="center", va="top", **note)
titles = ["(a) layout", "(b) dispersers and camera", "(c) cross-disperser prism", "(d) collimating lens"]
for ax, t in zip(axes, titles):
    ax.set_title(t, fontsize=7.5, loc="left")

fig.savefig(fig_dir / "instrument.png", dpi=300, bbox_inches="tight")
