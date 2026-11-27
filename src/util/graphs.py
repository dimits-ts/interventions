# Intervention Detection in Discussions
# Copyright (C) 2026 Dimitris Tsirmpas

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# You may contact the author at dim.tsirmpas@aueb.gr
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

# Okabe–Ito palette
COLORBLIND_PALETTE = [
    # --- Core ---
    "#000000",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    # --- Neutral / light extensions ---
    "#999999",
    "#8DD3C7",
    "#FDB462",
    "#B3DE69",
    "#80B1D3",
    "#FB8072",
    "#CAB2D6",
    "#BC80BD",
    # --- Additional medium/dark colors ---
    "#4D4D4D",
    "#1B9E77",
    "#7570B3",
    "#A6761D",
    "#66A61E",
    "#E7298A",
    "#A6CEE3",
    "#FFB000",
]

MARKERS = [
    "o",
    "s",
    "D",
    "^",
    "v",
    "P",
    "X",
    "*",
    "p",
    "h",
    "H",
    "<",
    ">",
    "d",
    "8",
    "1",
    "2",
    "3",
    "4",
    "|",
    "_",
    "+",
    "x",
    ".",
    ",",
]

HATCHES = [
    "//",
    "\\\\",
    "++",
    "oo",
    "..",
    "xx",
    "**",
    "--",
    "\\\\",
    "||",
    "OO",
    "OOO",
    "///",
    "\\\\\\",
    "+++",
    "xxx",
    "***",
    "...",
    "///\\\\",
    "||--",
]

DATASET_RENAMES = {
    "ceri": "CeRI",
    "wikidisputes": "WikiDisputes",
    "wikiconv": "WikiConv",
    "fora": "Fora",
    "umod": "UMOD",
    "wikitactics": "WikiTactics",
    "whow": "WHoW",
    "iq2": "IQ2",
    "cmv_awry": "CMV-Awry",
}

MODEL_RENAMES = {
    "llama8b": "LLaMa-8B",
    "llama70b": "LLaMa-70B",
    "qwen7b": "Qwen-7B",
    "qwen32b": "Qwen-32B",
    "olmo7b": "OLMo-7B",
    "olmo32b": "OLMo-32B"
}

# Visually distinct line styles, as (offset, (on, off, ...)) dash tuples so
# every pattern is explicit. Patterns scale with linewidth (matplotlib's
# lines.scale_dashes), so they stay distinct at any line weight.
# Index meaning is fixed; callers pick by index or cycle in order:
#   0 solid, 1 dashed, 2 dotted, 3 dash-dot, 4 dash-dot-dot,
#   5 long dash, 6 loosely dotted
LINESTYLES = [
    "solid",
    (0, (5, 2)),
    (0, (1, 1)),
    (0, (5, 2, 1, 2)),
    (0, (5, 2, 1, 2, 1, 2)),
    (0, (10, 3)),
    (0, (1, 3)),
]

DEFAULT_FIGSIZE = (14, 6)


def seaborn_setup() -> None:
    sns.set_theme(
        context="paper",
        style="ticks",
        font="serif",
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        },
    )

    plt.rcParams.update(
        {
            "text.usetex": True,
            # Figure
            "figure.figsize": DEFAULT_FIGSIZE,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "font.family": "serif",
            # times new roman
            "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
            "font.size": 18,
            "axes.titlesize": 26,
            "axes.labelsize": 26,
            "xtick.labelsize": 26,
            "ytick.labelsize": 18,
            "legend.fontsize": 24,
            "legend.title_fontsize": 26,
            "figure.titlesize": 30,
            "figure.labelsize": 26,
            # Subplots
            "figure.subplot.wspace": 0.3,
            "figure.subplot.hspace": 0.7,
            "figure.subplot.bottom": 0.2,
            "figure.constrained_layout.h_pad": 0.07,
            # Axes
            "axes.titlepad": 12,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "black",
            "axes.grid": False,
            # Ticks
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 16,
            "ytick.major.size": 16,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            # Lines
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            # Legend
            "legend.frameon": False,
            "legend.loc": "best",
            # Math text
            "mathtext.fontset": "cm",

            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    sns.set_palette(COLORBLIND_PALETTE)


def save_plot(path: Path) -> None:
    """
    Saves a plot to the specified filepath.

    :param path: The full path (including filename)
        where the plot will be saved.
    :type path: pathlib.Path
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight", dpi=300)
    print(f"Figure saved to {path.resolve()}")
    plt.close()


def display_model_name(model: str) -> str:
    """Display name for a raw model name (as returned by model_name_from_path)."""
    return MODEL_RENAMES.get(model.lower(), model)