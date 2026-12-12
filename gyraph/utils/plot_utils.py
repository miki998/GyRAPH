"""
Copyright © 2025 Chun Hei Michael Chan, MIPLab EPFL

Plotting utilities for gyraph visualizations.
"""

import itertools
import matplotlib  # noqa: F401
import numpy as np
from matplotlib import colors
import matplotlib.pyplot as plt  # noqa: F401
from matplotlib.pyplot import cm  # noqa: F401


def unique_color_generator():
    """
    Yield an infinite sequence of unique color strings.

    Iterates through Matplotlib's TABLEAU_COLORS then CSS4_COLORS,
    cycling back to the start once exhausted.

    Yields
    ------
    str
        Color name string compatible with Matplotlib.
    """
    list_colors = list(colors.TABLEAU_COLORS) + list(colors.CSS4_COLORS)
    for color in itertools.cycle(list_colors):
        yield color


# Each way of fixing the advection/diffusion threshold, with the look it is
# drawn in. See AdvectionDiffusion.dominance_threshold for what they measure.
DOMINANCE_BOUNDS = {
    "spectrum": dict(
        label=r"RMS of $\angle \lambda$ (eigenvalues)", color="#C2453F", linestyle="--"
    ),
    "operator": dict(
        label=r"$\|\mathbf{L}^{\uparrow}\|_F\,/\,\|\mathbf{L}^{\circ}\|_F$ (matrix norm)",
        color="#4C72B0",
        linestyle="-.",
    ),
    "operator_z": dict(
        label=r"$\|\mathbf{Z}\|_F/\sqrt{N}$ (matrix norm)",
        color="#55A868",
        linestyle=(0, (1, 1.4)),
    ),
    "directionality": dict(
        label=r"$\|\mathbf{L}_a\|_F/\|\mathbf{L}_s\|_F$ (directionality)",
        color="#8172B2",
        linestyle=(0, (5, 1.6)),
    ),
    "edge_count": dict(
        label="directed / all pairs (directionality)",
        color="#CCB974",
        linestyle=(0, (3, 1, 1, 1)),
    ),
}


def _dominance_boundary(threshold, real_parts):
    """
    The curve in the complex plane where the advection score equals
    `threshold`, i.e. |Im| / Re * sqrt(|lambda|) = threshold.

    Solved one real part at a time; the score grows with |Im|, so each real
    part gives exactly one crossing.
    """
    from scipy.optimize import brentq

    def crossing(real):
        return brentq(
            lambda imag: (imag / real) * abs(complex(real, imag)) ** 0.5 - threshold,
            1e-12,
            50.0,
        )

    return np.array([crossing(real) for real in real_parts])


def plot_dominance_spectrum(
    graph,
    methods=("spectrum",),
    split_by="spectrum",
    ax=None,
    title=None,
    figsize=(4.6, 3.1),
    fontsize=8,
):
    """
    Draw the spectrum of an advection-diffusion operator with the boundaries
    that separate advection dominated from diffusion dominated eigenvectors.

    Every eigenvalue is a dot, coloured by which side of `split_by` it falls
    on, and every entry of `methods` adds the curve of one threshold, so the
    different ways of fixing it can be compared on the same spectrum.

    Parameters
    ----------
    graph : Graph
        A graph whose operator is an advection-diffusion operator.
    methods : iterable of str
        Which boundaries to draw, from `DOMINANCE_BOUNDS`. The default draws
        only the eigenvalue-based one.
    split_by : str
        Which of them colours the dots.
    ax : matplotlib axes, optional
        Draw into this one instead of making a figure.
    title : str, optional
    figsize : tuple
    fontsize : int

    Returns
    -------
    The figure the spectrum was drawn in.
    """
    operator = graph.operator
    eigenvalues = operator.V
    score = operator.advection_score()

    fig = None
    if ax is None:
        fig, ax = plt.subplots(1, figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    advection = operator.process_dominance(split_by)
    size = 7 if len(eigenvalues) > 1000 else 15
    ax.scatter(
        eigenvalues.real[~advection],
        eigenvalues.imag[~advection],
        s=size,
        c="#CBCBCB",
        edgecolors="black",
        linewidth=0.15,
        zorder=2,
        label=f"Diffusion dominated ({int((~advection).sum())})",
    )
    ax.scatter(
        eigenvalues.real[advection],
        eigenvalues.imag[advection],
        s=size + 2,
        c="#C2453F",
        edgecolors="black",
        linewidth=0.2,
        zorder=3,
        label=f"Advection dominated ({int(advection.sum())})",
    )

    reals = np.linspace(1e-3, max(eigenvalues.real.max(), 1e-3), 300)
    for method in methods:
        style = dict(DOMINANCE_BOUNDS[method])
        threshold = operator.dominance_threshold(method)
        kept = int((score >= threshold).sum())
        label = f"{style.pop('label')} = {threshold: .4f}  ({kept})"
        # A threshold no eigenvector reaches would be drawn off the plot; say
        # so in the legend instead of leaving an invisible curve.
        imag = _dominance_boundary(threshold, reals)
        for sign in (1, -1):
            ax.plot(
                reals,
                sign * imag,
                lw=1.15,
                zorder=4,
                label=label if sign == 1 else None,
                **style,
            )

    ax.axhline(0.0, color="black", lw=0.6, alpha=0.3, zorder=0)
    ax.set_xlabel("Real part", fontsize=fontsize)
    ax.set_ylabel("Imaginary part", fontsize=fontsize)
    reach = np.abs(eigenvalues.imag).max()
    ax.set_ylim(-1.2 * reach, 1.2 * reach)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=fontsize - 1)

    # The legend sits under the axes: with up to seven long entries there is
    # no corner inside the plot that does not cover eigenvalues.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=False,
        fontsize=fontsize - 1.5,
        handlelength=2.6,
        columnspacing=1.2,
        labelspacing=0.45,
    )
    if title:
        ax.set_title(title, fontsize=fontsize + 0.5)

    return fig
