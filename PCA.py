#!/usr/bin/env python3
"""
PCA scatter-plot addon for GROMACS MD Pipeline (31.py).

Standalone (press Enter / run directly):
    python PCA.py [xvg_path]
        • xvg_path defaults to "pc12.xvg" in the current directory
        • Opens an interactive matplotlib window

Called automatically by 31.py analysis module:
    python PCA.py <xvg_path> <outdir>
        • Uses a non-interactive Agg backend (no display required)
        • Saves pca_scatter.png inside <outdir>
        • Prints a JSON line to stdout so 31.py can read the result
"""

import os, sys, json
import numpy as np


def _load_xvg(xvg_path: str) -> np.ndarray:
    """Load an XVG file produced by gmx anaeig, skip @ / # / & header/footer lines."""
    rows = []
    with open(xvg_path) as f:
        for line in f:
            if line.startswith(("@", "#", "&")):
                continue
            try:
                vals = [float(x) for x in line.split()]
                if vals:
                    rows.append(vals)
            except ValueError:
                continue
    return np.array(rows)


def _build_figure(data: np.ndarray):
    """Create the PCA scatter figure and return (fig, ax)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(
        data[:, 0], data[:, 1],
        c=range(len(data)),
        cmap="rainbow",
        s=10,
        alpha=0.8,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA of MD trajectory")
    plt.colorbar(sc, ax=ax, label="Time / frame progression")
    plt.tight_layout()
    return fig, ax


def _run_pipeline(xvg_path: str, out_dir: str) -> None:
    """
    Pipeline mode — called by 31.py with two arguments.
    Saves PNG, then prints a single JSON line to stdout.
    """
    import matplotlib
    matplotlib.use("Agg")   # headless, no display needed

    data = _load_xvg(xvg_path)
    fig, _ = _build_figure(data)

    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "pca_scatter.png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")

    import matplotlib.pyplot as plt
    plt.close(fig)

    result = {
        "plot_png": png_path,
        "n_frames": int(len(data)),
        "pc1": data[:, 0].tolist(),
        "pc2": data[:, 1].tolist(),
    }
    # 31.py reads this line from stdout
    print(json.dumps(result), flush=True)


def _run_standalone(xvg_path: str) -> None:
    """
    Standalone mode — run directly (python PCA.py).
    Opens an interactive matplotlib window.
    """
    import matplotlib.pyplot as plt

    data = _load_xvg(xvg_path)
    _build_figure(data)
    plt.show()


def main() -> None:
    # sys.argv[1] = xvg path  (optional, defaults to pc12.xvg)
    # sys.argv[2] = output dir (only when called from 31.py pipeline)
    xvg_path = sys.argv[1] if len(sys.argv) > 1 else "pc12.xvg"

    if not os.path.isfile(xvg_path):
        print(
            json.dumps({"error": f"XVG file not found: {xvg_path}"}),
            flush=True,
        )
        sys.exit(1)

    if len(sys.argv) > 2:
        # Called from 31.py: PCA.py <xvg_path> <outdir>
        _run_pipeline(xvg_path, sys.argv[2])
    else:
        # Standalone: python PCA.py [xvg_path]
        _run_standalone(xvg_path)


if __name__ == "__main__":
    main()
