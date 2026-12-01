# Yanbo Cheng

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def optical_flow(I1, I2, window_size, threshold=0.01):
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)
    iy, ix = np.gradient((I1 + I2) / 2)
    it = I2 - I1

    width, height = window_size
    half_width = width // 2
    half_height = height // 2
    rows, cols = I1.shape
    # Leave borders and rejected windows blank in the quiver plot.
    u = np.full(I1.shape, np.nan)
    v = np.full(I1.shape, np.nan)

    for y in range(half_height, rows - half_height):
        window_rows = slice(y - half_height, y + half_height + 1)
        for x in range(half_width, cols - half_width):
            window_cols = slice(x - half_width, x + half_width + 1)
            window = (window_rows, window_cols)

            # Each pixel gives one equation for the same window displacement.
            A = np.column_stack((ix[window].ravel(), iy[window].ravel()))
            b = -it[window].ravel()
            ATA = A.T @ A
            ATb = A.T @ b

            # Skip windows that give too little information in one direction.
            if np.linalg.eigvalsh(ATA)[0] >= threshold:
                u[y, x], v[y, x] = np.linalg.solve(ATA, ATb)

    return u, v


def horn_schunck(I1, I2, smoothing=150):
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)
    iy, ix = np.gradient((I1 + I2) / 2)
    it = I2 - I1

    rows, cols = I1.shape
    size = 2 * rows * cols
    system = lil_matrix((size, size))
    rhs = np.zeros(size)

    for y in range(rows):
        for x in range(cols):
            # A pixel's u and v are stored side by side at p and p + 1.
            p = 2 * (y * cols + x)
            gx, gy, gt = ix[y, x], iy[y, x], it[y, x]
            neighbor_count = 0

            for ny, nx in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if 0 <= ny < rows and 0 <= nx < cols:
                    q = 2 * (ny * cols + nx)
                    system[p, q] = -smoothing
                    system[p + 1, q + 1] = -smoothing
                    neighbor_count += 1

            # Each neighbor adds lambda to the center's diagonal entries.
            center = slice(p, p + 2)
            center_weight = smoothing * neighbor_count
            system[center, center] = [[gx**2 + center_weight, gx * gy],
                                      [gx * gy, gy**2 + center_weight]]
            rhs[center] = [-gx * gt, -gy * gt]

    # The neighbor entries link the rows, so solve for the full image at once.
    flow = spsolve(system.tocsc(), rhs).reshape(rows, cols, 2)
    return flow[..., 0], flow[..., 1]


def load_gray(path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return image.astype(float) / 255


def plot_flow(ax, image, u, v, magnification=3, samples=26):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    rows, cols = image.shape
    step = max(1, round(min(rows, cols) / samples))
    plot_rows = np.arange(step // 2, rows, step)
    plot_cols = np.arange(step // 2, cols, step)
    x, y = np.meshgrid(plot_cols, plot_rows)

    # Image y points down, so draw arrows in image coordinates.
    ax.quiver(x, y, u[y, x], v[y, x], color="#31ecff", angles="xy",
              scale_units="xy", scale=1 / magnification, width=0.003, pivot="tail",
              minlength=0)
    ax.set_axis_off()


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else project_dir
    datasets = (
        ("Synth", "synth/synth", "synth_000.pgm", "synth_001.pgm", (9, 15)),
        ("Sphere", "sphere/sphere", "sphere.0.ppm", "sphere.1.ppm", (15, 21)),
        ("Corridor", "corridor/corridor", "bt.000.pgm", "bt.001.pgm", (15, 21)),
    )

    # Both parts use the same two frames from each sequence.
    images = {}
    for name, folder, first, second, _ in datasets:
        images[name] = (load_gray(data_dir / folder / first),
                        load_gray(data_dir / folder / second))

    # Part A: Run both window sizes for each pair.
    fig, axes = plt.subplots(len(datasets), 2, figsize=(8, 10.5), layout="constrained")
    fig.suptitle("Single-scale Lucas–Kanade\nArrow lengths magnified 3× · eigenvalue threshold 0.01")
    for row, (name, _, _, _, windows) in enumerate(datasets):
        I1, I2 = images[name]
        for ax, size in zip(axes[row], windows):
            u, v = optical_flow(I1, I2, (size, size))
            plot_flow(ax, I1, u, v)
            ax.set_title(f"{name} · {size} × {size}")
    fig.savefig(project_dir / "a5_q1_quiver.png", dpi=180)
    plt.close(fig)

    # Use the same Corridor frames to compare the two extra window sizes.
    I1, I2 = images["Corridor"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for ax, size in zip(axes, (7, 31)):
        u, v = optical_flow(I1, I2, (size, size))
        plot_flow(ax, I1, u, v)
        ax.set_title(f"Corridor · {size} × {size}", fontsize=12)
    fig.savefig(project_dir / "a5_q1_corridor_extra.png", dpi=160)
    plt.close(fig)

    # Part B: Keep the handout's value and compare it with two smaller weights.
    weights = (150, 0.1, 0.01)
    magnification = 5
    fig, axes = plt.subplots(len(datasets), len(weights), figsize=(12, 10.5),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"Horn–Schunck optical flow\nArrow lengths magnified {magnification}×")
    for row, (name, (I1, I2)) in enumerate(images.items()):
        for ax, weight in zip(axes[row], weights):
            u, v = horn_schunck(I1, I2, smoothing=weight)
            plot_flow(ax, I1, u, v, magnification=magnification, samples=19)
            ax.set_title(f"{name} · λ = {weight:g}")
    fig.savefig(project_dir / "a5_q2_quiver.png", dpi=180)
    plt.close(fig)
