import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from vtk_reader import read_vti

frames_dir = '/mnt/c/Users/tal74/Downloads/'  # nu=0.1 WaterLily reference run
VTK_DIR = os.path.join(frames_dir, "vtk_data")
PVD_PATH = os.path.join(frames_dir, "2DCircle.pvd")

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUR_VTK_DIR = os.path.join(REPO_DIR, "vtk_data")

# Same geometry as circle() in TwoD_Circle.jl (32 cells/radius, 0.5 unit radius)
SCALE = 32 / 0.5           # cells per unit length -- WaterLily's .vti is in cell units
CENTER = (4, 2)            # domain units -- matches the plots' unit-scaled axes below
RADIUS = 0.5                # domain units


def plot_final_frame():
    files = sorted(glob.glob(os.path.join(VTK_DIR, "2DCircle_*.vti")))
    nx, ny, fields = read_vti(files[-1])
    u, p = fields["u"], fields["p"]
    u = np.linalg.norm(u, axis=-1)


def _header_info(path):
    """Extract WholeExtent/Origin/Spacing, common to both .vti flavors below."""
    with open(path, "rb") as f:
        data = f.read()
    extent = tuple(map(int, re.search(rb'WholeExtent="([^"]+)"', data).group(1).split()))
    origin = tuple(map(float, re.search(rb'Origin="([^"]+)"', data).group(1).split()))
    spacing = tuple(map(float, re.search(rb'Spacing="([^"]+)"', data).group(1).split()))
    nx, ny = extent[1] - extent[0] + 1, extent[3] - extent[2] + 1
    return nx, ny, origin, spacing


def read_ascii_vti(path):
    """Read the plain-ASCII .vti files written by save_vti (plot.jl)."""
    nx, ny, origin, spacing = _header_info(path)
    text = open(path, "r").read()

    fields = {}
    for m in re.finditer(
        r'<DataArray type="Float32" Name="([^"]+)" NumberOfComponents="(\d+)" format="ascii">\s*([^<]*)</DataArray>',
        text,
    ):
        name, ncomp, body = m.group(1), int(m.group(2)), m.group(3)
        arr = np.fromstring(body, dtype=np.float32, sep=" ")
        fields[name] = arr.reshape((ny, nx, ncomp)) if ncomp > 1 else arr.reshape((ny, nx))

    t_match = re.search(r'Name="TIME"[^>]*>([^<]+)<', text)
    t = float(t_match.group(1)) if t_match else None

    return nx, ny, origin, spacing, fields, t


def read_reference_vti(path):
    """Read a WaterLily-written (compressed, appended-binary) .vti file."""
    nx, ny, origin, spacing = _header_info(path)
    _, _, fields = read_vti(path)
    return nx, ny, origin, spacing, fields


def _coords(nx, ny, origin, spacing):
    x = origin[0] + np.arange(nx) * spacing[0]
    y = origin[1] + np.arange(ny) * spacing[1]
    return x, y


def _speed(fields):
    return np.linalg.norm(fields["u"][..., :2], axis=-1)


def reference_frame_times():
    """(time, path) for every WaterLily frame, from the .pvd collection file.

    vtkXMLImageDataWriter doesn't embed a per-frame TIME field like our own
    writer does -- the .pvd's timestep attribute is the authoritative time
    for each 2DCircle_*.vti.
    """
    text = open(PVD_PATH, "r").read()
    out = [
        (float(m.group(1)), os.path.join(frames_dir, m.group(2)))
        for m in re.finditer(r'<DataSet timestep="([^"]+)"[^>]*file="([^"]+)"', text)
    ]
    return sorted(out)


def our_frame_times():
    """(time, path) for every one of our own fields_*.vti frames."""
    out = []
    for path in glob.glob(os.path.join(OUR_VTK_DIR, "fields_*.vti")):
        with open(path, "r") as f:
            head = f.read(600)  # TIME tag is near the top, no need to read the whole file
        t = re.search(r'Name="TIME"[^>]*>([^<]+)<', head)
        out.append((float(t.group(1)), path))
    return sorted(out)


def matching_pairs(num_samples=6):
    """Pick `num_samples` times spread across the (overlapping) run and, for
    each, the closest-in-actual-time frame from our own output and from
    WaterLily's reference.

    The two runs don't necessarily land on the same simulation time at the
    same file index (different dt, different save cadence, a still-in-progress
    run, ...), so frames must be matched by their recorded time, not by index.
    """
    ours = our_frame_times()
    ref = reference_frame_times()
    if not ours or not ref:
        raise RuntimeError("no .vti frames found for one of the two runs")

    t_max = min(ours[-1][0], ref[-1][0])
    targets = np.linspace(0.0, t_max, num_samples)

    ours_t = np.array([t for t, _ in ours])
    ref_t = np.array([t for t, _ in ref])

    pairs = []
    for target in targets:
        i_o = int(np.argmin(np.abs(ours_t - target)))
        i_r = int(np.argmin(np.abs(ref_t - target)))
        pairs.append((ours[i_o], ref[i_r]))
    return pairs


def plot_u_comparison(num_samples=6, out_path=None):
    """Save a grid comparing the u-velocity magnitude field of our simulation
    against WaterLily's reference solution at a handful of times spread across
    the run."""
    pairs = matching_pairs(num_samples)

    fig, axes = plt.subplots(len(pairs), 2, figsize=(11, 2.3 * len(pairs)), squeeze=False)

    rows = []
    vmax = 0.0
    for (t_o, ours_path), (t_r, ref_path) in pairs:
        nx_o, ny_o, origin_o, spacing_o, fields_o, _ = read_ascii_vti(ours_path)
        x_o, y_o = _coords(nx_o, ny_o, origin_o, spacing_o)
        speed_o = _speed(fields_o)

        nx_r, ny_r, origin_r, spacing_r, fields_r = read_reference_vti(ref_path)
        x_r, y_r = _coords(nx_r, ny_r, origin_r, spacing_r)
        x_r, y_r = x_r / SCALE, y_r / SCALE
        speed_r = _speed(fields_r)

        vmax = max(vmax, float(speed_o.max()), float(speed_r.max()))
        rows.append((t_o, x_o, y_o, speed_o, t_r, x_r, y_r, speed_r))

    im = None
    for row_axes, (t_o, x_o, y_o, speed_o, t_r, x_r, y_r, speed_r) in zip(axes, rows):
        row_axes[0].pcolormesh(x_o, y_o, speed_o, shading="auto", vmin=0, vmax=vmax, cmap="viridis")
        row_axes[0].set_title(f"ours   (t={t_o:.2f})")
        row_axes[0].set_aspect("equal")

        im = row_axes[1].pcolormesh(x_r, y_r, speed_r, shading="auto", vmin=0, vmax=vmax, cmap="viridis")
        row_axes[1].set_title(f"WaterLily   (t={t_r:.2f})")
        row_axes[1].set_aspect("equal")

    fig.colorbar(im, ax=axes[:, 1], label="|u|", shrink=0.8)

    out_path = out_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "u_field_comparison.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")
    return out_path


if __name__ == "__main__":
    plot_u_comparison()
