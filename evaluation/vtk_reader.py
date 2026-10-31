"""
Minimal reader for the .vti (VTK ImageData) files written by WaterLily's
vtkWriter/save! (see ThreeD_HoverWriteVTK.jl and TwoD_Circle.jl).

No `vtk`/`pyvista` dependency -- just numpy. Handles the one format WaterLily
actually writes: XML VTKFile, header_type="UInt64", appended raw data
compressed with vtkZLibDataCompressor. If you need the full VTK feature set
(unstructured grids, readers for other tools' files, 3-D rendering, ...),
`pip install pyvista` and use `pyvista.read(path)` instead -- this file is a
lightweight stand-in for the common case of reading back your own output.

Usage:
    from vtk_reader import read_vti
    nx, ny, fields = read_vti("vtk_data/2DCircle_000400.vti")
    fields["u"]   # (ny, nx, 2) float32 velocity
    fields["p"]   # (ny, nx)    float32 pressure
"""
import re
import zlib
import numpy as np


def read_vti(path):
    """Read a WaterLily-written .vti file.

    Returns (nx, ny, fields) where fields maps each DataArray name (e.g.
    "u", "p") to a numpy array of shape (ny, nx) for scalars or
    (ny, nx, ncomp) for vectors, indexed [j, i, ...] i.e. row-major with x
    (i) fastest -- matching VTK ImageData point order. Arrays include
    WaterLily's ghost cell layer, same as the raw simulation fields.
    """
    with open(path, "rb") as f:
        data = f.read()

    whole_extent = re.search(rb'WholeExtent="([^"]+)"', data)
    e0, e1, e2, e3, *_ = map(int, whole_extent.group(1).split())
    nx, ny = e1 - e0 + 1, e3 - e2 + 1

    array_headers = {}
    for m in re.finditer(
        rb'<DataArray[^>]*Name="([^"]+)"[^>]*NumberOfComponents="(\d+)"[^>]*offset="(\d+)"',
        data,
    ):
        name, ncomp, offset = m.group(1).decode(), int(m.group(2)), int(m.group(3))
        array_headers[name] = (ncomp, offset)

    appended_start = data.index(b"<AppendedData")
    raw = data[data.index(b"_", appended_start) + 1:]

    fields = {}
    for name, (ncomp, offset) in array_headers.items():
        pos = offset
        num_blocks, block_size, last_block_size = np.frombuffer(
            raw[pos:pos + 24], dtype=np.uint64
        )
        pos += 24
        compressed_sizes = np.frombuffer(raw[pos:pos + 8 * int(num_blocks)], dtype=np.uint64)
        pos += 8 * int(num_blocks)

        chunks = []
        for size in compressed_sizes:
            chunks.append(zlib.decompress(raw[pos:pos + int(size)]))
            pos += int(size)

        arr = np.frombuffer(b"".join(chunks), dtype=np.float32)
        fields[name] = arr.reshape((ny, nx, ncomp)) if ncomp > 1 else arr.reshape((ny, nx))

    return nx, ny, fields


if __name__ == "__main__":
    import sys

    nx, ny, fields = read_vti(sys.argv[1])
    print(f"grid: {nx} x {ny} (includes ghost cells)")
    for name, arr in fields.items():
        print(f"  {name}: shape={arr.shape} dtype={arr.dtype} range=[{arr.min():.4g}, {arr.max():.4g}]")
