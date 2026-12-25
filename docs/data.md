# Data conversion: `microvasc/data.py`

Helpers to read networks and convert volumes and meshes between the formats used by the methods.
Functions marked with `io` need the `io` extra (`pip install -e ".[io]"`). The others need only the
core install. All arguments and return values are listed in the [API reference](api/data.md).

## Networks

* `NWT` reads a network from a `.nwt` or `.obj` file. It gives the line segments of the network,
  samples points along them, and saves the network as OBJ. NWT and OBJ networks can be passed to
  the NetMets metric, see [Metrics](metrics.md).
* `sdp2obj` converts the Kerautret output to OBJ.
* `cg2obj` converts a CG file from StarLab (Tagliasacchi method) to OBJ.

## Volumes and meshes

* `npy2obj`, `npy2off` and `npy2stl` make a surface mesh of a volume with marching cubes and write
  it as OBJ, OFF (the input of `skeleton kerautret`) or binary STL. `mesh_is_closed` checks that a
  mesh is closed.
* `nrrd2npy` and `npy2nrrd` (`io`) read and write NRRD files.
* `resample` (`io`) resamples a volume to a new voxel size with SimpleITK.

The mesh functions take `spacing`, the voxel size along array axes 0, 1 and 2, so the mesh is in
physical units. `resample` takes its spacing in the reverse order, (x, y, z). Use `close=True` to
close the mesh where the vessels touch the volume border.

## Image stacks

* `load_images` (`io`) loads the images of a folder, or the pages of a multi-page TIFF, as a list
  or a stacked array. Images keep their bit depth.
* `save_slices` (`io`) saves the slices of a volume as images. Values in [0, 1] are scaled to
  0..255, and integers in 0..255 are saved as they are.
* `adjust_brightness_contrast` (`io`) adjusts the brightness and contrast of a uint8 image.
