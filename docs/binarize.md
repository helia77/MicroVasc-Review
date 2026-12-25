---
title: "Blood vessel segmentation (binarization)"
---

# Blood vessel segmentation (binarization)

<div>
<model-viewer id="viewer-segmentation" src="https://www.helia-gohar.com/data/mesh/ground_segmentation.glb" alt="3D model of a segmented microvascular network" camera-controls shadow-intensity="1" scale="-1 1 -1" style="width: 100%; height: 400px"></model-viewer>
</div>

`binarize` implements five of the binarization methods from the paper: Otsu's thresholding in
2D and 3D, Frangi vesselness, Beyond Frangi and optimally oriented flux (OOF). Each subcommand
reads a 3D `.npy` volume with `--input` and writes a `.npy` file to `--output`. Use
`--background white` for dark vessels on a bright background; the default is `black`.

Run `binarize <method> --help` for all options.

## Otsu: `otsu3d` and `otsu2d`

Otsu thresholding with 256 histogram bins, over the whole volume (`otsu3d`) or for each slice
along axis 0 (`otsu2d`). The output is a uint8 mask of 0 and 1.

```bash
binarize otsu3d --input path/to/volume.npy --output path/to/mask.npy --background black
```

## Frangi: `frangi`

Frangi vesselness. `--alpha`, `--beta` and `--c` set the three Frangi parameters and `--scale` the
Gaussian scales (in voxels). The response is the maximum over the scales, in [0, 1]. With
`--threshold otsu2d` or `--threshold otsu3d` the response is thresholded with Otsu and the output is
a uint8 mask.

```bash
binarize frangi \
  --input path/to/volume.npy \
  --output path/to/out.npy \
  --background white \
  --alpha 0.5 --beta 0.5 --c 3 \
  --scale 1 2 3 4 \
  --threshold otsu3d
```

The paper's baseline Frangi settings use c equal to half of the maximum Hessian norm. This code
takes c as an explicit value and does not compute it.

## Beyond Frangi: `bfrangi`

Beyond Frangi (Jerman et al.). `--tau` sets the regularization parameter. `--scale` and
`--threshold` work as for `frangi`.

```bash
binarize bfrangi \
  --input path/to/volume.npy \
  --output path/to/out.npy \
  --tau 0.75 \
  --scale 1 2 3 \
  --threshold otsu3d
```

## Optimally oriented flux: `oof`

Optimally oriented flux (Law and Chung, ECCV 2008), ported from Law's MATLAB `oof3response`.
`--radii` sets the radii in voxels, or in the units of `--spacing` if you give the voxel size.
Without `--threshold` the output is the float response, positive on vessels for either
background. With `--threshold otsu2d`, `otsu3d` or a number, the output is a uint8 mask.

```bash
binarize oof \
  --input path/to/volume.npy \
  --output path/to/response.npy \
  --radii 1 1.5 2 2.5 3

binarize oof \
  --input path/to/volume.npy \
  --output path/to/mask.npy \
  --radii 1 2 3 \
  --spacing 1 1 0.75 \
  --threshold 2
```

The port is tested against reference output from Law's MATLAB code on crops of a KESM and a
micro-CT volume.

References:

* M.W.K. Law and A.C.S. Chung, "Three Dimensional Curvilinear Structure Detection using
  Optimally Oriented Flux", ECCV 2008, pp. 368-382.
* M.W.K. Law et al., "Dilated Divergence based Scale-Space Representation for Curve Analysis",
  ECCV 2012, pp. 557-571.

## Python

```python
from microvasc.binarize import Binarizer

binarizer = Binarizer(volume, background="black")
mask = binarizer.otsu3d()
mask2d = binarizer.otsu2d()
vesselness = binarizer.frangi(alpha=0.5, beta=0.5, c=3, scales=[1, 2, 3])
mask = binarizer.bfrangi(tau=0.75, scales=[1, 2, 3], threshold="otsu3d")
response = binarizer.oof(radii=[1, 2, 3])
```

All arguments and return values are listed in the [API reference](api/binarize.md). The
parameters can be tuned with the scripts described in [Parameter optimization](optimization.md).

## External binarization methods

The paper also covers methods that are not implemented here:

* **U-Net**: [https://github.com/MrMras/CNN](https://github.com/MrMras/CNN)
* **nnU-Net**: [https://github.com/MIC-DKFZ/nnunet](https://github.com/MIC-DKFZ/nnunet)
