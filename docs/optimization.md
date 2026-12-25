# Parameter optimization

The scripts in `microvasc/optimization/` sweep the Frangi parameters (alpha and c, then beta) and the Beyond Frangi
parameter tau on a volume with a ground truth segmentation. Each job runs the filter, thresholds
the result with 3D Otsu and scores it against the ground truth. The sweeps run as Slurm job
arrays, one job per parameter value (or per block of the alpha/c grid).

## Installation

From the repository root, in the Python environment used on the cluster:

```bash
pip install -e .
```

`microvasc/optimization/parameter.sbatch` loads `python/3.9` with `module load`. Change that line, the job name and the
resources (`-t`, `--mem-per-cpu`) to fit your cluster. Run all commands below from the
repository root.

## Sweeps

Submit each sweep with `submit.sh`, which sizes the job array to the sweep. Its arguments are the
parameter, the volume, the ground truth and the output folder. Options after them go to
`parameter_fscore`, and `--scale` (the filter scales) is required. Add `--background white` for
dark vessels on a bright background.

```bash
SCALES="..."   # filter scales for the data set, for example "1 2 3"

# 1. alpha and c
microvasc/optimization/submit.sh alpha data/volume.npy data/ground_truth.npy results/alpha \
    --scale $SCALES --num-values 100 --step-size 4

# 2. beta, with the best alpha and c from step 1 (defaults: --alpha 0.005 --c 22.73)
microvasc/optimization/submit.sh beta data/volume.npy data/ground_truth.npy results/beta \
    --scale $SCALES --num-values 100 --alpha <alpha> --c <c>

# 3. tau (Beyond Frangi)
microvasc/optimization/submit.sh tau data/volume.npy data/ground_truth.npy results/tau \
    --scale $SCALES --num-values 100
```

Without Slurm, run the jobs in a loop, with the same options:

```bash
JOBS=$(python -m microvasc.optimization.parameter_fscore --parameter tau --num-values 100 --jobs)
for i in $(seq 0 $((JOBS - 1))); do
    python -m microvasc.optimization.parameter_fscore --parameter tau --input-volume data/volume.npy \
        --ground-truth data/ground_truth.npy --output-dir results/tau --array-id $i \
        --scale $SCALES --num-values 100
done
```

Each job writes its scores as `.npy` files to the output folder. For all options, run
`python -m microvasc.optimization.parameter_fscore --help`.

## Concatenation

```bash
python -m microvasc.optimization.parameter_concat --input-dir results/alpha --output-dir results --parameter alpha --step-size 4
python -m microvasc.optimization.parameter_concat --input-dir results/beta --output-dir results --parameter beta
python -m microvasc.optimization.parameter_concat --input-dir results/tau --output-dir results --parameter tau
```

This joins the job files into one set of arrays per sweep in `results/`. Jobs that did not finish
leave zeros, so check the Slurm logs first.

## Picking the best values

Use the same N (`--num-values`) as in the sweep:

```python
import numpy as np
from microvasc.optimization.parameter_fscore import alpha_c_ranges, beta_range, tau_range

N = 100
F = np.load("results/alpha_c_micro_fscores.npy")
i, j = np.unravel_index(np.argmax(F), F.shape)
alpha_range, c_range = alpha_c_ranges(N)
alpha, c = alpha_range[j], c_range[i]

beta = beta_range(N)[np.argmax(np.load("results/beta_fscore.npy"))]
tau = tau_range(N)[np.argmax(np.load("results/tau_fscore.npy"))]
```

The scripts record the F-score, which equals the Dice coefficient. The Jaccard index is
J = F / (2 - F), so the best F-score also gives the best Jaccard index.
