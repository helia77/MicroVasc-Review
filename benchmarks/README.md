# Benchmarks

`run.py` times the CPU methods of microvasc (otsu3d, frangi, bfrangi, oof, lee, palagyi, kline)
and measures their peak memory. It runs on synthetic vessel trees and, if you give one, on a
volume from a `.npy` file. The results are printed as a table and can be written to JSON.

These scripts are not part of the installed package, and the tests and CI do not run them.

## Install

From a checkout:

```bash
pip install -e ".[kline]"
```

kline needs scikit-fmm, which the `kline` extra installs. Without it kline is skipped, with one
printed line, and the other methods still run. kerautret is not included, because it runs an
external program on a mesh.

The script is tested on Linux. It uses the `resource` module, so it does not run on Windows.

## Run

A quick check, one timed run per method on 64^3:

```bash
python benchmarks/run.py --sizes 64 --repeat 1
```

A full run on 64^3, 128^3 and 256^3, one thread, pinned to CPU 2:

```bash
python benchmarks/run.py --threads 1 --cpus 2 --output cpu-1-thread.json
```

The full run takes several minutes, most of it at 256^3, where frangi needs about 4.5 GB of memory.

A volume of your own, with its mask and a kline root, without the synthetic volumes:

```bash
python benchmarks/run.py --sizes --volume image.npy --mask mask.npy --root 10 64 64
```

## Flags

| Flag | Meaning |
| --- | --- |
| `--sizes N ...` | Edge lengths of the synthetic volumes, at least 32 (default: 64 128 256). `--sizes` with no values runs only the `--volume` file. |
| `--volume PATH` | Also run on this 3D `.npy` volume. |
| `--background black\|white` | Background of `--volume` (default: black). The synthetic volumes are always black. |
| `--mask PATH` | Binary `.npy` mask of `--volume`, the same shape. Any nonzero voxel is a vessel. lee, palagyi and kline run on the mask. Without it they skip `--volume`. |
| `--root I0 I1 I2` | kline root, an index along array axes 0, 1 and 2. It must be a vessel voxel of `--mask`. Without it kline skips `--volume`. |
| `--methods M ...` | Methods to run (default: all). |
| `--repeat N` | Timed runs per case, after one warm-up run (default: 3). |
| `--threads N` | Threads for BLAS, OpenMP and scipy.fft (default: 1). |
| `--cpus LIST` | Run only on these CPUs, for example `2`, `0-7` or `0,2,4-5`. Linux only. |
| `--output PATH` | Write the results to this JSON file. |

`--mask` needs `--volume`, and `--root` needs `--mask`. The file is checked before anything is
timed: a volume that is not 3D, a mask of another shape, or a root off the mask stops the run
with a short message.

## How it measures

Each case (one method on one input) runs in its own Python process. The process sets the thread
settings, imports microvasc, loads the input, runs the method once as a warm-up, then runs it
`--repeat` times. Only the method call is timed, with `time.perf_counter`. The warm-up run is not
timed.

Synthetic inputs come from `synthetic.py`: a tree of tubes with seed 0, vessels in 3% of the
voxels at every size, bright vessels on a dark background (uint8). The filters run on the image,
the skeleton methods on the tree mask, and kline starts at the tree root. The inputs are written
to a temporary folder and deleted at the end.

frangi, bfrangi and oof use the values of the Python example in
[docs/binarize.md](../docs/binarize.md). The other parameters are the defaults. All of them are
in `PARAMETERS` in `run.py` and in the JSON output. The filters are timed without a threshold.

## Threads and CPUs

Set both, and keep them the same in runs you want to compare. `--threads N` sets
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` before numpy is imported. oof calls
`scipy.fft` with `workers=-1`, which ignores these variables and uses `os.cpu_count()`, so the
script also makes `os.cpu_count()` return N.

`--cpus` pins the process to those CPUs. Without it the operating system can move the process
between cores during a run. This matters most on CPUs with two kinds of cores, such as
performance and efficiency cores: the same method runs slower on an efficiency core, so an
unpinned run can land on either kind and give different times. Pin to cores of one kind, and give
at least as many CPUs as threads. On Linux, `lscpu --extended` shows the maximum clock of each
CPU, which tells the two kinds apart.

The CPU frequency governor also changes the times. The script records it but does not change it.

## Output

The table has one row per case:

| Column | Meaning |
| --- | --- |
| median s, min s | Median and minimum of the timed runs, in seconds. |
| peak MiB | Peak resident memory of the process, up to the end of the warm-up run. |
| added MiB | Peak minus the baseline, the peak after imports and input load. |

"added MiB" is a lower bound. Peak memory is a high-water mark, so a method whose own peak stays
below the baseline shows less than it uses, down to 0. "peak MiB" is what the whole case needed.

The JSON file has these fields. Memory is in bytes and times in seconds. It holds file names
only, never full paths, and no host or user name.

| Field | Meaning |
| --- | --- |
| `machine.cpu_model`, `logical_cpus`, `ram_bytes` | CPU model, number of logical CPUs, total memory. |
| `machine.governors` | CPU frequency governors of the CPUs used (Linux only). |
| `machine.os`, `os_release`, `architecture`, `python` | Operating system, kernel release, machine type, Python version. |
| `machine.packages` | Versions of microvasc, numpy, scipy, scikit-image and scikit-fmm (null if not installed). |
| `machine.blas` | Name and version of the BLAS numpy was built with. |
| `machine.git.commit` | Commit of this checkout. |
| `machine.git.dirty` | True if tracked files differ from that commit. Untracked files are ignored. |
| `machine.git.microvasc_from_this_checkout` | True if the microvasc that ran is this checkout, not another installed copy. |
| `machine.date_utc` | Start of the run. |
| `settings` | `threads`, `cpus` (null if not pinned), `repeat`, and the thread variables that were set. |
| `parameters` | Parameters of each method that ran. |
| `skipped` | Methods that did not run: `method`, `reason`, and `input` if only one input was skipped. |
| `inputs[].name`, `kind` | Name used in the results, and `synthetic` or `file`. |
| `inputs[].shape`, `dtype`, `background` | Shape, data type and background of the volume. |
| `inputs[].seed` | Seed of a synthetic volume. |
| `inputs[].volume_file`, `mask_file`, `mask_dtype` | File names and mask data type of a file input. |
| `inputs[].vessel_fraction` | Fraction of nonzero voxels in the mask. |
| `inputs[].root` | kline root. |
| `inputs[].volume_sha256`, `mask_sha256` | SHA-256 of the array data (not of the file), to check that two runs used the same input. |
| `results[].method`, `input` | The case. |
| `results[].times_s`, `median_s`, `min_s` | All timed runs, their median and minimum. |
| `results[].peak_rss_bytes`, `baseline_rss_bytes` | Peak memory and the baseline, as in the table. |
| `results[].cpus_used` | CPUs the process could run on (null where this is not known). |

Two runs can be compared when their inputs have the same SHA-256 and their parameters and
settings match.
