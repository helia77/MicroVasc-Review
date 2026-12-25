# Benchmarks

`run.py` times the CPU methods of microvasc on fixed inputs: synthetic vessel trees at 64^3,
128^3 and 256^3, and optionally a volume of your own. Later speedups, for example a GPU backend,
can be measured against these numbers. These scripts are not part of the package and do not run
in CI.

## Run

From a checkout with microvasc installed:

```bash
python benchmarks/run.py --sizes 64 --repeat 1        # quick check, a few seconds
python benchmarks/run.py --cpus 2 --output cpu.json   # full run on CPU 2, several minutes
```

kline needs scikit-fmm (`pip install -e ".[kline]"`). Without it kline is skipped.

## Results

Each run prints a table with one row per method and input. "median s" is the median time of the
timed runs, and "peak MiB" is the most memory the run used. With `--output`, the same numbers go
to a JSON file, together with the settings and the machine details. Reference runs are kept in
`results/`.

For all options, run `python benchmarks/run.py --help`.
