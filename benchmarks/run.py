"""
Time the CPU methods of microvasc on synthetic vessel trees and, optionally, on a volume
from a .npy file.

Each case (one method on one input) runs in its own child process, so peak memory is measured
per case and the thread settings are in place before numpy is imported. A case is one warm-up
run, which also gives the peak memory, then --repeat timed runs. The results are printed as a
table and, with --output, written to a JSON file.

Run it as a script from a checkout with microvasc installed:

    python benchmarks/run.py --threads 1 --cpus 2 --output cpu.json
    python benchmarks/run.py --sizes --volume image.npy --mask mask.npy --root 10 64 64
"""
import argparse
import datetime
import importlib.metadata
import importlib.util
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

METHODS = ["otsu3d", "frangi", "bfrangi", "oof", "lee", "palagyi", "kline"]
SKELETON_METHODS = {"lee", "palagyi", "kline"}
PARAMETERS = {
    "otsu3d": {},
    "frangi": {"alpha": 0.5, "beta": 0.5, "c": 3, "scales": [1, 2, 3]},
    "bfrangi": {"tau": 0.75, "scales": [1, 2, 3]},
    "oof": {"radii": [1, 2, 3], "sigma": 1.0, "spacing": 1.0, "pad": True},
    "lee": {},
    "palagyi": {},
    "kline": {"dist_map_weight": 6, "min_branch_to_root": 10},
}
THREAD_VARIABLES = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]
SIZES = [64, 128, 256]
FRACTION = 0.03
SEED = 0
BACKGROUND = "black"
REPO = Path(__file__).resolve().parent.parent

# The main process only uses the standard library. On Linux a child process starts with the
# peak memory of its parent as its own ru_maxrss, so the parent must stay small. numpy and
# microvasc are imported only in the child processes below.


class InputError(Exception):
    """A problem with the files given on the command line."""


def max_rss() -> int:
    """Peak resident memory of this process so far, in bytes."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    return rss if sys.platform == "darwin" else rss * 1024


def run_case(task: Dict) -> Dict:
    """Time one method on one input. Runs in a child process."""
    threads = task["threads"]
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    # oof calls scipy.fft with workers=-1, and scipy reads os.cpu_count() once, when it is
    # imported. The variables above do not change that, so set the count before the import.
    os.cpu_count = lambda: threads
    if task["cpus"]:
        os.sched_setaffinity(0, task["cpus"])

    import numpy as np
    from microvasc.binarize import Binarizer
    from microvasc.skeleton import Skeletonizer

    method = task["method"]
    params = task["parameters"]
    data = np.load(task["mask"] if method in SKELETON_METHODS else task["volume"])
    binarizer = Binarizer(data, task["background"])
    skeletonizer = Skeletonizer()
    call = {
        "otsu3d": lambda: binarizer.otsu3d(),
        "frangi": lambda: binarizer.frangi(**params),
        "bfrangi": lambda: binarizer.bfrangi(**params),
        "oof": lambda: binarizer.oof(**params),
        "lee": lambda: skeletonizer.lee(data),
        "palagyi": lambda: skeletonizer.palagyi(data),
        "kline": lambda: skeletonizer.kline(data, tuple(task["root"]), **params),
    }[method]

    baseline = max_rss()
    call()
    peak = max_rss()
    times = []
    for _ in range(task["repeat"]):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)

    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"times_s": times, "peak_rss_bytes": peak, "baseline_rss_bytes": baseline,
            "cpus_used": cpus}


def make_synthetic(task: Dict) -> Dict:
    """Write a synthetic volume and mask to .npy files and describe them. Runs in a child process."""
    import hashlib
    import numpy as np
    from synthetic import vessel_tree

    size = task["size"]
    volume, mask, root = vessel_tree(size, FRACTION, SEED)
    np.save(task["volume"], volume)
    np.save(task["mask"], mask)
    return {
        "name": f"synthetic {size}^3", "kind": "synthetic", "shape": list(volume.shape),
        "dtype": str(volume.dtype), "background": BACKGROUND, "seed": SEED,
        "vessel_fraction": float(mask.mean()), "root": list(root),
        "volume_sha256": hashlib.sha256(volume.tobytes()).hexdigest(),
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
    }


def describe_file(task: Dict) -> Dict:
    """Check a volume from a file, and its mask and root if given, and describe them. Only file
    names go into the description, never full paths. Runs in a child process."""
    import hashlib
    import numpy as np

    volume = np.load(task["volume"])
    if volume.ndim != 3:
        raise InputError(f"--volume must be 3D, got shape {volume.shape}")
    record = {
        "name": Path(task["volume"]).name, "kind": "file", "shape": list(volume.shape),
        "dtype": str(volume.dtype), "background": task["background"],
        "volume_file": Path(task["volume"]).name,
        "volume_sha256": hashlib.sha256(volume.tobytes()).hexdigest(),
    }
    if task["mask"] is None:
        return record

    mask = np.load(task["mask"])
    if mask.shape != volume.shape:
        raise InputError(f"--mask has shape {mask.shape}, --volume has shape {volume.shape}")
    record.update({
        "mask_file": Path(task["mask"]).name, "mask_dtype": str(mask.dtype),
        "vessel_fraction": np.count_nonzero(mask) / mask.size,
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
    })
    root = task["root"]
    if root is not None:
        if any(not 0 <= c < n for c, n in zip(root, mask.shape)):
            raise InputError(f"--root {root} is outside the volume of shape {mask.shape}")
        if not mask[tuple(root)]:
            raise InputError(f"--root {root} is not a vessel voxel of --mask")
        record["root"] = root
    return record


def blas() -> Optional[Dict]:
    """Name and version of the BLAS numpy was built with (numpy 1.26 and later). Runs in a child
    process."""
    import numpy as np
    try:
        info = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return {"name": info.get("name"), "version": info.get("version")}
    except (TypeError, KeyError):
        return None


def run_task(task: Dict):
    if task["task"] == "case":
        return run_case(task)
    if task["task"] == "synthetic":
        return make_synthetic(task)
    if task["task"] == "file":
        return describe_file(task)
    if task["task"] == "blas":
        return blas()
    raise ValueError(f"unknown task {task['task']!r}")


def run_child(task: Dict, label: str):
    """Run a task in a new Python process and return its result."""
    command = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(task)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"{label} failed:\n{done.stderr}")
    return json.loads(done.stdout.splitlines()[-1])


def parse_cpus(text: str) -> List[int]:
    """'2', '0-7' or '0,2,4-5' to a sorted list of CPU numbers."""
    cpus = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        try:
            cpus.update(range(int(first), int(last or first) + 1))
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a CPU list: {text!r}")
    if not cpus or min(cpus) < 0:
        raise argparse.ArgumentTypeError(f"not a CPU list: {text!r}")
    return sorted(cpus)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def cpu_model() -> Optional[str]:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, check=True)
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or None


def governors(cpus: Optional[List[int]]) -> Optional[List[str]]:
    """CPU frequency governors of the CPUs used (Linux only)."""
    found = set()
    for cpu in cpus if cpus else range(os.cpu_count() or 0):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        try:
            found.add(path.read_text().strip())
        except OSError:
            pass
    return sorted(found) or None


def ram_bytes() -> Optional[int]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_info() -> Optional[Dict]:
    """Commit of this checkout, and whether tracked files differ from it."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None
    spec = importlib.util.find_spec("microvasc")
    in_repo = spec is not None and Path(spec.origin).resolve().is_relative_to(REPO)
    return {"commit": commit, "dirty": dirty, "microvasc_from_this_checkout": in_repo}


def machine_info(cpus: Optional[List[int]]) -> Dict:
    return {
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "governors": governors(cpus),
        "ram_bytes": ram_bytes(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: package_version(name) for name in
                     ["microvasc", "numpy", "scipy", "scikit-image", "scikit-fmm"]},
        "blas": run_child({"task": "blas"}, "BLAS lookup"),
        "git": git_info(),
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def print_row(*cells) -> None:
    print(f"{cells[0]:<9} {cells[1]:<16} {cells[2]:>10} {cells[3]:>10} {cells[4]:>10} {cells[5]:>10}",
          flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time the CPU methods of microvasc.")
    parser.add_argument("--sizes", type=positive_int, nargs="*", default=SIZES,
                        help="edge lengths of the synthetic volumes, at least 32 (default: 64 128 "
                             "256). Give --sizes with no values to run --volume only")
    parser.add_argument("--volume", type=Path,
                        help="also run on this 3D volume, a .npy file")
    parser.add_argument("--background", choices=["black", "white"], default="black",
                        help="background of --volume (default: black)")
    parser.add_argument("--mask", type=Path,
                        help="binary .npy mask of --volume, the input of lee, palagyi and kline. "
                             "Without it these methods skip --volume")
    parser.add_argument("--root", type=int, nargs=3, metavar=("I0", "I1", "I2"),
                        help="kline root in --mask, a vessel voxel. Without it kline skips --volume")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS,
                        help="methods to run (default: all)")
    parser.add_argument("--repeat", type=positive_int, default=3,
                        help="timed runs per case, after one warm-up run (default: 3)")
    parser.add_argument("--threads", type=positive_int, default=1,
                        help="threads for BLAS, OpenMP and scipy.fft (default: 1)")
    parser.add_argument("--cpus", type=parse_cpus,
                        help="run on these CPUs only, for example 2 or 0-7 (Linux only)")
    parser.add_argument("--output", type=Path, help="write the results to this JSON file")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpus and not hasattr(os, "sched_setaffinity"):
        parser.error("--cpus works on Linux only")
    if args.cpus and not set(args.cpus) <= os.sched_getaffinity(0):
        parser.error(f"--cpus must be among the CPUs available: {sorted(os.sched_getaffinity(0))}")
    if args.sizes and min(args.sizes) < 32:
        parser.error("--sizes must be at least 32")
    if not args.sizes and not args.volume and not args.child:
        parser.error("nothing to run: no --sizes and no --volume")
    if args.mask and not args.volume:
        parser.error("--mask needs --volume")
    if args.root and not args.mask:
        parser.error("--root needs --mask")
    for name in ["volume", "mask"]:
        path = getattr(args, name)
        if path and not path.is_file():
            parser.error(f"--{name}: no such file: {path}")
    return args


def main() -> None:
    args = parse_args()
    if args.child:
        try:
            print(json.dumps(run_task(json.loads(args.child))))
        except InputError as err:
            sys.exit(str(err))
        return

    methods = [m for m in METHODS if m in args.methods]
    skipped = []
    if "kline" in methods and importlib.util.find_spec("skfmm") is None:
        methods.remove("kline")
        skipped.append({"method": "kline", "reason": "scikit-fmm is not installed"})
        print("kline skipped: scikit-fmm is not installed")

    # The volume from a file is checked before the synthetic runs, so a bad file fails at once
    file_input = None
    if args.volume:
        files = {"volume": str(args.volume.resolve()),
                 "mask": str(args.mask.resolve()) if args.mask else None}
        task = {"task": "file", "background": args.background, "root": args.root, **files}
        record = run_child(task, f"reading {args.volume.name}")
        if not args.mask:
            missing, reason = [m for m in methods if m in SKELETON_METHODS], "no --mask given"
        else:
            missing, reason = [m for m in methods if m == "kline" and not args.root], "no --root given"
        if missing:
            skipped += [{"method": m, "input": record["name"], "reason": reason} for m in missing]
            print(f"{', '.join(missing)} skipped on {record['name']}: {reason}")
        file_input = (record, files, [m for m in methods if m not in missing])

    output = {
        "machine": machine_info(args.cpus),
        "settings": {"threads": args.threads, "cpus": args.cpus, "repeat": args.repeat,
                     "thread_variables": THREAD_VARIABLES},
        "parameters": {m: PARAMETERS[m] for m in methods},
        "skipped": skipped,
        "inputs": [],
        "results": [],
    }

    mib = 2 ** 20

    def run_methods(record: Dict, files: Dict, input_methods: List[str]) -> None:
        output["inputs"].append(record)
        name = record["name"]
        for method in input_methods:
            task = {"task": "case", "method": method, "parameters": PARAMETERS[method],
                    "background": record["background"], "root": record.get("root"),
                    "repeat": args.repeat, "threads": args.threads, "cpus": args.cpus, **files}
            result = run_child(task, f"{method} on {name}")
            times = result["times_s"]
            row = {"method": method, "input": name, "median_s": statistics.median(times),
                   "min_s": min(times), **result}
            output["results"].append(row)
            print_row(method, name, f"{row['median_s']:.3f}", f"{row['min_s']:.3f}",
                      f"{row['peak_rss_bytes'] / mib:.0f}",
                      f"{(row['peak_rss_bytes'] - row['baseline_rss_bytes']) / mib:.0f}")

    print_row("method", "input", "median s", "min s", "peak MiB", "added MiB")
    with tempfile.TemporaryDirectory() as tmp:
        for size in sorted(set(args.sizes)):
            files = {"volume": str(Path(tmp, f"volume_{size}.npy")),
                     "mask": str(Path(tmp, f"mask_{size}.npy"))}
            record = run_child({"task": "synthetic", "size": size, **files},
                               f"synthetic {size}^3")
            run_methods(record, files, methods)
    if file_input:
        run_methods(*file_input)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
