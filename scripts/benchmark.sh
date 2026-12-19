#!/usr/bin/env bash
# Reproducible, non-interactive benchmark runner.
# Run from the repository root: bash scripts/benchmark.sh
#
# Optional overrides:
#   RUNS=10 WARMUPS=2 THREADS="1 2 4 8" PROCESSES="1 2 4 8"
#   IMAGES="Data/Input/image.png Data/Input/Benchmark/large.png"
#   BINARY=build/histogram RESULTS_DIR=Data/Output/Benchmark

set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BINARY="${BINARY:-build/histogram}"
RUNS="${RUNS:-5}"
WARMUPS="${WARMUPS:-1}"
read -r -a THREADS <<< "${THREADS:-1 2 4 8}"
read -r -a PROCESSES <<< "${PROCESSES:-1 2 4 8}"
read -r -a IMAGES <<< "${IMAGES:-Data/Input/image.png Data/Input/Benchmark/large.png Data/Input/Benchmark/xlarge.png}"
RESULTS_DIR="${RESULTS_DIR:-Data/Output/Benchmark}"
COMPARISON_CSV="Data/Output/comparison.csv"

die() { echo "ERROR: $*" >&2; exit 1; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || die "RUNS must be a positive integer."
[[ "$WARMUPS" =~ ^[0-9]+$ ]] || die "WARMUPS must be zero or a positive integer."
[[ -x "$BINARY" ]] || die "Executable not found: $BINARY. Compile main.cpp first."
command -v mpirun >/dev/null 2>&1 || die "mpirun was not found."
command -v python3 >/dev/null 2>&1 || die "python3 was not found."
(("${#IMAGES[@]}" > 0)) || die "No input images configured."
(("${#THREADS[@]}" > 0)) || die "No OpenMP thread counts configured."
(("${#PROCESSES[@]}" > 0)) || die "No MPI process counts configured."
for image in "${IMAGES[@]}"; do [[ -f "$image" ]] || die "Input image not found: $image"; done
for n in "${THREADS[@]}" "${PROCESSES[@]}"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "Worker counts must be positive integers."; done

# A unique run directory prevents stale measurements from previous runs mixing in.
RUN_ID="$(date +%Y%m%d_%H%M%S)_$"
RESULT_ROOT="$RESULTS_DIR/$RUN_ID"
RAW_DIR="$RESULT_ROOT/raw"
mkdir -p "$RAW_DIR" Data/Output

run_one() {
    local mode="$1" image="$2" workers="$3" run_number="$4" warmup="$5"
    local mpi_processes=1 omp_threads=1
    [[ "$mode" == "openmp" ]] && omp_threads="$workers"
    [[ "$mode" == "mpi" ]] && mpi_processes="$workers"

    local image_key
    image_key="$(basename "${image%.*}")"
    local config_dir="$RAW_DIR/$image_key/$mode"
    mkdir -p "$config_dir"

    echo "[$mode] image=$image workers=$workers run=$run_number/$RUNS"
    if ! OMP_NUM_THREADS="$omp_threads" mpirun --oversubscribe -np "$mpi_processes" \
        "$BINARY" --benchmark "$image" "$omp_threads" > "$config_dir/latest.log" 2>&1; then
        cat "$config_dir/latest.log" >&2
        die "Execution failed: mode=$mode image=$image workers=$workers run=$run_number"
    fi

    [[ -s "$COMPARISON_CSV" ]] || die "Missing comparison output: $COMPARISON_CSV"
    if ! python3 - "$COMPARISON_CSV" "$mode" <<'PY'
import csv, sys
path, mode = sys.argv[1:]
with open(path, newline="") as f:
    rows = list(csv.DictReader(f))
expected = {"Sequential", "OpenMP", "MPI"}
if {r["implementation"] for r in rows} != expected:
    raise SystemExit("Comparison CSV is missing implementation rows.")
if not all(r["correct"].strip().lower() == "true" for r in rows):
    raise SystemExit("At least one implementation failed exact pixel comparison.")
if not all(float(r["time_ms"]) > 0 for r in rows):
    raise SystemExit("Invalid non-positive timing in comparison CSV.")
PY
    then
        cat "$COMPARISON_CSV" >&2
        die "Correctness or CSV validation failed."
    fi

    [[ "$warmup" == "yes" ]] && return
    cp "$COMPARISON_CSV" "$config_dir/${mode}_${workers}_run_${run_number}.csv"
}

echo "Histogram Equalization — benchmark suite"
echo "Run ID: $RUN_ID"
echo "Measured repetitions: $RUNS | Warm-ups: $WARMUPS"
echo "Images: ${IMAGES[*]}"
echo "OpenMP threads: ${THREADS[*]} | MPI processes: ${PROCESSES[*]}"
echo

for image in "${IMAGES[@]}"; do
    for workers in "${THREADS[@]}"; do
        for ((w=1; w<=WARMUPS; w++)); do run_one openmp "$image" "$workers" "$w" yes; done
        for ((r=1; r<=RUNS; r++)); do run_one openmp "$image" "$workers" "$r" no; done
    done
    for workers in "${PROCESSES[@]}"; do
        for ((w=1; w<=WARMUPS; w++)); do run_one mpi "$image" "$workers" "$w" yes; done
        for ((r=1; r<=RUNS; r++)); do run_one mpi "$image" "$workers" "$r" no; done
    done
done

echo
echo "Generating report-ready CSV files..."
python3 - "$RAW_DIR" "$RESULT_ROOT" "$RUNS" <<'PY'
import csv, glob, os, statistics, sys

raw_root, result_root, expected_runs = sys.argv[1], sys.argv[2], int(sys.argv[3])
raw_rows = []
summary_rows = []
fields = [
    "image", "width", "height", "pixels", "implementation", "workers", "runs",
    "mean_time_ms", "median_time_ms", "stddev_time_ms", "min_time_ms", "max_time_ms",
    "median_sequential_ms", "speedup", "efficiency", "all_correct"
]

for mode in ("openmp", "mpi"):
    configs = set()
    for path in glob.glob(os.path.join(raw_root, "*", mode, f"{mode}_*_run_*.csv")):
        filename = os.path.basename(path)
        config = filename.split("_run_")[0]
        image = os.path.basename(os.path.dirname(os.path.dirname(path)))
        configs.add((image, config))

    for image, config in sorted(configs):
        paths = sorted(glob.glob(os.path.join(raw_root, image, mode, config + "_run_*.csv")))
        parallel, sequential = [], []
        correctness = []
        metadata = None
        for path in paths:
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            by_name = {r["implementation"]: r for r in rows}
            implementation = {"openmp": "OpenMP", "mpi": "MPI"}[mode]\n            p, s = by_name[implementation], by_name["Sequential"]
            metadata = {k: p[k] for k in ("width", "height", "pixels")}
            parallel.append(float(p["time_ms"]))
            sequential.append(float(s["time_ms"]))
            correctness.append(p["correct"].strip().lower() == "true")
            raw_rows.append({
                "image": image, "implementation": implementation,
                "workers": p["workers"], "run": os.path.basename(path).split("_run_")[-1].removesuffix(".csv"),
                "time_ms": p["time_ms"], "sequential_time_ms": s["time_ms"],
                "speedup": f"{float(s['time_ms']) / float(p['time_ms']):.6f}",
                "correct": p["correct"], **metadata
            })

        if not parallel:
            continue
        workers = int(config.rsplit("_", 1)[1])
        med_p, med_s = statistics.median(parallel), statistics.median(sequential)
        summary_rows.append({
            "image": image, **metadata, "implementation": {"openmp": "OpenMP", "mpi": "MPI"}[mode],
            "workers": workers, "runs": len(parallel),
            "mean_time_ms": f"{statistics.mean(parallel):.6f}",
            "median_time_ms": f"{med_p:.6f}",
            "stddev_time_ms": f"{statistics.stdev(parallel) if len(parallel) > 1 else 0.0:.6f}",
            "min_time_ms": f"{min(parallel):.6f}", "max_time_ms": f"{max(parallel):.6f}",
            "median_sequential_ms": f"{med_s:.6f}",
            "speedup": f"{med_s / med_p if med_p else 0.0:.6f}",
            "efficiency": f"{(med_s / med_p / workers) if med_p else 0.0:.6f}",
            "all_correct": str(len(parallel) == expected_runs and all(correctness)).lower()
        })

with open(os.path.join(result_root, "summary.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary_rows)

raw_fields = ["image", "width", "height", "pixels", "implementation", "workers",
              "run", "time_ms", "sequential_time_ms", "speedup", "correct"]
with open(os.path.join(result_root, "raw_results.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(raw_rows)

if not summary_rows:
    raise SystemExit("No benchmark results were collected.")
if any(row["all_correct"] != "true" for row in summary_rows):
    raise SystemExit("One or more configurations are incomplete or incorrect.")
print(f"Summary: {os.path.join(result_root, 'summary.csv')}")
print(f"Raw results: {os.path.join(result_root, 'raw_results.csv')}")
print(f"Configurations summarized: {len(summary_rows)}")
PY

echo
echo "Benchmark suite completed successfully."
echo "Results: $RESULT_ROOT"
echo "Summary: $RESULT_ROOT/summary.csv"
echo "Raw per-run data: $RESULT_ROOT/raw_results.csv"
