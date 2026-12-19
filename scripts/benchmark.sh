#!/usr/bin/env bash
# Repeated benchmark runner for HistogramEqualization.
# Run from the repository root: bash scripts/benchmark.sh
#
# Optional overrides:
#   RUNS=5 WARMUPS=1 THREADS="1 2 4 8" PROCESSES="1 2 4 8"
#   IMAGES="Data/Input/image.png Data/Input/Benchmark/large.png"

set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BINARY="${BINARY:-build/histogram}"
RUNS="${RUNS:-5}"
WARMUPS="${WARMUPS:-1}"
THREADS=(${THREADS:-1 2 4 8})
PROCESSES=(${PROCESSES:-1 2 4 8})
IMAGES_TEXT="${IMAGES:-Data/Input/image.png Data/Input/Benchmark/large.png Data/Input/Benchmark/xlarge.png}"
read -r -a IMAGES <<< "$IMAGES_TEXT"

COMPARISON_CSV="Data/Output/comparison.csv"
RESULT_ROOT="Data/Output/Benchmark/Repeated"
SUMMARY_CSV="$RESULT_ROOT/summary.csv"

die() { echo "ERROR: $*" >&2; exit 1; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || die "RUNS must be a positive integer."
[[ "$WARMUPS" =~ ^[0-9]+$ ]] || die "WARMUPS must be zero or a positive integer."
[[ -x "$BINARY" ]] || die "Executable not found: $BINARY. Compile main.cpp first."
for image in "${IMAGES[@]}"; do [[ -f "$image" ]] || die "Input image not found: $image"; done
command -v mpirun >/dev/null 2>&1 || die "mpirun was not found."
command -v python3 >/dev/null 2>&1 || die "python3 was not found."
mkdir -p "$RESULT_ROOT"

run_one() {
    local mode="$1" image="$2" workers="$3" run_number="$4" is_warmup="$5"
    local output_dir="$RESULT_ROOT/$(basename "${image%.*}")/$mode"
    local label="${mode}_${workers}"
    local destination
    local mpi_processes=1
    [[ "$mode" == "mpi" ]] && mpi_processes="$workers"

    # Option 4 runs sequential + OpenMP + MPI and checks exact output equality.
    # Isolate OpenMP scaling with one MPI process, and MPI scaling with one OpenMP thread.
    local input
    input=$(printf '4\n%s\n%s\n' "$image" "$([[ "$mode" == "openmp" ]] && echo "$workers" || echo 1)")

    mkdir -p "$output_dir"
    echo "[$mode] image=$image workers=$workers run=$run_number"
    if ! printf '%s' "$input" | OMP_NUM_THREADS="$([[ "$mode" == "openmp" ]] && echo "$workers" || echo 1)" mpirun -np "$mpi_processes" "$BINARY" > "$output_dir/latest.log" 2>&1; then
        cat "$output_dir/latest.log" >&2
        die "Benchmark execution failed: $label, $image, run $run_number"
    fi

    [[ -s "$COMPARISON_CSV" ]] || die "Program did not create $COMPARISON_CSV"
    if ! grep -q '^OpenMP,' "$COMPARISON_CSV" || ! grep -q '^MPI,' "$COMPARISON_CSV"; then
        cat "$COMPARISON_CSV" >&2
        die "Comparison CSV is missing expected rows."
    fi
    if grep -Eq '^(OpenMP|MPI),.*,(false|0)$' "$COMPARISON_CSV"; then
        cat "$COMPARISON_CSV" >&2
        die "Pixel correctness check failed."
    fi

    if [[ "$is_warmup" == "yes" ]]; then echo "  warm-up completed (not recorded)"; return; fi
    destination="$output_dir/${label}_run_${run_number}.csv"
    cp "$COMPARISON_CSV" "$destination"
    echo "  saved: $destination"
}

echo "Histogram Equalization benchmark"
echo "Measured runs: $RUNS | Warm-ups per configuration: $WARMUPS"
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
echo "Creating median summary: $SUMMARY_CSV"
python3 - "$RESULT_ROOT" "$SUMMARY_CSV" <<'PY'
import csv, glob, os, statistics, sys
root, summary_path = sys.argv[1:3]
fields = ["image", "mode", "workers", "runs", "median_time_ms",
          "median_sequential_ms", "speedup_vs_median_sequential",
          "efficiency", "all_correct"]
os.makedirs(os.path.dirname(summary_path), exist_ok=True)
with open(summary_path, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for mode in ("openmp", "mpi"):
        for filename in glob.glob(os.path.join(root, "*", mode, f"{mode}_*_run_*.csv")):
            pass
        configs = set()
        for filename in glob.glob(os.path.join(root, "*", mode, f"{mode}_*_run_*.csv")):
            name = os.path.basename(filename)
            config = name.split("_run_")[0]
            configs.add((os.path.basename(os.path.dirname(os.path.dirname(filename))), config))
        for image, config in sorted(configs):
            files = glob.glob(os.path.join(root, image, mode, config + "_run_*.csv"))
            parallel_times, sequential_times, correct = [], [], []
            for filename in files:
                with open(filename, newline="") as csvfile:
                    rows = list(csv.DictReader(csvfile))
                p = next((r for r in rows if r["implementation"].lower() == mode), None)
                s = next((r for r in rows if r["implementation"] == "Sequential"), None)
                if p and s:
                    parallel_times.append(float(p["time_ms"]))
                    sequential_times.append(float(s["time_ms"]))
                    correct.append(p["correct"].strip().lower() == "true")
            if not parallel_times:
                continue
            workers = int(config.rsplit("_", 1)[1])
            med_p = statistics.median(parallel_times)
            med_s = statistics.median(sequential_times)
            speedup = med_s / med_p if med_p else 0.0
            writer.writerow({
                "image": image, "mode": mode, "workers": workers,
                "runs": len(parallel_times), "median_time_ms": f"{med_p:.6f}",
                "median_sequential_ms": f"{med_s:.6f}",
                "speedup_vs_median_sequential": f"{speedup:.6f}",
                "efficiency": f"{speedup/workers:.6f}",
                "all_correct": str(all(correct)).lower()
            })
print(f"Summary written to {summary_path}")
PY

echo
echo "Benchmark complete."
echo "Raw CSV files: $RESULT_ROOT/<image>/<mode>/"
echo "Median summary: $SUMMARY_CSV"
