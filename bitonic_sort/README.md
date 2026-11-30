# Bitonic Sort (CUDA C++)

A deterministic, comparison-based **Bitonic Sort** implementation in NVIDIA CUDA C++ with an automated correctness & performance suite, Slurm batch scripts, NVIDIA Nsight Systems (`nsys`) profiling, and a LaTeX technical report.

---

## Folder Structure

```text
bitonic_sort/
├── bitonic_sort.cu                  # CUDA kernel, CPU reference, and 22-case test/benchmark suite
├── bitonic_sort_report_16957.nsys-rep # Saved Nsight Systems report (Job 16957)
├── scripts/
│   ├── test_slurm.sh                # Slurm script to run ./bitonic_sort (partition: gpu02)
│   └── profiling_bitonic.sh         # Slurm script to profile with nsys (partition: gpu03)
├── output/
│   └── 16957.out                    # Sample Slurm stdout log (22/22 tests passed)
└── nsys_profiling_screenshots/
    ├── bitonic.png                  # Nsight Systems timeline view
    └── profiling_terminal_output.png
```

---

## Step-by-Step Execution Flow

### 1. Navigate & Prepare Directories
Move into the `bitonic_sort` directory and ensure `output/` and `error/` exist for Slurm logs:
```bash
cd bitonic_sort
mkdir -p output error
```

### 2. Load CUDA Toolkit & Compile
```bash
module purge && module load cuda/11.3
nvcc -O2 -std=c++14 -lineinfo -arch=sm_80 bitonic_sort.cu -o bitonic_sort
```

### 3. Run Directly (Interactive / Local GPU)
* **Full 22-test suite** (10 edge-case correctness tests + 12 power-of-two performance benchmarks from `N = 16` to `4,194,304`):
  ```bash
  ./bitonic_sort
  ```
* **Single-size mode** (power-of-two `N` only, useful for targeted profiling):
  ```bash
  ./bitonic_sort 1048576
  ```

### 4. Run & Profile via Slurm
* **Submit correctness & benchmark job** (`1` GPU, `16 GB` RAM, `gpu02` partition):
  ```bash
  sbatch scripts/test_slurm.sh
  ```
* **Submit Nsight Systems profiling job** (`1` GPU, `16 GB` RAM, `gpu03` partition — generates `output/bitonic_sort_report_<JOB_ID>.nsys-rep`):
  ```bash
  sbatch scripts/profiling_bitonic.sh
  ```
* **Monitor job & inspect logs:**
  ```bash
  squeue -u $USER
  cat output/<JOB_ID>.out
  ```

### 5. Extract Nsight Systems (`nsys`) Statistics
Run `nsys stats` on the generated `.nsys-rep` file (replace `16957` with your Slurm Job ID if running a new job):
```bash
/opt/nvidia/nsight-systems/2023.1.2/target-linux-x64/nsys stats \
    output/bitonic_sort_report_16957*.nsys-rep
```
You can also open `bitonic_sort_report_16957.nsys-rep` in the **NVIDIA Nsight Systems GUI** to inspect the timeline view (see `nsys_profiling_screenshots/bitonic.png`).

### 6. Build the LaTeX Report (Optional)
```bash
pdflatex bitonic_sort_report.tex
```

---

## Verified Summary (Slurm Job `16957`)
* **Tests:** `22/22` passed (`10` correctness edge cases + `12` random-array sizes up to $2^{22}$).
* **Peak Performance ($N = 4{,}194{,}304$):** CPU `2819.64 ms` vs. GPU Kernel `16.13 ms` (**174.77x** speedup) and Total GPU `19.77 ms` (**142.63x** speedup).
* **Profiling (`nsys stats`):** `1,202` `bitonicSortKernel` launches (`22.28 ms` total kernel time), `22.372 MB` HtoD and `22.372 MB` DtoH transferred.
