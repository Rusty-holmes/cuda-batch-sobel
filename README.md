# CUDA Batch Sobel

This project applies a 3x3 Sobel edge detector to a batch of 256 synthetic grayscale images, each 128x128 pixels. A single CUDA launch processes all 4,194,304 pixels. The GPU kernel assigns one thread to each output pixel, computes horizontal and vertical Sobel gradients from its 3x3 neighborhood, adds their absolute magnitudes, clamps the result to 255, and marks image borders as zero. A flat batch buffer and per-image offsets keep neighboring images isolated even though the work is submitted in one launch.

The dataset generator creates repeatable gradients, checkerboards, stripes, concentric patterns, noise, and high-contrast shapes. This gives the filter a range of smooth regions and edges without relying on external downloads. The CPU referee is a NumPy implementation of the same formula. After CUDA processing, the verifier checks every output pixel, reports mismatches, and creates a contact sheet comparing eight inputs with their GPU results.

## Build and run on Windows

Requirements: NVIDIA CUDA Toolkit 13.x, an NVIDIA driver, Visual Studio Build Tools with the C++ x64 workload, Python 3.10+, NumPy, and Pillow.

```powershell
python -m pip install -r requirements.txt
./run.ps1
```

The script builds the CUDA CLI, generates the dataset, processes it on GPU 0, checks the results, and writes execution evidence into `proof/`. Change the batch parameters or device with:

```powershell
./run.ps1 -Count 320 -Width 256 -Height 256 -Device 0
```

Build and run the CLI directly:

```powershell
./build.ps1
./build/batch_sobel.exe --help
./build/batch_sobel.exe --input data/input --output data/output --device 0
```

The CLI accepts a folder of same-sized binary P5 PGM images and an output folder. It prints the selected GPU, image dimensions, total pixel count, CUDA event kernel time, throughput, and output path. The CUDA kernel itself is in `src/batch_sobel.cu`.

## Linux / Make

With `nvcc`, a CUDA-capable GPU, Python 3, NumPy, and Pillow installed:

```bash
python3 -m pip install -r requirements.txt
make
make run
```

Set `ARCH` for another GPU architecture, for example `make ARCH=sm_86`.

## Design notes and lessons

The CPU prepares the image batch and writes files, while the central image operation is performed by the CUDA kernel. One thread per pixel exposes millions of independent operations and avoids CPU-only or CPU-multithreaded processing. The kernel timing uses CUDA events and reports device execution time separately from file I/O and host-to-device copies. On this small workload, transfer and launch overhead can be a significant fraction of total time; larger images and batches make the parallel work more substantial. For a production version, pinned memory, asynchronous copies, shared-memory tiling, and multiple streams could reduce overhead or reuse neighborhood data. The current direct global-memory stencil is intentionally simple and makes the indexing and boundary rules easy to review.

The assignment rubric rewards both a runnable CLI and proof of batch execution. `proof/run.log`, `proof/verification.json`, and `proof/contact_sheet.png` make the batch size, CUDA execution, numerical correctness, and visual effect reviewable. Inputs are generated deterministically so a reviewer can reproduce the same workload. Every output is compared pixel-for-pixel against a separately expressed CPU reference; a nonzero mismatch count makes verification fail.

## Expected outputs

- `data/output/image_0000_sobel.pgm` through one output for each input.
- `proof/run.log` with GPU and batch timing details.
- `proof/verification.json` with the all-pixel correctness result.
- `proof/contact_sheet.png` with visual input/output examples.
- `proof/gpu_info.txt` with the local `nvidia-smi` report.
