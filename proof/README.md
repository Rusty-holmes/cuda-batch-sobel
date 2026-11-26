# Execution proof

This folder contains the output from one CUDA run over a batch of 256 input images.

- `run.log` records dataset generation, the detected CUDA device, batch size, kernel time and throughput, then the independent correctness check.
- `verification.json` reports the exact number of input/output pixels compared and the mismatch count.
- `contact_sheet.png` shows eight input images beside their GPU Sobel outputs.
- `gpu_info.txt` records the `nvidia-smi` device information present at run time.

Regenerate these files with `./run.ps1` on Windows or `make run` on a CUDA-enabled Linux machine.
