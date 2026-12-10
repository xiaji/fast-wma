# Fast-WMA: GPU-Accelerated WhiteMatterAnalysis (WMA)

[![CI](https://github.com/xiaji/fast-wma/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaji/fast-wma/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CUDA 12.4 | 12.8](https://img.shields.io/badge/CUDA-12.4%20%7C%2012.8-76B900.svg)](Dockerfile)
[![Container](https://img.shields.io/badge/GHCR-Docker%20%7C%20Apptainer-2496ED.svg)](.github/workflows/docker-publish.yml)
[![License: 3D Slicer](https://img.shields.io/badge/license-3D%20Slicer%20(BSD--style)-blue.svg)](License.txt)

**Fast-WMA** (`whitematteranalysis`) is a headless, CUDA/Triton-accelerated toolkit for **diffusion MRI (dMRI) streamline tractography registration, spectral fiber clustering, anatomical outlier removal, and Slicer-free ORG white matter atlas parcellation** (`wma org` / `wm_apply_ORG_atlas.py`). It supports the **ORG (`ORG-800FC-100HCP`)**, **East-West**, and **NABA** atlases via CLI, Python SDK, Docker/Apptainer containers, and an optional Model Context Protocol (MCP) server.

> [!NOTE]
> **Upstream Provenance**: Built upon **[SlicerDMRI/whitematteranalysis](https://github.com/SlicerDMRI/whitematteranalysis)** by Lauren J. O'Donnell, Fan Zhang, Isaiah Norton, et al. (Brigham and Women's Hospital, [3D Slicer License v1.0](License.txt)) and initial GPU/CPU acceleration from **[NeuroDMRI/whitematteranalysis_gpu](https://github.com/NeuroDMRI/whitematteranalysis_gpu)** by Yijie Li. See [NOTICE](NOTICE) for full attribution.

## Key Capabilities

- **Slicer-Free Headless Parcellation (Including UKF Multi-Tensor & LPS Inputs)**: Runs rigid, affine, and 3D cubic B-spline nonrigid parcellation end to end in a single Python process. Output `AnatomicalTracts` are sliced directly from native-space input streamlines (`0.0 mm` coordinate drift, bypassing whole-brain/per-cluster inverse transforms and `vtkBSplineTransform.Inverse()` Newton iterations), so UKF multi-tensor (`tensor1`/`tensor2`), DTI tensors, active vectors/normals, and `SPACE=LPS` tractograms (losslessly conjugated to `SPACE=RAS`) run completely Slicer-free without GUI or Xvfb. 3D Slicer (`-s`) is only needed for exotic `-t` pre-transforms unreadable by pure Python (or when `-s` / `WMA_ORG_ROUNDTRIP_HARDEN=1` is explicitly specified). Standalone `wma harden` (`wm_harden_transform.py`) rotates 9-component diffusion tensors via closed-form `3x3` preservation of principal directions (PPD, using exact $R T R^T$ on orthogonal/similarity transforms and CUDA `float64` or VTK analytical Jacobians on nonlinear B-splines while preserving FA/MD eigenvalues); pass `--drop-tensors` to strip tensor arrays before hardening, and note that Slicer 5.10.0 refuses composite `.tfm` blocks containing a `FixedParameters:` line (pure-Python hardening reads both forms).
- **CUDA/Triton & Multi-Threaded CPU Backends**: Accelerates pairwise streamline distances, Nyström spectral embedding, nearest centroids, analytic nonrigid B-spline gradients with precomputed sparse $W^T$ backward operators (`--nonrigid-analytic-grad`, supported on both PyTorch GPU/CPU and no-torch SciPy CPU), CUDA/closed-form `3x3` PPD tensor reorientation, and batched k-means with custom Triton kernels and multi-GPU dispatch.
- **Zero-Intermediate Execution, 3-Stage Async Batching & Caching**: In-memory tract assembly (`--keep-intermediates 0`) avoids writing 800 intermediate cluster `.vtp` files, while multi-subject `run_batch` / `--input-dir` overlaps background next-subject prefetching, calling-thread GPU/CPU compute, and background LZ4 tract compression & atomic publish alongside `.npz` atlas caches and resident GPU state reuse.
- **Verified `float64` Numerical Fidelity**: Defaults to `float64` (`0.000e+00` max coordinate difference on 5,000-fiber parity checks and exact fiber-count parity on 340,795-streamline whole-brain tractograms), with opt-in `-gpu_float32` for maximum throughput.

## Whole-Brain ORG Parcellation Benchmarks

Measured on dual NVIDIA RTX 3090 GPUs (PyTorch `2.8.0+cu128`, Triton `3.4.0`, `ORG-RegAtlas-100HCP` + `ORG-800FC-100HCP`). Warm `float64` zero-intermediate (`--keep-intermediates 0`) output matches the full-intermediate GPU path (`--keep-intermediates 2`): `37,323` fibers across `76` `T_*.vtp` tracts on `sub-13086` (`340,795` input streamlines), with `0.000e+00` maximum coordinate difference on 5,000-fiber parity checks.

| Workload | Full-Intermediate GPU (`keep=2`) | Zero-Intermediate GPU (`keep=0`) | Speedup |
| --- | ---: | ---: | ---: |
| Whole-brain ORG (`sub-13086`, 341k fibers, `-r rig`, `float64` warm) | 125.2 s | **29.8 s** | **4.2x** |
| Whole-brain ORG (`sub-13086`, 341k fibers, `-r rig`, `float32` warm) | 125.2 s | **25.1 s** | **5.0x** |
| Persistent 2-subject batch (326k + 341k fibers, `-r rig`, `float64`) | — | **55.3 s** (21.2 s on 2nd subj) | Resident GPU reuse |
| Slicer-free nonrigid ORG (5k fibers, `-r nonrig`, `float64`) | 186.7 s | **54.3 s** | **3.4x** (`0.000e+00` diff) |

## Installation

Pure-Python packaging ([pyproject.toml](pyproject.toml), Python `>= 3.10`) intentionally excludes `torch` and `triton` from default dependencies so installation does not overwrite an existing CUDA PyTorch environment:

```shell
# Existing Conda / virtual GPU environment
pip install --no-build-isolation "git+https://github.com/xiaji/fast-wma.git@main"

# Optional extras: [h5] for ITK .h5 transforms, [mcp] for the `wma mcp` server
pip install --no-build-isolation "whitematteranalysis[h5] @ git+https://github.com/xiaji/fast-wma.git@main"
```

## Usage

### Unified CLI (`wma`)

Inspect runtime backends, available subcommands, and options directly from the CLI (`wma doctor --json`, `wma list --json`, `wma <cmd> --help`):

```shell
# Probe Python, VTK, CUDA/Triton, h5py, MCP, and atlas cache status
wma doctor

# Single-subject rigid+affine parcellation (auto-detects ORG, East-West, or NABA atlas)
wma org -i subject.vtp -o output_dir -a /path/to/ORG-Atlases -r rig -j 4 -gpu on

# Nonrigid B-spline parcellation with analytic gradients and sparse W^T backward (20x-100x faster nonrig)
wma org -i subject.vtp -o output_dir -a /path/to/ORG-Atlases -r nonrig --nonrigid-analytic-grad -j 4 -gpu on

# Persistent multi-subject batch parcellation
wma org --input-dir subjects/ -o batch_out -a /path/to/ORG-Atlases -r rig -j 4 -gpu on --continue-on-error

# Standalone pure-Python/VTK ITK transform hardening (.tfm or .h5; add -i to invert)
wma harden --pure-python -j 4 input_dir output_dir -t transform.tfm
```

Subject outputs are published atomically to `<output_dir>/<case_id>/AnatomicalTracts/T_*.vtp` alongside `qc_summary.json` (and `batch_qc_summary.json` in batch mode). All legacy `wm_*.py` scripts (including `wm_apply_ORG_atlas.py`) remain installed on `PATH`.

### Python SDK (`whitematteranalysis.pipelines`)

Typed single-subject and persistent multi-subject interfaces live in [whitematteranalysis/pipelines/org.py](whitematteranalysis/pipelines/org.py):

```python
from whitematteranalysis.pipelines import ORGParcellationPipeline, parcellate_subject

# Single subject
res = parcellate_subject("sub-01.vtp", "output_dir", "/path/to/ORG-Atlases", reg_mode="rig", jobs=4, gpu=True)
af_left = res.load_tract("T_AF_left")

# Multi-subject session with resident GPU & atlas reuse
with ORGParcellationPipeline("/path/to/ORG-Atlases", reg_mode="rig", jobs=4, gpu=True) as pipe:
    batch = pipe.run_batch("subjects_dir/", "batch_out/", continue_on_error=True)
    # Per-run overrides reuse the resident atlas; pipe.config is not changed.
    extra = pipe.run(
        "sub-02.vtp", "output_dir",
        reg_mode="nonrig", nonrigid_analytic_grad=True, keep_intermediates=1,
    )
```

`run()` and `run_batch()` accept `jobs`, `verbose`, `keep_intermediates`, `reg_mode`, `fiber_length`, `fiber_length_max`, `outlier_std`, `outlier_sigma`, and `nonrigid_analytic_grad` for one call. GPU settings are fixed per pipeline.

### Containers (Docker & Apptainer for Slurm HPC)

Prebuilt container images are published to `ghcr.io/xiaji/fast-wma` ([workflow](.github/workflows/docker-publish.yml)) with both `[h5]` and `[mcp]` extras included by default (`WMA_EXTRAS=h5,mcp`). Mount `/tmp/wma-cache` to persist atlas and Triton caches across runs.

| Image Tag | Base Runtime | Target Hosts |
| --- | --- | --- |
| `:latest`, `:cu124` *(default)* | `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` | NVIDIA driver `>= 550` (PTX 8.4) |
| `:cu128` | `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` | Blackwell / NVIDIA driver `>= 570` (PTX 8.7) |
| `:cpu` | `python:3.11-slim-bookworm` | CPU-only hosts |

```shell
# Docker
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v /data/subjects:/input:ro -v /data/ORG-Atlases:/atlas:ro \
  -v /data/output:/output -v /data/wma_cache:/tmp/wma-cache \
  ghcr.io/xiaji/fast-wma:latest \
  org --input-dir /input -o /output -a /atlas -r rig -j 4 -gpu on --continue-on-error

# Apptainer / Singularity (Slurm HPC; use scripts/oci_fetch.py on unstable links)
apptainer pull fast-wma-cu124.sif docker://ghcr.io/xiaji/fast-wma:latest
apptainer exec --nv \
  -B /data/subjects:/input:ro,/data/ORG-Atlases:/atlas:ro,/data/output:/output,/scratch/wma_cache:/tmp/wma-cache \
  fast-wma-cu124.sif \
  wma org --input-dir /input -o /output -a /atlas -r rig -j 4 -gpu on --continue-on-error
```

For the optional MCP server (`wma mcp`) and rootless Apptainer deployment on HPC clusters, see [doc/mcp.md](doc/mcp.md).

## Citation & Attribution

Distributed under the [3D Slicer Contribution and Software License Agreement v1.0](License.txt) (BSD-style; redistributions must include Part B). Full codebase provenance is recorded in [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff), crediting upstream `SlicerDMRI/whitematteranalysis`, initial GPU/CPU acceleration by Yijie Li, and Triton/SDK/container engineering by `xiaji`.

If you use WhiteMatterAnalysis or the ORG white matter atlas in your research, please cite:

1. Zhang, F., Wu, Y., Norton, I., Rathi, Y., Makris, N., & O'Donnell, L. J. (2018). An anatomically curated fiber clustering white matter atlas for consistent white matter tract parcellation across the lifespan. *NeuroImage*, 179, 429–447.
2. O'Donnell, L. J., Wells III, W. M., Golby, A. J., & Westin, C.-F. (2012). Unbiased groupwise registration of white matter tractography. *MICCAI*, 123–130.
3. O'Donnell, L. J., & Westin, C.-F. (2007). Automatic tractography segmentation using a high-dimensional white matter atlas. *IEEE Transactions on Medical Imaging*, 26(11), 1562–1575.

When using 3D Slicer or SlicerDMRI, please also cite Zhang et al., *JCO Clinical Cancer Informatics* (2020) and Norton et al., *Cancer Research* (2017).
