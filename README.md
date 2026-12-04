# Fast-WMA

Headless, GPU-accelerated WhiteMatterAnalysis (`whitematteranalysis`) for diffusion MRI streamline tractography registration, spectral fiber clustering, outlier removal, and white matter atlas parcellation.

## Install & Usage

```shell
pip install --no-build-isolation "git+https://github.com/xiaji/fast-wma.git@main"
wma doctor
wma list
wma org --help
```

MCP server for AI clients, the container images, and running them without root
(Apptainer): see [`doc/mcp.md`](doc/mcp.md).

## License & Attribution

Distributed under the [3D Slicer License v1.0](License.txt). Built upon SlicerDMRI/whitematteranalysis and NeuroDMRI/whitematteranalysis_gpu; see [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff).
