# AGENTS.md

`fast-wma` (`whitematteranalysis`): headless Python + CUDA/Triton diffusion MRI tractography toolkit.

- Probe runtime and CLI commands: `wma doctor --json`, `wma list --json`, `wma <cmd> --help`.
- Run contract and unit tests: `pytest tests/test_repo_contracts.py` (full CI list in `.github/workflows/ci.yml`).
- MCP server (`wma mcp`, `[mcp]` extra), container images and Apptainer without root: [`doc/mcp.md`](doc/mcp.md).
