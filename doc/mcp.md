# MCP server (`wma mcp`)

`wma mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server.
AI clients (Claude Desktop, Claude Code, Cursor and others) can then inspect
tractograms and atlases, queue ORG parcellations and transform hardening, and read
QC results through 16 tools. The server is an optional extra: without it, the `wma` CLI and the
Python SDK are unchanged.

## Install

The server needs Python 3.10 or later (the package minimum) and the `mcp` extra:

```shell
pip install --no-build-isolation "whitematteranalysis[mcp] @ git+https://github.com/xiaji/fast-wma.git@main"
# or, in a checkout
pip install -e ".[mcp]"
```

Check the install. `optional.mcp` is the installed `mcp` version, or `null`:

```shell
wma doctor --json | python -c "import json,sys; print(json.load(sys.stdin)['optional']['mcp'])"
```

The server is started with `wma mcp ...` or with the `wma-mcp` script; both take
the same options.

## Start the server

### Local client over stdio

The client starts the server as a subprocess. Example client configuration:

```json
{
  "mcpServers": {
    "fast-wma": {
      "command": "/path/to/env/bin/wma-mcp",
      "args": ["--allowed-root", "/data", "--allowed-root", "/out", "--allowed-root", "/atlas"],
      "env": {"WMA_ATLAS_CACHE": "/persistent/wma-cache"}
    }
  }
}
```

In stdio mode, stdin and stdout carry only protocol messages. Pipeline output
(Python `print`, C libraries and subprocesses alike) goes to stderr and to the job
log, and anything that reads stdin (for example a Slicer subprocess) gets end of
file.

The server stops when the client exits, and a running job stops with it.

### Remote GPU server over Streamable HTTP

Run the server on the GPU host, bound to loopback, and reach it through SSH:

```shell
# on the GPU host
export WMA_MCP_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
wma mcp --transport streamable-http --host 127.0.0.1 --port 8765 \
  --allowed-root /data --allowed-root /out --allowed-root /atlas

# on your machine
ssh -N -L 8765:127.0.0.1:8765 user@gpu-host
```

Client configuration:

```json
{
  "mcpServers": {
    "fast-wma-gpu": {
      "url": "http://127.0.0.1:8765/mcp",
      "headers": {"Authorization": "Bearer <the token>"}
    }
  }
}
```

In HTTP mode, jobs keep running when a client disconnects. Any client can find
them again with `wma_list_jobs`.

### Container

The published images include the `mcp` extra: the Dockerfile's default is
`WMA_EXTRAS=h5,mcp`. An image built before that default has only `h5`; there
`docker run --rm ghcr.io/xiaji/fast-wma:cu124 mcp --help` exits with code 1 and
an install hint. To build an image yourself:

```shell
docker build --target gpu -t fast-wma:cu124 .   # WMA_EXTRAS=h5,mcp by default
```

Inside a container the server must listen on `0.0.0.0` (the container's own
loopback is not reachable through `docker -p`). Limit exposure on the host side
with `-p 127.0.0.1:8765:8765`. A non-loopback listener needs a token and
allowed roots (see [Security](#security)):

```shell
docker run --rm --gpus all -p 127.0.0.1:8765:8765 \
  -e WMA_MCP_AUTH_TOKEN -e WMA_ATLAS_CACHE=/tmp/wma-cache -e TRITON_CACHE_DIR=/tmp/wma-cache/triton \
  -v /data:/data:ro -v /out:/out -v /atlas:/atlas:ro -v wma-cache:/tmp/wma-cache \
  ghcr.io/xiaji/fast-wma:cu124 mcp --transport streamable-http --host 0.0.0.0 --port 8765 \
    --allowed-root /data --allowed-root /out --allowed-root /atlas \
    --allowed-host '127.0.0.1:*' --allowed-host 'localhost:*'
```

#### Apptainer (no root)

On a GPU host without Docker or root access, such as an HPC node, run the same
image with [Apptainer](https://apptainer.org). This needs unprivileged user
namespaces. The steps below were tested on Ubuntu 22.04 with Apptainer 1.6.0 (see
[Verified run](#verified-run)).

Install without root. Use the build from the Apptainer PPA for the host's Ubuntu
release; the GitHub release deb targets a newer Ubuntu and misses libraries on
22.04. Check the deb's SHA256 against the PPA's `Packages` index:

```shell
P=https://ppa.launchpadcontent.net/apptainer/ppa/ubuntu
curl -LO "$P/pool/main/a/apptainer/apptainer_1.6.0-1~jammy_amd64.deb"
dpkg-deb -x apptainer_1.6.0-1~jammy_amd64.deb ~/apptainer
mv ~/apptainer/etc ~/apptainer/var ~/apptainer/usr/   # relocated install reads <prefix>/etc and <prefix>/var
export PATH="$HOME/apptainer/usr/bin:$PATH"
apptainer version
```

Download the image with [`scripts/oci_fetch.py`](../scripts/oci_fetch.py), which
resumes after a dropped connection and checks each layer's sha256. Then build a
sandbox (about 7 GB). An image without the `mcp` extra (see [Container](#container))
needs it added to the sandbox, as the last command below does. Keep the download
and Apptainer's cache and temp files on a large disk:

```shell
git clone https://github.com/xiaji/fast-wma.git   # check out the commit the image was built from
# resumable download into an OCI layout dir (public ghcr.io images; needs curl)
python3 fast-wma/scripts/oci_fetch.py ghcr.io/xiaji/fast-wma:cu124 /scratch/oci-cu124

export APPTAINER_CACHEDIR=/scratch/ap-cache APPTAINER_TMPDIR=/scratch/ap-tmp
apptainer build --sandbox wma-sb oci:/scratch/oci-cu124   # no :tag after the dir
# or straight from the registry: docker://ghcr.io/xiaji/fast-wma:cu124
# On a host with an unstable network (fan93) this failed twice, part way through
# the 3.3 GB layer: HTTP/2 PROTOCOL_ERROR, then unexpected EOF with HTTP/1.1.
# Apptainer does not resume a pull, so use scripts/oci_fetch.py there.

# only for an image without the mcp extra
apptainer exec --cleanenv --containall --writable --bind fast-wma:/tmp/wma-src wma-sb \
  python -m pip install --no-cache-dir '/tmp/wma-src[h5,mcp]'
```

Apptainer shares the host network and has no `-p` mapping, so listen on
`127.0.0.1` (not `0.0.0.0`) and reach the server through `ssh -L`, as in
[Remote GPU server](#remote-gpu-server-over-streamable-http). Pass the token in
a mode-600 env file rather than on the command line. `--containall` gives the
container a private `/tmp`, so bind a cache directory to keep the atlas and
Triton caches across restarts:

```shell
umask 077
printf 'WMA_MCP_AUTH_TOKEN=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" > mcp-token.env

apptainer run --nv --cleanenv --containall \
  --env CUDA_VISIBLE_DEVICES=0 --env-file mcp-token.env \
  --bind /data:/data:ro,/out:/out,/atlas:/atlas:ro,/scratch/wma-cache:/tmp/wma-cache \
  wma-sb mcp --transport streamable-http --host 127.0.0.1 --port 8765 \
    --allowed-root /data --allowed-root /out --allowed-root /atlas

# on your machine
ssh -N -L 8765:127.0.0.1:8765 user@gpu-host
```

`--nv` binds the host's NVIDIA driver libraries; no other GPU setting was
needed. SIGTERM stops the server with a clean shutdown.

The images set `WMA_MCP_JOB_STORE=/tmp/wma-cache/mcp-jobs.json`, so the job
table is kept across restarts when `/tmp/wma-cache` is bound (as above) or is a
Docker volume. Without that, it is lost with the container. `wma_doctor` shows
`mcp_server.job_store.persistent`.

## Tools

| Tool | Kind | What it does |
|---|---|---|
| `wma_doctor` | read-only | Runtime report (same as `wma doctor --json`) plus an `mcp_server` block (number of allowed roots, pipeline cache size) |
| `wma_detect_atlas` | read-only | Checks an atlas directory; returns its family (ORG, East-West, NABA), resolved paths and expected outputs |
| `wma_list_tractograms` | read-only | Lists `.vtk` / `.vtp` files in a directory (optionally recursive) with the inferred `case_id` |
| `wma_inspect_tractogram` | read-only | Fiber and point counts and data arrays of one file, and `has_tensor_data` (a pure-Python harden job rotates those tensors; the Slicer engine refuses them). Legacy `.vtk` is read from its header only; `full_read=True` loads the whole file |
| `wma_parcellate_subject` | queues work | Queues one subject's ORG parcellation into `<output_dir>/<case_id>`. Returns a `job_id`. `async_mode=False` waits up to `wait_timeout_s` (max 600 s) and sends a progress notification per stage |
| `wma_parcellate_batch` | queues work | Queues several subjects as one job (wraps `ORGParcellationPipeline.run_batch()`; the atlas loads once). Inputs are `input_dir` or `input_files`; each subject goes to `<output_dir>/<case_id>`, plus `<output_dir>/batch_qc_summary.json`. Options `continue_on_error` and `skip_existing`. Returns a `job_id`; `async_mode=False` waits, as for one subject, with a progress notification per subject stage |
| `wma_harden_transform` | queues work | Queues a job that applies an ITK transform to every `.vtk` / `.vtp` file in `input_dir` and writes the results under the same names to `output_dir` (wraps `wma harden`). `transform` is one file (`-t`) or a directory of per-subject `.tfm` files (`-ts`). `engine` is `auto`, `pure_python` or `slicer` (the server's 3D Slicer). `split_output_dir` also writes the left, right and commissural fibers of each file. Pure Python rotates tensor data; `drop_tensors=True` removes it before hardening. `inverse=True` passes `-i`. `async_mode=False` waits, as for one subject |
| `wma_job_status` | read-only | Status, current stage (`stage`, `stage_index` of `stage_count`, `stage_elapsed_s`), per-stage times, log tail and, when finished, the result of one job (a subject's QC summary, a batch's counts, or the hardened files) |
| `wma_wait_job` | read-only | Waits up to `wait_timeout_s` (max 600 s) for any job, also one submitted with `async_mode=True`, and returns its status. While it waits it sends a progress notification per stage. A timeout leaves the job running |
| `wma_list_jobs` | read-only | Queued, running and recent jobs of this server process |
| `wma_read_qc` | read-only | Reads a subject `qc_summary.json` or a `batch_qc_summary.json` (file or its directory), with tract filters |
| `wma_list_atlas_tracts` | read-only | Lists the tract files a parcellation writes (`T_AF_left.vtp` and so on), per hemisphere folder. Each name is also the tract key in `qc_summary.json`. Without `atlas_dir`, the names come from the built-in list of the family (ORG 74, East-West 76, NABA 78). With `atlas_dir`, they come from the atlas itself, with extra `T_*.mrml` tracts and cluster counts |
| `wma_inspect_transform` | read-only | Checks an ITK transform (`.tfm`, `.txt`, `.h5`) before a job uses it: block types, parameter counts, and whether pure-Python hardening reads it. If it does not, the job needs the server's 3D Slicer (`--slicer`), and the reply says whether the server has one. A directory needs `case_id`, as in a job |
| `wma_compare_qc` | read-only | Compares the QC summaries of several subjects (directories, files or a batch summary): retained fibers, empty tracts, time. Flags failed and skipped subjects, low retention, slow runs, tracts that are empty here but not in most other subjects, and missing tract files. `tract_filter` adds per-tract fiber columns |
| `wma_cancel_job` | changes a job | Cancels a queued job (`cancelled: true`), or asks a running job to stop (`cancel_requested: true`): a harden job's subprocess is stopped at once, a subject or batch job stops when its current stage ends. The job ends `cancelled` and its output target is free again. A finished job is left as it is |
| `wma_clear_pipeline_cache` | frees memory | Closes the cached pipelines to free their GPU memory on a shared GPU. A running job keeps its pipeline until it ends; then that pipeline is closed too. The next job loads its atlas again |

`wma_parcellate_subject` takes the same settings as `parcellate_subject()` in the
SDK: `atlas_family`, `reg_mode`, `fiber_length`, `jobs`, `gpu`, `gpu_float32`,
`gpu_devices`, `nonrigid_analytic_grad`, and others. It never overwrites a
non-empty output directory: that job fails with `FileExistsError`. A second job
for the same `<output_dir>/<case_id>` while the first is queued or running is
refused at submit time.

`wma_parcellate_batch` takes the same settings, plus:

- `input_dir`: its `.vtk` / `.vtp` files, sorted by name, as `wma org` lists them
  (hidden names are left out). Or `input_files`: a list of files. Give exactly one.
  The `case_id` is the file name without its suffix; two inputs with one `case_id`
  are refused. A list file is not accepted, because the paths in it would bypass
  the allowed roots.
- `transform`: one file for every subject, or a directory with
  `itk_txform_<case_id>.tfm` or `<case_id>.tfm` for each subject.
- `continue_on_error` (default false): after a subject fails, run the others.
- `skip_existing` (default false): skip a subject whose output is complete. Without
  it, an existing non-empty `<output_dir>/<case_id>`, or an existing
  `batch_qc_summary.json`, refuses the whole request. With it, the job rewrites
  `batch_qc_summary.json`.

The subject list, and the per-subject transform when `transform` is a directory,
are checked against the allowed roots and fixed at submit time.

`wma_harden_transform` takes `input_dir`, `output_dir`, `transform`, `inverse`,
`jobs`, `skip_existing`, `engine` and `split_output_dir`.

- `transform` is one transform file for all inputs (`wma harden -t`), or a directory
  (`-ts`). A directory must hold exactly one `.tfm` file per input. Only `*.tfm`
  counts (lower case, as the script's glob). The inputs and the transforms pair by
  position, both sorted by name, as in `wma harden -ts`.
  - The submit reply and the result list the pairs in `transform_pairs`.
  - A pair whose transform name does not contain the input name (without suffix)
    adds an item to `warnings`. The job still runs: check the pairs.
  - Each transform file is checked against the allowed roots.
- `engine` picks the tool when the request is checked:
  - `pure_python`: linear, BSpline, or a composite of them. Another transform
    refuses the request; `wma_inspect_transform` tells you this in advance. A file
    with active vector or normal arrays fails the job: pure Python does not
    transform them.
  - `slicer`: the server's 3D Slicer (`--slicer`). Use it for other transforms,
    and for files with active vector or normal arrays. Without a server Slicer the
    request is refused. Slicer moves the points and transforms vectors and
    normals (see [Hardening with 3D Slicer on Linux](#hardening-with-3d-slicer-on-linux)).
  - `auto` (default): `pure_python` if it reads every transform, else `slicer` if
    the server has it, else the request is refused. The inputs are not read at
    submit time, so `auto` does not find vector or normal arrays: use
    `engine='slicer'` for them. `slicer_required_for_arrays` in
    `wma_inspect_tractogram` is true for vector, normal and tensor arrays.
  - Tensor data (active tensors, or any 9-component array in point or cell data):
    `pure_python` (and `auto` when it picks pure Python) rotates it with the
    transform. At each point it takes the Jacobian J of the transform and applies
    preservation of principal directions (Alexander et al. 2001): the main
    eigenvector goes to J·e1 (normalized), the plane of e1 and e2 goes to the plane
    of J·e1 and J·e2, and the eigenvalues are kept, so FA and MD do not change. The
    log names each rotated array. Linear transforms rotate cell-data tensors too; a
    nonlinear transform refuses them (it has no single Jacobian per cell). Pure
    Python also refuses a non-symmetric 9-component array, NaN or Inf values, and a
    transform whose Jacobian is singular or folds space.
  - The Slicer engine keeps tensor values as they are, so it refuses tensor data,
    with an error that names the arrays, unless `drop_tensors=True` (below). A file
    with tensors and active vectors or normals fails with both engines: pure Python
    does not map the vectors, and Slicer does not rotate the tensors.
    `wma_inspect_tractogram` reports tensors with `has_tensor_data`.
    `wma_parcellate_subject` and `wma_parcellate_batch` run files with tensor,
    active vector/normal, or `SPACE=LPS` data without needing 3D Slicer: native-space
    zero-copy slicing preserves subject-space coordinates and tensors directly (the
    server's `--slicer` is only used when explicitly configured or for a pre-transform
    that pure Python cannot read).
  - The submit reply and the result give the chosen `engine`.
- `drop_tensors=True` (`--drop-tensors`) removes the tensor data (active tensors
  and 9-component arrays) from each file before hardening, so the outputs, and
  the split files, have no tensors. Other arrays are kept; active vectors and
  normals still need `engine='slicer'`. Use it when only the fibers and scalar
  arrays matter. The submit reply and the result give `drop_tensors`.
- `jobs` is the number of threads (`pure_python`) or Slicer processes (`slicer`).
  With one transform file, each Slicer process takes every `jobs`-th file.
- `split_output_dir` (`--split-output-directory`) also writes each hardened file
  as three files, one per folder: `tracts_left_hemisphere`, `tracts_right_hemisphere`
  and `tracts_commissural`. The inputs need the `HemisphereLocation` point array.
  An input with no fibers is split into three empty files: a `.vtk` file keeps no
  empty arrays, so it needs none. With the Slicer engine, the split runs in
  Slicer's own Python. It needs no joblib there: it uses the numpy, scipy and VTK
  that Slicer ships.
  Without the array the job fails after it wrote the hardened files; a new request then
  needs `skip_existing=True`. `split_output_dir` must differ from `input_dir`; it
  can be `output_dir`. The job reserves it as well.
- `output_dir` must differ from `input_dir`. If any output file already exists, also
  in the split folders, the request is refused, unless `skip_existing=True`, which
  keeps those files as they are. With `split_output_dir`, a kept output file that
  has no split files is split again.
- Each output file, and each split file, is written under a hidden temporary name
  (`.<name>.partial-<pid>-<thread>.<ext>`) and renamed when it is complete. So a file
  under its own name is always whole, also after a failed or cancelled run, and
  `skip_existing=True` resumes such a run file by file. A run removes the temporary
  files that a killed run left (POSIX only). That check uses process IDs, as the
  staging cleanup does: it is correct only when every writer to the directory runs
  on the same host and in the same PID namespace (a writer elsewhere would fail at
  its rename, and leave no file). `transform_complete.log` is written
  only when the whole run finished. Outputs of an older fast-wma, without these
  temporary names, have no such guarantee.

## Jobs

- One worker thread runs the jobs one at a time, in submit order: subject, batch
  and harden jobs share this queue. So a harden job waits for a parcellation queued
  before it. Read-only tools answer at once, also while a job runs.
- The submit reply, `wma_job_status` and `wma_list_jobs` give each job's `kind`:
  `subject`, `batch` or `harden`.
- Each job reserves its outputs. A subject job reserves `<output_dir>/<case_id>`. A
  batch job reserves the directory of each subject, and also
  `<output_dir>/batch_qc_summary.json`, so two batches cannot share an `output_dir`.
  A harden job reserves its `output_dir`. A request that needs a reserved output is
  refused until the owning job ends.
- A subject job goes through 6 stages. `wma_job_status` and `wma_list_jobs` show the current
  one; `wma_job_status` also has `stage_history` with the start time and seconds of
  each stage. The stages, and the `stage_timings_s` keys of `qc_summary.json` they
  cover:

  | # | Stage | Covers |
  |---|---|---|
  | 1 | `prepare` | Stale staging cleanup, pipeline build and atlas load (fast when the pipeline is cached) |
  | 2 | `load_input` | `load_input`, plus a 3D Slicer pre-hardening of a `transform` that pure Python cannot read |
  | 3 | `registration` | `registration`, `forward_transform` |
  | 4 | `clustering` | `length_filter`, `clustering` |
  | 5 | `outlier_removal` | `outlier_and_hemisphere`, `hardening_and_separation` |
  | 6 | `output` | `tract_assembly`, then `qc_summary.json` and the publish |

  A running job shows the stage it is in. A finished job shows the last stage it
  entered, so a failed or cancelled job shows where it stopped. A job cancelled while
  queued has no stage.
- A batch job goes through `prepare` once, then stages 2–6 for each subject. Its
  status adds `case_id` and `subject_index` of `subject_count` for the subject in
  progress. Its `stage_history` covers that subject only. A skipped subject
  (`skip_existing`) has no stages.
- A batch job ends `succeeded` only if no subject failed. This matches `wma org`,
  which exits 1 when a subject failed. With `continue_on_error`, the job then ends
  `failed` (`BatchSubjectsFailed`). Its `result` still has the counts, the status of
  each subject, `errors` per `case_id`, and `summary_path`. Without
  `continue_on_error`, the first failure ends the job, and `batch_qc_summary.json`
  still records the subjects that ran.
- A harden job has one stage, `harden`. The output of `wm_harden_transform.py` goes
  to the job log. The job succeeds only if the script exits 0, every output file
  (and every split file) exists, and `transform_complete.log` was written.
- With the Slicer engine, each Slicer process writes its own log to
  `<output_dir>/wma-harden-*/worker_*.log`. The script removes that directory after
  a good run. After a failed run it stays, and the job log gets the last 20 lines
  of each worker log.
- On Linux without `DISPLAY`, the script runs Slicer under `xvfb-run` if it is
  installed. The server option `--no-xvfb` turns that off.
- On shutdown, the server stops a running harden subprocess and the processes it
  started (Slicer, `xvfb-run`): it runs in its own process group.
- Progress notifications: MCP ties a progress notification to an open request that
  carries a progress token. The server sends them while a call waits for a job:
  - `async_mode=False` on `wma_parcellate_subject`, `wma_parcellate_batch` or
    `wma_harden_transform`: one notification per stage, from the first stage on.
  - `wma_wait_job(job_id)`, for a job submitted with the default `async_mode=True`
    (or by another client): first the stage the job is in now, then each new stage.
    A job that already ended returns its status at once, with no notification. A
    queued job sends nothing until it starts.
  - The server checks every 0.5 s and sends any stage it missed, in order, so
    `progress` only increases. A wait ends at `wait_timeout_s` (max 600 s); the job
    goes on, and another `wma_wait_job` call continues the progress.
  - Values: a subject job counts `progress` 1–6 of `total` 6, with the stage name as
    `message`. A batch job counts `prepare` as 1, then 5 steps per subject, so
    `total` is 1 + 5 × subjects, and `message` is like `sub-02 (2/5): registration`.
    A subject that `skip_existing` skips has no stages, so `progress` jumps past it
    and can end below `total`. A harden job counts 1 of 1.
- In the Python SDK, `ORGParcellationPipeline.run(..., progress=fn)` calls `fn(stage)`
  for stages 2–6 (`whitematteranalysis.pipelines.org.PIPELINE_STAGES`). An exception
  in `fn` is printed and does not stop the run. `run_batch(..., progress=fn)` calls
  `fn(case_id, stage)` for each subject that runs.
- The server keeps one `ORGParcellationPipeline` per atlas and GPU settings
  (`atlas_dir`, `atlas_family`, `gpu`, `gpu_float32`, `gpu_devices`;
  `--max-cached-pipelines`, default 1), so the atlas and GPU tensors load once.
  Subject and batch jobs share it. The other settings (`reg_mode`, `jobs`,
  `fiber_length`, `fiber_length_max`, `outlier_std`, `outlier_sigma`,
  `keep_intermediates`, `nonrigid_analytic_grad`, `verbose`) apply to one run only,
  so a change of them reuses the cached pipeline. A run with another `outlier_sigma` than the last
  reloads the outlier reference data of the atlas clusters. A pipeline whose run ran out of memory is closed,
  not kept. This also applies to a batch subject that `continue_on_error` skipped
  past.
  `wma_clear_pipeline_cache` closes them when another user needs the GPU memory.
- The job table (`--max-jobs`, default 100 records) is kept across restarts in a
  JSON file: `--job-store`, by default `$XDG_STATE_HOME/wma/mcp-jobs.json` or
  `~/.local/state/wma/mcp-jobs.json`. The server writes it (mode 600, atomic
  replace outside the job-table lock, with identical-payload deduplication and
  0.25 s throttling across intermediate batch stages) when a job is submitted,
  starts, changes stage and ends. It keeps the
  last 200 log lines of each job.
  - After a restart, finished jobs come back as they ended, with the same
    `job_id`. A job that was queued or running when the server stopped comes back
    `failed`, with the error "The server stopped before the job finished". It
    keeps the last stage it entered. Nothing runs again by itself: submit the job
    again. A subject that was running may have left a `.staging_*` directory; the
    next job for the same case removes it.
  - One server owns a store. It locks `<store>.lock` before it reads the file. A
    second server on the same store, or a file system without locks, runs without
    persistence and prints a warning. `wma_doctor` shows the state in
    `mcp_server.job_store` (`path`, `persistent`, `reason`, `restored_jobs`,
    `marked_failed`).
  - An unreadable file is moved to `<store>.corrupt-<time>` and the server starts
    with an empty table. A file of another store version is left alone, and the
    server runs without persistence. A failed write is printed; the job goes on.
  - `--no-job-store` (or `WMA_MCP_JOB_STORE=off`) keeps the table in memory only.
  The outputs and `qc_summary.json` stay on disk either way; read them with
  `wma_read_qc`, or compare several subjects with `wma_compare_qc`.
- `wma_cancel_job` cancels a queued job of any kind (status `cancelled`). On a
  running job it sets `cancel_requested: true` (also in `wma_job_status` while the
  job runs). The job then ends with status `cancelled` and `error: null`; its
  `stage` is the stage it stopped in.
  - Subject and batch jobs stop at the next stage boundary. There is no stop point
    inside a stage or during the atlas load (`prepare`), so the stop can take as long
    as the current stage. A cancel in the last stage (`output`) comes too late: the
    job succeeds.
  - The stopped subject's `.staging_*` directory is removed and nothing of it is
    published. In a batch, subjects already published stay, the subjects after it
    do not run, and `batch_qc_summary.json` is written with the subject records so
    far (the stopped one has status `interrupted`). `result` then has the batch
    counts. To finish the batch, submit it again with `skip_existing=true`.
  - The cached pipeline is kept: the next job does not load the atlas again.
  - A harden job's subprocess (and its 3D Slicer workers) is stopped at once. The
    files it finished stay in `output_dir`, each complete; the file it was writing
    is left only under its temporary name, which the next run removes. Submit again
    with `skip_existing=true` to do the rest.
- On shutdown (end of stdio input; Ctrl-C or
  SIGTERM in HTTP mode) the server fails queued jobs and closes cached pipelines. A job cut off by the shutdown leaves its
  `.staging_*` directory; the next job for the same case removes it.
- Before a job starts, the server removes `.staging_<case_id>_<pid>` directories of
  the same case whose process no longer exists. This check uses process IDs, so it
  is only correct when every writer to the output directory runs on the same host
  and in the same PID namespace. Pass `--no-staging-cleanup` when the output
  directory is shared by several hosts, or by several containers. On Windows the
  cleanup is always off.

## Security

- **Path allow-list.** With `--allowed-root`, every path a tool receives (inputs,
  outputs, atlas, transform) must resolve inside one of the roots; `..` and symlink
  escapes are refused.
- **Token.** The HTTP bearer token is read only from `WMA_MCP_AUTH_TOKEN`, never
  from the command line. Requests without it get `401`.
- **Startup checks.** A loopback HTTP server without a token or without allowed
  roots starts with a warning on stderr. A non-loopback HTTP server (for example
  `--host 0.0.0.0`) refuses to start (exit code 2) unless the token is set and
  `--allowed-root` (or the explicit `--allow-any-path`) is given.
- **Host and Origin checks.** A non-loopback HTTP server accepts only the `Host`
  headers in `--allowed-host` (default: `127.0.0.1:*`, `localhost:*`, `[::1]:*`)
  and the browser `Origin` headers in `--allowed-origin`. Desktop and CLI clients
  send no `Origin`.
- 3D Slicer (`--slicer`, `--no-xvfb`) is a server setting only. A client picks only
  `engine` of `wma_harden_transform`; it cannot choose an executable.

## Options

| Option | Environment variable | Default |
|---|---|---|
| `--transport stdio\|streamable-http` | `WMA_MCP_TRANSPORT` | `stdio` |
| `--host` | `WMA_MCP_HOST` | `127.0.0.1` |
| `--port` | `WMA_MCP_PORT` | `8765` |
| `--path` | `WMA_MCP_PATH` | `/mcp` |
| `--allowed-root DIR` (repeatable) | `WMA_MCP_ALLOWED_ROOTS` (`os.pathsep`-separated) | none |
| `--allow-any-path` | — | off |
| — | `WMA_MCP_AUTH_TOKEN` | none |
| `--allowed-host HOST` (repeatable) | `WMA_MCP_ALLOWED_HOSTS` (comma-separated) | loopback hosts |
| `--allowed-origin ORIGIN` (repeatable) | `WMA_MCP_ALLOWED_ORIGINS` (comma-separated) | none |
| `--slicer PATH` | `WMA_MCP_SLICER` | none |
| `--no-xvfb` | — | off |
| `--max-cached-pipelines N` | `WMA_MCP_MAX_CACHED_PIPELINES` | `1` |
| `--max-jobs N` | `WMA_MCP_MAX_JOBS` | `100` |
| `--job-store PATH` | `WMA_MCP_JOB_STORE` | `$XDG_STATE_HOME/wma/mcp-jobs.json`, else `~/.local/state/wma/mcp-jobs.json` (images: `/tmp/wma-cache/mcp-jobs.json`) |
| `--no-job-store` | `WMA_MCP_JOB_STORE=off` | off (the store is used) |
| `--no-staging-cleanup` | — | off |

The usual `wma` variables also apply: `WMA_ATLAS_CACHE`, `TRITON_CACHE_DIR`,
`WMA_GPU_DEVICES`, `WMA_GPU_MAX_VRAM_GIB`.

## Verified run

On 2026-12-03 the server (commit `0b34241`) ran one real ORG parcellation end to
end on a shared GPU host. Setup:

- Python 3.11, torch 2.6.0+cu124, triton 3.2.0, mcp 1.30.0.
- One RTX 3090 (`CUDA_VISIBLE_DEVICES=7`, `WMA_GPU_MAX_VRAM_GIB=8`).
- Input: a 50,000-streamline UKF tractogram. Atlas: ORG. Options: `reg_mode=rig`, `jobs=4`, `gpu=True`.

Results:

- The run went over stdio with the MCP client SDK and called all 8 tools.
  `wma_list_jobs` answered within 14 ms while the job ran, and a second submit
  to the same output was refused.
- The output matches `wma org` with the same settings: all 76 tracts have the
  same fiber and point counts. Filtered, outlier-removed and retained fiber
  counts are the same.
- Peak GPU memory was 686 MiB above the idle baseline, for both the MCP job and
  `wma org`.
- With warm caches, a job takes about 13 s (MCP 12.7 s and 12.9 s; `wma org`
  13.0 s and 12.5 s, in alternating runs). The first run with empty caches took
  58.7 s: it builds the atlas cache and compiles the Triton kernels. Keep
  `WMA_ATLAS_CACHE` and `TRITON_CACHE_DIR` across server restarts.

The same check over Streamable HTTP followed the [remote GPU setup](#remote-gpu-server-over-streamable-http):

- The server listened on `127.0.0.1` with a bearer token. A client on another
  machine reached it through `ssh -L`, using mcp 1.27.1 against the 1.30.0 server.
- Without a token, or with a wrong token, requests got `401`. A path outside the
  allowed roots was refused.
- Client 1 submitted the job and disconnected. A new client found it with
  `wma_list_jobs` (still `running`), polled it to `succeeded` and read the QC.
- All 76 tracts again match `wma org`, with the same fiber and point counts.
- Peak GPU memory per process was 678 MiB for both the MCP server and `wma org`.
- Job times were 14.6 s and 19.5 s over HTTP, and 18.3 s and 11.1 s with
  `wma org`. The spread comes mostly from the registration step on the shared
  host, and it goes both ways.
- SIGTERM stopped the server with a clean uvicorn shutdown.

On 2026-12-04 the same HTTP check ran inside the GPU image. That host has no
Docker and no root access, so the run used [udocker](https://github.com/indigo-dc/udocker)
to emulate the [Container](#container) steps:

- The base was the published `ghcr.io/xiaji/fast-wma:cu124`, built from the same
  Dockerfile `gpu` stage with `WMA_EXTRAS=h5` at commit `0b34241`. Later commits
  change only docs.
- Inside it, the Dockerfile's install step ran with `[h5,mcp]`, then its build
  check. The image has Python 3.11.11; the install gave mcp 1.30.0 and h5py 3.16.0.
- udocker has no network namespace and no `-p` mapping. The server therefore
  listened on `127.0.0.1` inside the container, with a token passed through
  `--env-file`, and a client reached it through `ssh -L`.
- Token refusal (`401`), path refusal, and a job found again by a new client all
  behaved as in the run above.
- Two MCP jobs (32.4 s with empty caches, 8.2 s warm) and a plain `wma org` in
  the container all matched the host `wma org`: 76 tracts with the same fiber
  and point counts.
- Peak GPU memory per process was 686 MiB in the container and 678 MiB for the
  host `wma org`. SIGTERM again gave a clean shutdown.

Docker itself (no GPU): the workflow
[`mcp-docker.yml`](../.github/workflows/mcp-docker.yml) builds the `cpu` image
and runs [`mcp_docker_check.py`](../.github/scripts/mcp_docker_check.py) on each
change. Its first run (2026-12-05, PR #3, GitHub `ubuntu-latest`, mcp 1.30.0)
passed all 15 checks:

- `-p 127.0.0.1:8765:8765`, server on `0.0.0.0` with
  `--allowed-host '127.0.0.1:*' --allowed-host 'localhost:*'`: 401 without a
  token and with a wrong token; the 8 tools; `wma_doctor`; a listing inside
  `/data`; `/etc/hostname` refused as outside the allowed roots; a wrong `Host`
  header gave 421 and a browser `Origin` gave 403; `docker stop` gave exit code 0
  after 0.5 s with a clean uvicorn shutdown.
- `-p 0.0.0.0:8766:8765` with only `--allowed-host <host-ip>:8766`: a client on
  `<host-ip>:8766` listed the tools, and `Host: 127.0.0.1:8766` gave 421.
- `--host 0.0.0.0` without a token exited with code 2.
- The `mcp` extra adds 13.2 MB (uncompressed) to the `cpu` image: 424.1 MB with
  `WMA_EXTRAS=h5`, 437.3 MB with `h5,mcp`.

The run needed these workarounds, which apply to udocker 1.3.17 only, not to
Docker with the NVIDIA Container Toolkit:

- `udocker pull` lost the 3.3 GB layer twice on network errors and does not
  resume. The run downloaded the blobs with a resumable script instead.
- The image lists the same empty layer three times, and `udocker load` stopped
  at the second copy. The run used a locally patched udocker that reuses a
  layer it already has.
- In udocker's fakechroot mode (F3), torch crashed during registration. The run
  used proot mode (P1).
- The container's linker cache did not list the host driver's `libcuda.so`, so
  the run set `TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu`.

The same image then ran under [Apptainer](https://apptainer.org) 1.6.0 (the
`1.6.0-1~jammy` build, installed without root). This is the usual way to run
containers on HPC clusters:

- A sandbox was built from the same downloaded OCI image. The Dockerfile's
  install step with `[h5,mcp]` and its build check then gave the same versions
  as above.
- The server ran with `apptainer run --nv --cleanenv --containall`, on
  `127.0.0.1` behind `ssh -L`, with the token passed through `--env-file`.
  Apptainer also shares the host network, so this run did not test `-p` either.
- `--nv` was the only GPU option. None of the udocker workarounds was needed:
  there was no `TRITON_LIBCUDA_PATH` and no patched runtime.
- The token, path and reconnect checks behaved as above.
- Two MCP jobs (26.6 s with empty caches, 6.9 s warm) and a plain `wma org`
  (`apptainer run ... org`) all matched the host `wma org`: 76 tracts with the
  same fiber and point counts.
- Peak GPU memory of the server process was 686 MiB, and SIGTERM gave a clean
  shutdown.

Later on 2026-12-04 the Apptainer check ran again, on the image that the Docker
workflow republished from commit `85e21a5` (`ghcr.io/xiaji/fast-wma:cu124-85e21a5`,
amd64 manifest `sha256:217aef3f4aec…`). It used another RTX 3090
(`CUDA_VISIBLE_DEVICES=1`, `WMA_GPU_MAX_VRAM_GIB=8`):

- `scripts/oci_fetch.py` downloaded the 3.5 GB image in about 21 min. The 3.3 GB
  layer dropped twice and resumed each time.
- The sandbox build took 169 s and the `[h5,mcp]` install 40 s. The build check
  gave WMA 0.4.1, torch 2.6.0+cu124, triton 3.2.0, mcp 1.30.0 and h5py 3.16.0.
- The token, path and reconnect checks behaved as above.
- Two MCP jobs (52.9 s with empty caches, 7.2 s warm) and a plain `wma org` in
  the same container (12.3 s) gave the same output: 76 tracts with the same fiber
  and point counts, and the same filtered (43,170), outlier-removed (16,747) and
  retained (26,423) fiber counts.
- Peak GPU memory of the server process was 686 MiB, and SIGTERM gave a clean
  shutdown.

The same check then ran on the image from commit `c1d073d`
(`ghcr.io/xiaji/fast-wma:cu124-c1d073d`, amd64 manifest `sha256:f7887f9a78fa…`),
on a third RTX 3090 (`CUDA_VISIBLE_DEVICES=2`, `WMA_GPU_MAX_VRAM_GIB=8`):

- The download took about 34 min: the 3.3 GB layer dropped three times and
  resumed each time. The sandbox build took 138 s and the `[h5,mcp]` install
  34 s, with the same versions as above.
- The token, path and reconnect checks behaved as above.
- Two MCP jobs (44.6 s with empty caches, 7.7 s warm) and a plain `wma org` in
  the same container (11.9 s) gave the same output: 76 tracts with the same
  fiber and point counts, and the same filtered, outlier-removed and retained
  fiber counts as the `85e21a5` run.
- Peak GPU memory of the server process was 686 MiB, and SIGTERM gave a clean
  shutdown.

On 2026-12-05 the check ran on the first image that ships the `mcp` extra, from
commit `644dde2` (`ghcr.io/xiaji/fast-wma:cu124-644dde2`, amd64 manifest
`sha256:759293ebf1f0…`), on a fourth RTX 3090 (`CUDA_VISIBLE_DEVICES=5`,
`WMA_GPU_MAX_VRAM_GIB=8`):

- The download took about 24 min: the 3.3 GB layer dropped twice and resumed
  each time. The sandbox build took 149 s.
- There was no install step, and the sandbox was not writable. The image's own
  packages gave WMA 0.4.1, torch 2.6.0+cu124, triton 3.2.0, mcp 1.30.0 and
  h5py 3.16.0, and `wma mcp --help` exited with code 0.
- The token, path and reconnect checks behaved as above.
- Two MCP jobs (55.1 s with empty caches, 6.7 s warm) and a plain `wma org` in
  the same container (16.3 s) gave the same output: 76 tracts with the same
  fiber and point counts, and the same filtered, outlier-removed and retained
  fiber counts as the `85e21a5` run.
- Peak GPU memory of the server process was 686 MiB, and SIGTERM gave a clean
  shutdown.

### Hardening with 3D Slicer on Linux

On 2026-12-06 `wm_harden_transform.py` ran with 3D Slicer 5.10.0 (SlicerDMRI
installed) on Ubuntu 22.04 without `DISPLAY`, so it started Slicer under
`xvfb-run`. Two Slicer workers each time. The same inputs were hardened with
`--pure-python` and compared:

- Inputs: three clusters and an empty one, as `.vtk` and as `.vtp`, with
  `HemisphereLocation` and `FA` point arrays. An affine ITK transform, forward
  and inverse, with and without `--split-output-directory`.
- In every case the points, lines and point arrays were the same as with pure
  Python (largest point difference 0 mm; the transform moved points by up to
  27.8 mm). No temporary files were left.
- Two of these runs went through `wma_harden_transform` (`engine='slicer'`,
  with split, `.vtk` and `.vtp`) over stdio, on a server started with
  `--slicer`. Both jobs succeeded with the same files.
- Tensor data (a 9-component `tensor1` array, active as tensors), with a rigid
  transform and split: Slicer loaded it as a fiber bundle (backend
  `slicer_fiber_bundle`). The points were right to 2e-6 mm, but in every output
  file, `.vtk` (written by Slicer) and `.vtp`, with and without split, the tensor
  values were the same as in the input: they were not rotated with the points.
- A second check (rigid and affine, `.vtk` and `.vtp`, backend
  `slicer_fiber_bundle`) put four arrays on the same fibers: active vectors,
  active normals, active tensors and a plain 9-component array. Slicer mapped the
  vectors to A·v (error 2e-7) and the normals to the normalized inverse transpose
  of A (error 1e-7). The active tensors and the plain 9-component array were not
  changed at all. So `wm_harden_transform.py` and `wma_harden_transform` refuse
  tensor data with the Slicer engine, and pure Python rotates it (see
  [Tensor rotation check](#tensor-rotation-check)); ORG passes
  `--keep-tensors-unrotated`, as its outputs return to subject space.
  `--drop-tensors` (`drop_tensors=True`) removes the tensor arrays first.
- With split, the first run failed: the Slicer helper imported joblib, which
  Slicer's own Python does not have (the macOS Slicer of the earlier check had it
  installed). The split no longer imports joblib; it uses the numpy, scipy and
  VTK that Slicer ships.
- An earlier check with 3D Slicer 5.12.4 on macOS also ran a per-subject
  transform directory (`-ts`); its points matched pure Python as well.
- Nonlinear transforms, same machine and setup: a cubic BSpline (8×8×8 control
  points), and a composite of an affine and that BSpline as `.tfm` and as the
  `.h5` that Slicer wrote. Forward and inverse; `.vtk` and `.vtp` for the `.tfm`
  files, `.vtp` for the `.h5`; the inverse BSpline also with split. A `-ts`
  directory paired three `.vtp` files with a rigid, a BSpline and a composite
  transform, forward and inverse, two workers. Slicer read the BSpline as
  `vtkOrientedBSplineTransform` and the composite as `vtkGeneralTransform`. In all
  13 Slicer runs the points of the 17 output files and of the split files were the
  same as with pure Python (float32 files, difference 0 mm; the transforms moved
  points by 1.3 to 18.8 mm). On one test point, in float64, Slicer's transform and
  pure Python's agreed to 2e-14 mm, forward and inverse.
- A composite `.tfm` whose `CompositeTransform` block has a `FixedParameters:` line
  did not load in Slicer 5.10.0; with a `Parameters:` line as well, Slicer exited
  abnormally (a `Parameters:` line alone loaded). Slicer writes a composite block
  without these lines; pure Python reads both forms. So the Slicer engine now
  refuses such a file before it starts Slicer, with a message that names the
  lines to delete (`engine='slicer'` refuses it when the job is submitted).

### Tensor rotation check

Pure-Python hardening rotates tensor data by preservation of principal
directions (PPD). VTK gives the Jacobian at each point (`vtkTransformFilter`
maps three basis vectors, in float64, in chunks of about 1M points); NumPy does
the eigen-decomposition. The unit tests and the synthetic check ran on an Apple
M4 (macOS, VTK 9.7.2, NumPy 2.4.6); the timing and the real-data check also ran
on a Linux server (Intel Xeon Gold 6330, Python 3.11, VTK 9.7.2, NumPy 2.4.6,
`OMP_NUM_THREADS=8`):

- Unit tests: a rigid transform gives R·T·Rᵀ (error below 1e-12); a shear keeps
  the eigenvalues and moves e1 to A·e1; a BSpline matches a per-point PPD
  written another way, with VTK's own derivative (error below 1e-10); BSpline
  forward then inverse returns the input tensors (1e-6); an LPS file flips its
  tensors with its points.
- Synthetic fibers: 300 smooth curves (200 points, 0.25 mm apart) with the main
  eigenvector along the tangent. After hardening, the angle between the main
  eigenvector and the new tangent (median / max, degrees):

  | Transform | Tensors kept as they are | PPD |
  |---|---|---|
  | rigid, 30° | 25.9 / 30.0 | 0.0000 / 0.0000 |
  | affine with shear | 15.2 / 22.2 | 0.0000 / 0.0000 |
  | BSpline, coefficients up to 4 mm, 30 mm grid | 2.1 / 6.6 | 0.0001 / 0.0008 |
  | BSpline, coefficients up to 8 mm, 30 mm grid | 3.7 / 12.5 | 0.0003 / 0.0015 |

  The PPD residual is the error of the finite-difference tangent.
- Time for 5M points with one tensor array (the same synthetic run on both
  machines):

  | Machine | BSpline: points | BSpline: tensors | Affine: tensors | Peak memory |
  |---|---|---|---|---|
  | Apple M4 | 0.35 s | 8.0 s | 6.2 s | 1.9 GB |
  | Xeon Gold 6330 | 0.92 s | 15.3 s | 11.1 s | 1.3 GB |

  The synthetic angles were the same on both machines.
- Real UKF data: two UKF two-tensor tractograms (`tensor1` and `tensor2`, active
  tensors `tensor2`, float32): a small one (25,093 fibers, 2,283,859 points,
  238 MB `.vtk`) and a full-size one (223,911 fibers, 22,812,623 points, 2.4 GB
  `.vtk`). Each was hardened with `wm_harden_transform.py --pure-python` and the
  same two synthetic BSpline `.tfm` files (12×12×12 control points, 26.4 mm
  apart, covering the brain; random offsets up to 4 mm or 8 mm; points moved by
  1.2 / 2.6 mm and 2.3 / 5.3 mm, median / max). The input tensors were exactly
  symmetric, with no zero tensors, so no check refused them. Every run logged
  `Rotated tensor data (tensor2, tensor1)`. The angle between the main
  eigenvector of `tensor1` and the fiber tangent (central differences, interior
  points), median / p95 / max, degrees:

  | File | Case | Tensors kept as they are | PPD |
  |---|---|---|---|
  | small | input, before hardening | 0.391 / 1.205 / 15.8 | – |
  | small | BSpline, up to 4 mm | 2.419 / 4.927 / 17.5 | 0.388 / 1.206 / 17.9 |
  | small | BSpline, up to 8 mm | 4.418 / 9.029 / 24.2 | 0.389 / 1.214 / 19.0 |
  | full | input, before hardening | 0.645 / 2.174 / 35.6 | – |
  | full | BSpline, up to 4 mm | 2.488 / 5.123 / 36.1 | 0.641 / 2.175 / 36.4 |
  | full | BSpline, up to 8 mm | 4.551 / 9.329 / 35.4 | 0.643 / 2.191 / 35.4 |

  - FA of `tensor1` and `tensor2` changed by about 6e-8 at most (median 7e-9 or less)
    in every run, which is float32 rounding. Both arrays stayed float32, and
    `tensor2` stayed active.
  - Time for the whole command (read, harden, rotate both arrays, write): about
    20 s for the small file and 190 s for the full file (190.5 s and 189.4 s).
    Peak memory of the full-file command was 6.3 GB (maximum resident set size).
  - Per point, the PPD angle differs from the input angle by more than 0.5° at
    0.14% (small) and 0.59% (full) of the points, and by more than 1° at 0.025%
    and 0.061% (8 mm case; largest 3.5° and 6.9°). A non-rigid J changes the
    angle between two directions unless they are parallel. The largest changes
    were at points whose input angle was already 15.6° and 24.2°. Points that
    changed more than 0.5° have a smaller eigenvalue gap ((λ1−λ2)/λ1 median
    0.291 and 0.460, against 0.524 and 0.615 for all points).
- Real DTI data from 3D Slicer: a single-tensor tractogram from Slicer's DTI
  tractography (988 fibers, 59,906 points, 3.1 MB `.vtk`; one array `Tensors_`,
  active, float32), hardened the same way with the same two BSpline files
  (points moved by 1.1 / 2.5 mm and 2.5 / 4.6 mm, median / max). The tensors
  were exactly symmetric; one was zero, and it stayed zero. Both runs logged
  `Rotated tensor data (Tensors_)`. The angle between the main eigenvector of
  `Tensors_` and the fiber tangent, median / p95 / max, degrees:

  | Case | Tensors kept as they are | PPD |
  |---|---|---|
  | input, before hardening | 1.258 / 5.636 / 68.2 | – |
  | BSpline, up to 4 mm | 2.842 / 6.882 / 69.2 | 1.250 / 5.609 / 68.1 |
  | BSpline, up to 8 mm | 5.252 / 10.661 / 66.1 | 1.246 / 5.594 / 69.6 |

  - FA changed by about 5e-8 at most (median 8e-9), which is float32 rounding.
    `Tensors_` stayed float32 and active.
  - The whole command took 1.3 s (4 mm) and 1.6 s (8 mm); peak memory was about
    238 MB (maximum resident set size).
  - Per point, the PPD angle differs from the input angle by more than 0.5° at
    5.1% of the points and by more than 1° at 1.5% (8 mm case; largest 11.4°),
    more often than in the UKF files. The cause is the same: J changes the angle
    between directions that are not parallel. Here the main eigenvector is
    farther from the tangent (input median 1.26°, against 0.39° and 0.65° for
    UKF), and the eigenvalue gap is smaller ((λ1−λ2)/λ1 median 0.401, against
    0.524 and 0.615). Points that changed more than 1° have a median gap of
    0.150. The largest change was at a point with λ1 ≈ λ2 (gap 0.046), where the
    main eigenvector is barely defined; its input angle was already 43.7°.
- Real registration transform: BRAINSFit (3D Slicer 5.10) registered the FA
  map of another HCP subject (0.7 mm) to the FA map of the subject of the small
  UKF file (2.5 mm): Rigid, then Affine, then BSpline (grid 17×13×15 control
  points over the fixed image), Mattes mutual information, no mask. After
  registration, the two FA maps have a correlation of 0.596 and a Dice of 0.676
  for FA > 0.2 (two subjects, two resolutions). BRAINSFit writes the composite
  only as `.h5`; SimpleITK rewrote it as a composite `.tfm` (Affine + BSpline)
  with the same point mapping (2,000 random points, difference 0). The small
  UKF file was hardened with `wm_harden_transform.py --pure-python` in both
  directions:

  | | `-i` (the ITK point mapping) | Default (inverse) |
  |---|---|---|
  | Point shift, median / p95 / max | 3.55 / 7.99 / 12.8 mm | 3.39 / 7.63 / 11.8 mm |
  | Points outside the BSpline grid | 0% | 0% |
  | Tensors kept as they are | 5.470 / 12.064 / 27.3 | 5.466 / 11.952 / 30.4 |
  | PPD | 0.386 / 1.212 / 18.4 | 0.390 / 1.227 / 19.2 |
  | Time for the whole command | 15.9 s | 20.5 s |
  | Peak memory (maximum resident set size) | 1.11 GB | 1.11 GB |

  - The angles are those of `tensor1` against the fiber tangent, median / p95 /
    max, degrees; the input is 0.391 / 1.205 / 15.8. The point shift includes
    the affine part.
  - "Outside the grid" counts points outside the region where the cubic
    BSpline has full support (grid index 1 to size − 2). It is taken where
    the BSpline is evaluated: at the input points for `-i`, and at the
    output points for the inverse.
  - The inverse uses VTK's iterative BSpline inverse. Mapping its output
    forward again gives the input points back within 9e-6 mm, which is
    float32 precision.
  - FA of `tensor1` and `tensor2` changed by about 6e-8 at most (median 7e-9).
    Both arrays stayed float32, and `tensor2` stayed active.
  - Per point, the PPD angle differs from the input angle by a median of
    0.03°. It differs by more than 0.5° at 0.19% of the points (inverse
    0.21%) and by more than 1° at 0.035% (0.039%); the largest change is 4.6°
    (5.0°).
  - BRAINSFit's `--maskProcessingMode ROIAUTO` gave an empty mask on FA maps,
    because its threshold starts at 1 and FA is at most 1. Use `NOMASK`, or
    scale the FA map first.
- The same registration for the full-size UKF file: BRAINSFit with the same
  settings and the same moving FA map, but with the 1.25 mm FA map of the
  full-size file's own run as the fixed image (BSpline grid 17×13×15). After
  registration, the two FA maps have a correlation of 0.575 and a Dice of 0.697
  for FA > 0.2. BRAINSFit took 108 s, and its peak memory was about 80.5 GB
  (maximum resident set size; the fixed image is 145×174×145 and the moving
  image 320×320×320). The composite `.h5` was again rewritten as a `.tfm`
  with the same point mapping. The full-size file (22,812,623 points) was
  hardened with `--pure-python` in both directions:

  | | `-i` (the ITK point mapping) | Default (inverse) |
  |---|---|---|
  | Point shift, median / p95 / max | 4.13 / 8.24 / 11.2 mm | 4.01 / 8.10 / 10.9 mm |
  | Points outside the BSpline grid | 0% | 0% |
  | Tensors kept as they are | 5.925 / 13.642 / 38.0 | 5.958 / 13.228 / 42.4 |
  | PPD | 0.636 / 2.195 / 32.4 | 0.644 / 2.209 / 44.2 |
  | Time for the whole command | 142.0 s | 208.3 s |
  | Peak memory (maximum resident set size) | 6.16 GB | 6.15 GB |

  - The angles are those of `tensor1` against the fiber tangent; the input is
    0.645 / 2.174 / 35.6.
  - Mapping the inverse output forward again gives the input points back
    within 9e-6 mm (float32 precision).
  - FA of `tensor1` and `tensor2` changed by about 6e-8 at most (median 7e-9).
    Both arrays stayed float32, and `tensor2` stayed active.
  - Per point, the PPD angle differs from the input angle by a median of
    0.05°. It differs by more than 0.5° at 1.31% of the points (inverse 1.33%)
    and by more than 1° at 0.148% (0.152%); the largest change is 7.7° (9.9°).
- The 20 points with the largest change, full-size file, default (inverse)
  direction. BRAINSFit was run again with the same command, but with 16
  threads it is not fully deterministic: the optimizers stopped after
  different numbers of iterations (rigid 48 against 50, affine 26 against 24,
  BSpline 5 against 6), and the earlier `.tfm` was not kept. With the new
  transform, the PPD angle is 0.647 / 2.206 / 41.7 (median / p95 / max; the
  earlier run gave 44.2 as the max), and the per-point change has a median of
  0.043° and a max of 7.31°. The point with the largest PPD angle is also the
  point with the largest change (row 1). Angles in degrees; "J predicts" is
  the angle between J·e1 and J·t, with J the derivative of the applied
  transform at the input point and t the input tangent; "Point" is the point
  index along the fiber / number of points in the fiber:

  | # | Input angle | PPD angle | Change | J predicts | (λ1−λ2)/λ1 | FA | J condition number | RAS (mm) | Point |
  |---|---|---|---|---|---|---|---|---|---|
  | 1 | 34.38 | 41.69 | 7.31 | 41.86 | 0.482 | 0.389 | 1.43 | (−13.3, −31.1, 68.3) | 1/217 |
  | 2 | 14.21 | 19.77 | 5.56 | 19.83 | 0.240 | 0.163 | 1.47 | (−17.1, −46.4, 51.3) | 11/28 |
  | 3 | 12.76 | 17.77 | 5.01 | 17.77 | 0.293 | 0.207 | 1.40 | (−14.0, −61.4, 49.7) | 1/68 |
  | 4 | 20.47 | 25.18 | 4.71 | 25.14 | 0.462 | 0.368 | 1.47 | (−14.7, −59.9, 56.2) | 103/105 |
  | 5 | 10.81 | 15.25 | 4.44 | 15.24 | 0.301 | 0.214 | 1.58 | (−10.3, −12.1, 46.8) | 111/121 |
  | 6 | 12.53 | 16.88 | 4.36 | 16.90 | 0.262 | 0.181 | 1.41 | (8.1, −60.4, 25.3) | 119/124 |
  | 7 | 14.21 | 18.51 | 4.30 | 18.41 | 0.229 | 0.155 | 1.35 | (−51.4, −28.6, −13.5) | 28/60 |
  | 8 | 22.70 | 26.84 | 4.15 | 26.90 | 0.361 | 0.267 | 1.38 | (−8.7, −71.5, 47.8) | 1/156 |
  | 9 | 11.89 | 16.03 | 4.14 | 16.03 | 0.291 | 0.205 | 1.60 | (−5.3, −6.3, 44.7) | 201/218 |
  | 10 | 9.60 | 13.72 | 4.12 | 13.75 | 0.288 | 0.203 | 1.57 | (−11.0, −11.5, 46.4) | 125/138 |
  | 11 | 10.00 | 14.10 | 4.10 | 14.17 | 0.323 | 0.233 | 1.45 | (27.4, −58.1, 47.1) | 106/114 |
  | 12 | 12.30 | 16.38 | 4.08 | 16.41 | 0.230 | 0.155 | 1.37 | (22.5, −57.6, 52.2) | 4/79 |
  | 13 | 13.20 | 17.23 | 4.03 | 17.25 | 0.291 | 0.206 | 1.40 | (−22.9, −74.4, −2.2) | 23/42 |
  | 14 | 10.52 | 14.55 | 4.03 | 14.54 | 0.303 | 0.216 | 1.42 | (−14.1, −60.7, 50.4) | 114/126 |
  | 15 | 10.99 | 14.96 | 3.97 | 14.97 | 0.292 | 0.206 | 1.39 | (37.4, 7.0, −30.7) | 98/106 |
  | 16 | 29.05 | 32.98 | 3.93 | 32.94 | 0.372 | 0.278 | 1.41 | (25.7, −63.3, 52.9) | 1/84 |
  | 17 | 15.37 | 19.29 | 3.93 | 19.33 | 0.229 | 0.155 | 1.29 | (58.1, −7.5, 13.2) | 134/153 |
  | 18 | 10.67 | 14.59 | 3.92 | 14.60 | 0.274 | 0.191 | 1.41 | (38.4, 6.1, −28.2) | 18/114 |
  | 19 | 12.00 | 15.88 | 3.88 | 15.87 | 0.230 | 0.156 | 1.35 | (50.1, −37.8, −14.0) | 15/57 |
  | 20 | 19.53 | 23.40 | 3.87 | 23.46 | 0.299 | 0.213 | 1.38 | (−8.9, −70.7, 48.4) | 71/73 |

  - The largest changes come from J, not from an unclear main direction. For
    all 20 points, the J prediction is within 0.2° of the measured PPD angle,
    and the main eigenvector of the output tensor is unit(J·e1) to 0.00°: no
    eigenvectors swapped.
  - The point with the largest PPD angle has (λ1−λ2)/λ1 = 0.482; for all
    points the median is 0.615 and the lowest 1% is below 0.26. Its main
    direction is clear. Its input angle was already 34.4°, and its J has a
    condition number of 1.43 (singular values 1.18, 0.97, 0.83). It is the
    first interior point of its fiber, where the central-difference tangent
    is least reliable.
  - What the 20 points share is a large input angle: all are at 9.6° or more,
    against a median of 0.645° for all points. Their eigenvalue gap is smaller
    than usual (median 0.29; 5 of them are in the lowest 1%), and 6 of them sit
    next to a fiber end. Their J condition numbers (1.29 to 1.60) are above
    the median of 20,000 random points (1.25) but within its range (p99 1.53,
    max 1.69).
  - The point with the largest input angle (35.6°, gap 0.243) changed by only
    2.7°, because J is nearly a scaled rotation there (condition number 1.16).
  - For UKF tensors, (λ2−λ3)/λ1 is 0 at every point (λ2 = λ3), so e2 and e3
    are not defined, but e1 is.
  - To check J yourself with `InternalTransformDerivative`, call `Update()`
    (or transform one point) first: on a newly read `vtkGeneralTransform` it
    returns the identity. Hardening gets J through `vtkTransformFilter`, which
    updates the transform first.
- BRAINSFit with one thread: the same registration was run twice with
  `--numberOfThreads 1`. The two composite transforms are not bit-identical:

  | | Run 1 | Run 2 |
  |---|---|---|
  | Wall time (user time) | 131 s (130 s) | 123 s (122 s) |
  | Peak memory (maximum resident set size) | 0.81 GB | 0.81 GB |
  | Iterations: rigid / affine / BSpline | 47 / 25 / 4 | 47 / 25 / 4 |

  - The rigid and affine stages gave bit-identical parameters. The BSpline
    coefficients differ by up to 5.6 mm (the grid is the same), and the two
    registered images differ, so the `.tfm` files differ too. User time equals
    wall time, so the runs used one thread. BRAINSFit samples the fixed image
    at random (`--metricSamplingStrategy` supports only `Random`) and has no
    seed option. Why only the BSpline stage changes is explained below.
  - With one thread, BRAINSFit's peak memory was 0.81 GB, against about
    80.5 GB with 16 threads, and it took 123 to 131 s, against 100 to 108 s.
  - Hardening the full-size file with the run 1 `.tfm` (default direction)
    took 200.0 s, with 6.16 GB peak memory. The PPD angle is 0.647 / 2.203 /
    40.8 (median / p95 / max), against 41.7 and 44.2 as the max with the two
    16-thread transforms. The max is at the same point as with the 41.7°
    transform (row 1 of the table above): input angle 34.4°, J condition
    number 1.33, and J predicts 41.0°.
  - A third one-thread run stopped after the same iterations (47 / 25 / 4) and
    took 157 s (user time 156 s) with 0.81 GB peak memory. Its `.tfm` differs
    from both earlier one-thread transforms (all three MD5 sums differ).
    Hardening the full-size file with it (default direction) took 216.1 s,
    with 6.15 GB peak memory. The four transforms from the same command
    compare as follows (default direction, full-size file):

    | Transform | PPD angle, median / p95 / max | Change, median / max | J condition number at the max point |
    |---|---|---|---|
    | 16 threads, first run | 0.644 / 2.209 / 44.2 | 0.05 / 9.9 | – |
    | 16 threads, second run | 0.647 / 2.206 / 41.7 | 0.043 / 7.31 | 1.43 |
    | 1 thread, run 1 | 0.647 / 2.203 / 40.8 | 0.040 / 6.42 | 1.33 |
    | 1 thread, run 3 | 0.645 / 2.207 / 43.6 | 0.046 / 9.27 | 1.45 |

  - The last three maxima are all at the same point (row 1 of the table
    above: input angle 34.4°, (λ1−λ2)/λ1 = 0.482). The first `.tfm` was not
    kept, so the point of the 44.2° max is not known. In run 3, J at that
    point has singular values 1.25, 0.97 and 0.86 (run 1: 1.13, 0.97 and
    0.85), J predicts 44.0° against the measured 43.6°, and the output main
    eigenvector is unit(J·e1) to 0.00°. The max follows the local BSpline at
    that point: the transforms differ there, and the point has a large input
    angle, so a non-conformal J changes its angle the most.
  - So a rerun of BRAINSFit, with any number of threads, can move the largest
    PPD angle by a few degrees, while the median and p95 stay the same. Keep
    the `.tfm` if you need to repeat a result exactly.
  - Cause: the BSpline stage seeds its random sampling from the clock. With
    `--samplingPercentage 0.05`, each stage samples 5% of the fixed image at
    random, and the seed passed to ITK's Mersenne Twister generator picks the
    points. A debugger breakpoint on that call printed these seeds in two
    runs:

    | Stage | Run H1 | Run H2 |
    |---|---|---|
    | Rigid | 121212, 121213 | 121212, 121213 |
    | Affine | 121212, 121213 | 121212, 121213 |
    | BSpline | 2421749513, 2421749514 | 2702139377, 2702139378 |

    - In the rigid and affine stages, BRAINSFit's registration helper sets a
      fixed seed. The BSpline stage creates its registration object directly
      and sets no seed, so it uses the seed the object's constructor takes
      from ITK's global generator. That generator is seeded with
      `hash(time(), clock())` when it is first created (`clock()` is the
      process CPU time so far), so the seed changes on every run.
    - Different sample points give a different Mattes mutual information, so
      the BSpline optimizer takes a different path: it stopped after 4
      iterations in one run and 6 in another. This is not last-bit rounding.
    - Neither one thread nor `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1` helps.
      Two runs with both set (A1 and A2) used one thread for the whole run.
      Their rigid and affine parameters are bit-identical, and their BSpline
      coefficients differ by up to 10.1 mm. Between H1 and H2, run with the
      same settings, they differ by up to 7.0 mm. A system call trace shows
      no worker threads and no reads of `/dev/urandom`.
    - BRAINSFit has no option to set this seed, and no environment variable
      sets it. So keep the `.tfm` to repeat a result, or fix the clock (see
      the end of this list).
    - Full sampling does not help either. Two runs with
      `--samplingPercentage 1` and `--numberOfThreads 1` (R1 and R2, started
      at the same time) gave:

      | | R1 | R2 |
      |---|---|---|
      | Iterations: rigid / affine / BSpline | 38 / 32 / 2 | 38 / 32 / 4 |
      | Wall time (user time) | 36 min (2163 s) | 49 min (2926 s) |
      | Peak memory (maximum resident set size) | 0.84 GB | 0.84 GB |

      The rigid and affine parameters are bit-identical. Of the 9945 BSpline
      coefficients, 5287 differ, by up to 13.2 mm. Full sampling took 15 to
      20 times as long as 5% sampling, and peak memory hardly changed
      (0.84 GB against 0.81 GB). The server was busy during these runs, so
      part of the time gap between R1 and R2 may come from load.
    - Why full sampling does not help, checked with the debugger: two more
      runs with `--samplingPercentage 1` and `--numberOfThreads 1` dumped
      each stage's sample points when `SetMetricSamplePoints` returned.

      | Stage | Seeds, run 1 | Seeds, run 2 | Sample points, run 1 against run 2 |
      |---|---|---|---|
      | Rigid | 121212, 121213 | 121212, 121213 | bit-identical |
      | Affine | 121212, 121213 | 121212, 121213 | bit-identical |
      | BSpline | 1023590471, 1023590472 | 708350612, 708350613 | all differ, by up to 218 mm |

      - "100%" does not mean every voxel once. Each stage takes 3,658,350
        points, the number of voxels in the fixed image, but draws the
        voxels at random with replacement: the points fall in about 2.31
        million distinct voxels (63.2%, close to 1 − 1/e for sampling with
        replacement).
      - Each point is also moved by a random offset inside its voxel: every
        point is off the voxel centre, by up to 0.5 voxel and 0.227 voxel on
        average per axis.
      - Both the voxel draw and the offset come from the stage's seed. So the
        rigid and affine sample points repeat exactly, and the BSpline sample
        points change on every run: no BSpline point is at the same position
        in both runs. The sampling percentage cannot make the BSpline stage
        reproducible. 5% sampling works the same way: 182,917 points in
        178,457 distinct voxels, all off the voxel centre.
    - A fixed clock makes a one-thread run reproducible, but only if both
      `time()` and `clock()` are fixed (with 16 threads it is not enough;
      see the end of this list). faketime is not installed on the server,
      so a small `LD_PRELOAD` library made `time()` return a fixed value and, in
      the second pair, `clock()` too. Four runs with `--numberOfThreads 1`
      and 5% sampling, started 5 s apart, under the debugger to read the
      seeds:

      | | T1 | T2 | C1 | C2 |
      |---|---|---|---|---|
      | Fixed | `time()` | `time()` | `time()`, `clock()` | `time()`, `clock()` |
      | Rigid and affine seeds | 121212, 121213 | 121212, 121213 | 121212, 121213 | 121212, 121213 |
      | BSpline seed | 1671353001 | 1153622521 | 733771207 | 733771207 |
      | Iterations: rigid / affine / BSpline | 47 / 25 / 4 | 47 / 25 / 6 | 47 / 25 / 6 | 47 / 25 / 6 |
      | Wall time (user time) | 2:10 (132 s) | 2:44 (167 s) | 2:51 (174 s) | 2:53 (176 s) |
      | Peak memory (maximum resident set size) | 0.81 GB | 0.81 GB | 0.81 GB | 0.81 GB |

      - With only `time()` fixed, the BSpline seeds still differ, because
        `clock()` differs: 5220 of the 9945 BSpline coefficients of T1 and T2
        differ, by up to 6.5 mm.
      - With both fixed, C1 and C2 get the same BSpline seed, and their
        affine parameters and BSpline coefficients are bit-identical.
      - The two `.h5` files of C1 and C2 still have different MD5 sums. They
        have the same size and bit-identical datasets; 128 bytes differ,
        most likely timestamps in the HDF5 object headers (not checked byte
        by byte). So compare the transform parameters, not the file sums.
      - The wall times include a small debugger overhead, and the four runs
        shared a busy server. A fixed `clock()` also makes any CPU time that
        BRAINSFit reports wrong. This works around BRAINSFit; it still has
        no seed option.
      - End to end with the full-size UKF file: two more runs (B1, B2) with
        both `time()` and `clock()` fixed, started together, without the
        debugger, then a default-direction pure-Python harden with each
        `.tfm`, also started together:

        | | B1 | B2 |
        |---|---|---|
        | BRAINSFit wall time (user time) | 2:39 (159 s) | 2:26 (145 s) |
        | BRAINSFit peak memory | 0.81 GB | 0.81 GB |
        | Harden wall time (user time) | 3:17 (167 s) | 3:17 (167 s) |
        | Harden peak memory | 6.16 GB | 6.16 GB |

        - Both runs stopped after 47 / 25 / 6 iterations. The two `.tfm`
          files are byte-identical (MD5 `0b71ddd3…`), and the two hardened
          files are byte-identical too (MD5 `113ea32e…`): the points and all
          five point data arrays (`tensor1`, `tensor2`, `FA1`, `FA2`,
          `EstimatedUncertainty`) are bit-identical.
        - So the PPD angle is bit-identical at all 22,364,801 interior
          points. Its max is 37.98583162850025° in both runs, at the same
          point: the first interior point of a 202-point fiber, at input RAS
          (−30.0, −61.6, 50.0). The median and p95 are 0.646° and 2.214°.
        - The max moved: with the 41.7°, 40.8° and 43.6° transforms it was at
          RAS (−13.3, −31.1, 68.3). The fixed clock gives another BSpline
          seed, and so another BSpline, and its largest PPD angle falls on
          another point. The median and p95 stay the same.
      - The same check in the `-i` direction (ITK point map): two more runs
        with both clocks fixed, then a `-i` pure-Python harden with each
        `.tfm`, the runs and the hardens each started together:

        | | B1 | B2 |
        |---|---|---|
        | BRAINSFit wall time (user time) | 2:38 (157 s) | 2:29 (148 s) |
        | BRAINSFit peak memory | 0.81 GB | 0.81 GB |
        | Harden wall time (user time) | 2:19 (118 s) | 2:17 (116 s) |
        | Harden peak memory | 6.15 GB | 6.16 GB |

        - Both `.tfm` files have MD5 `0b71ddd3…`, the same as in the
          default-direction check run on another occasion: with the same
          fixed values, BRAINSFit gives the same transform every time.
        - The two hardened files are byte-identical (MD5 `ef042441…`): the
          points and all five point data arrays are bit-identical.
        - The PPD angle max is 33.47404116885596° in both runs, at the same
          point as the 37.99° max of the default direction (input RAS
          (−30.0, −61.6, 50.0)). The median and p95 are 0.634° and 2.186°,
          against 0.646° and 2.214° in the default direction.
        - The `-i` harden took about a minute less than the default
          direction (3:17), because it needs no iterative inverse.
      - With 16 threads, a fixed clock is not enough. Two runs with
        `--numberOfThreads 16` and both clocks fixed (M1, M2), one after the
        other on a busy server:

        | | M1 | M2 |
        |---|---|---|
        | Iterations: rigid / affine / BSpline | 55 / 24 / 5 | 55 / 24 / 6 |
        | Wall time (user time) | 1:17 (242 s) | 1:25 (273 s) |
        | Peak memory (maximum resident set size) | 80.5 GB | 80.5 GB |

        - All 12 affine parameters differ, by up to 0.139; with one thread
          they were bit-identical. 5173 of the 9945 BSpline coefficients
          differ, by up to 4.25 mm. The composite keeps the rigid stage
          folded into the affine one, so whether the rigid stage alone
          repeats cannot be told from it.
        - The fixed clock fixes the seeds whatever the thread count, so the
          rest comes from the threads. The debugger confirmed it. Four more
          runs with both clocks fixed stopped before the BSpline stage and
          logged every metric call as raw bits: two runs with 16 threads and,
          as a control, two with one thread. In the first metric call of the
          rigid stage, the two 16-thread runs had the same seeds, the same
          182,917 sample points and the same input parameters, all
          bit-identical. The metric value was also bit-identical. All 6
          gradient components differed, by up to 1.0e−15 (69 ulp). So the
          threads give a different gradient for the same input: they add up
          its parts in a different order on each run. The value is not
          affected. Which ITK step adds the parts was not looked up in the
          source.
        - The small gradient difference sets the two runs on different paths
          from the first step: 53 against 63 rigid iterations. The first
          affine call already gets different input parameters (the rigid
          result), so the affine and BSpline differences come from the rigid
          stage. The two one-thread runs repeated each other in all 196 metric
          calls, inputs and outputs bit-identical; this also shows that the
          logging itself adds no difference.
        - So a bit-identical BRAINSFit result needs both
          `--numberOfThreads 1` and fixed `time()` and `clock()`. With 16
          threads a run is about twice as fast, but it needs about 100 times
          the peak memory (80.5 GB against 0.81 GB).
  - BRAINSFit writes a composite only as `.h5` and drops the folder given in
    `--outputTransform`: it writes `<name>Composite.h5` in the current
    folder. Two runs from the same folder overwrite each other's transform.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Normal shutdown (end of stdio input; Ctrl-C or SIGTERM in HTTP mode), or `--help`. In stdio mode the client stops the server by closing stdin; SIGTERM ends the process at once (exit status 143), and Ctrl-C waits for the next input line |
| `1` | The `mcp` package is missing (the message shows the install command) |
| `2` | Invalid option or failed startup check (for example a non-loopback HTTP server without a token) |

`wma_compare_qc` uses these rules. The thresholds are parameters, and the reply
echoes them; they are starting values, not validated limits:

- `low_retention`: `retained_clustered_fibers / input_fibers` is below
  `low_retention_fraction` (default 0.5) times the median of the succeeded subjects.
- `slow`: `stage_timings_s.total` is above `slow_factor` (default 2.0) times the median.
- `empty_tracts_nonempty_elsewhere`: a tract has 0 fibers here, and fibers in at
  least half of the other subjects.
- `tracts_incomplete`: `anatomical_tracts_written` is below
  `anatomical_tracts_expected`.
- The three cohort rules need at least 3 subjects with the value. Paths read from a
  batch summary (`output_dir`) must also lie inside the allowed roots.

## Not done yet

Open items, in planned order:

- Not tested: the GPU image under Docker with the NVIDIA Container Toolkit. The GPU
  image ran under udocker and Apptainer; the Docker check in CI uses the CPU image.
- Not planned: OAuth or multi-user access, and Slurm or Kubernetes scheduling.
