"""FastMCP adapter for fast-wma: ``wma mcp`` / ``wma-mcp``.

The ``mcp`` SDK (Python >= 3.10) is imported lazily, so ``--help`` and the
startup checks work, and a missing SDK gives a clear message (exit 1),
in a base install. The tool logic lives in ``core`` and ``jobs``.
"""

import argparse
import atexit
import functools
import hmac
import io
import ipaddress
import json
import os
from pathlib import Path
import signal
import sys
from typing import Any, Dict, List, Literal, Optional

from . import core, job_store, jobs

SERVER_NAME = 'fast-wma'
TRANSPORTS = ('stdio', 'streamable-http')
DEFAULT_PORT = 8765
LOOPBACK_HOSTS = ['127.0.0.1:*', 'localhost:*', '[::1]:*']
SYNC_POLL_S = 0.5
INSTALL_HINT = ('The MCP server needs Python >= 3.10 and the mcp package:\n'
                '    pip install "whitematteranalysis[mcp]"')

_INSTRUCTIONS = (
    'Tools for white matter tractography parcellation with fast-wma. Paths are '
    'server-side and must lie inside the allowed roots. Typical flow: wma_doctor, '
    'wma_detect_atlas, wma_list_tractograms, wma_inspect_tractogram, then '
    'wma_parcellate_subject (async) and wma_job_status / wma_read_qc. '
    'wma_wait_job waits for any job and sends MCP progress per stage while it waits. '
    'wma_parcellate_batch runs several subjects in one job with the atlas loaded once; '
    'wma_harden_transform applies an ITK transform to a directory of tractograms. '
    'wma_cancel_job cancels a queued job or stops a running one; '
    'wma_clear_pipeline_cache frees the GPU '
    'memory of cached pipelines. Before a job: wma_list_atlas_tracts gives the tract '
    'names for tract_filter, wma_inspect_transform checks a transform file. After '
    'several jobs: wma_compare_qc flags outlier subjects.')


class StartupError(Exception):
    """An unsafe or invalid server configuration (exit code 2)."""


def _env_list(name, sep):
    raw = os.environ.get(name, '')
    return [item for item in (part.strip() for part in raw.split(sep)) if item]


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == '':
        return default
    try:
        return int(raw)
    except ValueError:
        raise StartupError(f'{name} must be an integer, got {raw!r}')


def _job_store_path(cfg):
    """The job-store path, or None for no store (--no-job-store or ``off``)."""
    if cfg.no_job_store:
        return None
    raw = cfg.job_store if cfg.job_store is not None else os.environ.get('WMA_MCP_JOB_STORE', '')
    raw = raw.strip()
    if raw.lower() in job_store.DISABLED_VALUES:
        return None
    if raw:
        return raw
    try:
        return str(job_store.default_store_path())
    except (RuntimeError, KeyError, OSError) as exc:  # no home directory
        print(f'wma mcp: warning: no default job store ({exc}); jobs are kept in memory only',
              file=sys.stderr)
        return None


def build_parser():
    p = argparse.ArgumentParser(
        prog='wma mcp',
        description='Run the fast-wma MCP server (stdio or Streamable HTTP). '
                    'The HTTP bearer token is read only from WMA_MCP_AUTH_TOKEN.')
    p.add_argument('--transport', choices=TRANSPORTS,
                   default=os.environ.get('WMA_MCP_TRANSPORT', 'stdio'))
    p.add_argument('--host', default=os.environ.get('WMA_MCP_HOST', '127.0.0.1'))
    p.add_argument('--port', type=int, default=None, help=f'HTTP port (default {DEFAULT_PORT})')
    p.add_argument('--path', default=os.environ.get('WMA_MCP_PATH', '/mcp'),
                   help='Streamable HTTP mount path')
    p.add_argument('--allowed-root', action='append', default=None, metavar='DIR',
                   help='Allowed root directory for every tool path (repeatable; '
                        'env WMA_MCP_ALLOWED_ROOTS, os.pathsep-separated)')
    p.add_argument('--allow-any-path', action='store_true',
                   help='Allow any path on a non-loopback HTTP server (not recommended)')
    p.add_argument('--allowed-host', action='append', default=None, metavar='HOST',
                   help='Allowed Host header on a non-loopback HTTP server (repeatable)')
    p.add_argument('--allowed-origin', action='append', default=None, metavar='ORIGIN',
                   help='Allowed Origin header on a non-loopback HTTP server (repeatable)')
    p.add_argument('--slicer', default=os.environ.get('WMA_MCP_SLICER') or None,
                   help='3D Slicer executable (server-side only)')
    p.add_argument('--no-xvfb', action='store_true', help='Run Slicer without Xvfb')
    p.add_argument('--max-cached-pipelines', type=int, default=None,
                   help='Resident ORGParcellationPipeline instances (default 1; 0 = none)')
    p.add_argument('--max-jobs', type=int, default=None,
                   help='Job records kept (default 100)')
    p.add_argument('--job-store', default=None, metavar='PATH',
                   help='File that keeps the job table across restarts (env WMA_MCP_JOB_STORE; '
                        'default $XDG_STATE_HOME/wma/mcp-jobs.json or '
                        '~/.local/state/wma/mcp-jobs.json)')
    p.add_argument('--no-job-store', action='store_true',
                   help='Keep the job table in memory only (same as WMA_MCP_JOB_STORE=off)')
    p.add_argument('--no-staging-cleanup', action='store_true',
                   help='Do not remove stale .staging_* directories of dead processes '
                        '(use when output_dir is on a filesystem shared by several hosts)')
    return p


def parse_config(argv):
    """Parse arguments and environment into a namespace; raise StartupError if invalid."""
    cfg = build_parser().parse_args(argv)
    cfg.port = cfg.port if cfg.port is not None else _env_int('WMA_MCP_PORT', DEFAULT_PORT)
    if cfg.max_cached_pipelines is None:
        cfg.max_cached_pipelines = _env_int('WMA_MCP_MAX_CACHED_PIPELINES', 1)
    if cfg.max_jobs is None:
        cfg.max_jobs = _env_int('WMA_MCP_MAX_JOBS', 100)
    cfg.job_store = _job_store_path(cfg)
    if cfg.allowed_root is None:
        cfg.allowed_root = _env_list('WMA_MCP_ALLOWED_ROOTS', os.pathsep)
    if cfg.allowed_host is None:
        cfg.allowed_host = _env_list('WMA_MCP_ALLOWED_HOSTS', ',')
    if cfg.allowed_origin is None:
        cfg.allowed_origin = _env_list('WMA_MCP_ALLOWED_ORIGINS', ',')
    cfg.auth_token = os.environ.get('WMA_MCP_AUTH_TOKEN', '').strip() or None
    # argparse checks `choices` only on the command line, not on env defaults.
    if cfg.transport not in TRANSPORTS:
        raise StartupError(f'transport must be one of {TRANSPORTS}, got {cfg.transport!r} '
                           '(from WMA_MCP_TRANSPORT)')
    if not 1 <= cfg.port <= 65535:
        raise StartupError(f'--port must be between 1 and 65535, got {cfg.port}')
    if cfg.max_cached_pipelines < 0:
        raise StartupError('--max-cached-pipelines must be >= 0')
    if cfg.max_jobs < 1:
        raise StartupError('--max-jobs must be >= 1')
    if not cfg.path.startswith('/'):
        raise StartupError(f'--path must start with "/", got {cfg.path!r}')
    return cfg


def is_loopback(host):
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host.strip('[]')).is_loopback
    except ValueError:
        return False


def check_startup(cfg):
    """Apply the fail-closed rules of §6.2; return warnings, raise StartupError."""
    warnings = []
    for root in cfg.allowed_root:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise StartupError(f'--allowed-root is not an existing directory: {resolved}')
    if cfg.transport != 'streamable-http':
        return warnings
    if is_loopback(cfg.host):
        if not cfg.allowed_root:
            warnings.append('no --allowed-root: tools may read and write any path this user can')
        if not cfg.auth_token:
            warnings.append('WMA_MCP_AUTH_TOKEN is not set: other local users can reach the port')
        return warnings
    if not cfg.auth_token:
        raise StartupError(f'Refusing to listen on non-loopback host {cfg.host} without '
                           'WMA_MCP_AUTH_TOKEN')
    if not cfg.allowed_root and not cfg.allow_any_path:
        raise StartupError(f'Refusing to listen on non-loopback host {cfg.host} without '
                           '--allowed-root (or an explicit --allow-any-path)')
    if not cfg.allowed_host:
        warnings.append('no --allowed-host: only Host headers ' + ', '.join(LOOPBACK_HOSTS)
                        + ' are accepted (SSH forwarding); add --allowed-host NAME:PORT '
                          'for direct access')
    return warnings


def transport_security(cfg):
    """TransportSecuritySettings for a non-loopback host, else None (FastMCP default)."""
    if cfg.transport != 'streamable-http' or is_loopback(cfg.host):
        return None
    from mcp.server.transport_security import TransportSecuritySettings
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(cfg.allowed_host) or list(LOOPBACK_HOSTS),
        allowed_origins=list(cfg.allowed_origin))


def create_server(cfg, manager, policy):
    """Build the FastMCP instance with its 16 tools (§4, plus cancel, cache clear, three
    read-only helpers, batch parcellation, transform hardening (pure Python or 3D Slicer) and a
    wait with progress)."""
    import anyio
    from mcp.server.fastmcp import Context, FastMCP
    from mcp.types import ToolAnnotations

    host = cfg.host if cfg.transport == 'streamable-http' else '127.0.0.1'
    server = FastMCP(SERVER_NAME, instructions=_INSTRUCTIONS, host=host, port=cfg.port,
                     streamable_http_path=cfg.path, transport_security=transport_security(cfg))
    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    submit_hint = ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                  idempotentHint=False, openWorldHint=False)
    # Cancelling drops a queued request; clearing the cache loses no data.
    cancel_hint = ToolAnnotations(readOnlyHint=False, destructiveHint=True,
                                  idempotentHint=True, openWorldHint=False)
    clear_hint = ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                 idempotentHint=True, openWorldHint=False)
    server_info = {
        'transport': cfg.transport,
        'allowed_roots': len(policy.allowed_roots),
        'max_cached_pipelines': manager.max_cached_pipelines,
        'staging_cleanup': manager.staging_cleanup,
        'job_store': dict(manager.store_info),
    }

    jobs_mod = jobs  # wma_parcellate_subject has a `jobs` parameter

    async def in_thread(fn, *args, **kwargs):
        return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))

    async def wma_doctor() -> Dict[str, Any]:
        """Report Python, VTK, PyTorch/CUDA, Triton, h5py, 3D Slicer, atlas cache and the
        effective compute backend (same data as `wma doctor --json`)."""
        return await in_thread(core.doctor, server_info)

    async def wma_detect_atlas(atlas_dir: str,
                               atlas_family: Literal['auto', 'org', 'east-west', 'naba'] = 'auto',
                               validate_mrml: bool = True) -> Dict[str, Any]:
        """Validate an atlas directory; report its family, cluster count and the number of
        tract files a parcellation will write."""
        return await in_thread(core.detect_atlas, policy, atlas_dir, atlas_family, validate_mrml)

    async def wma_list_tractograms(directory: str, recursive: bool = False,
                                   pattern: Optional[str] = None,
                                   limit: int = 200) -> Dict[str, Any]:
        """List .vtp/.vtk tractography files in a directory with size and inferred case_id.
        `pattern` is a glob on the file name; hidden and .staging_* entries are skipped."""
        return await in_thread(core.list_tractograms, policy, directory, recursive, pattern, limit)

    async def wma_inspect_tractogram(path: str, full_read: bool = False) -> Dict[str, Any]:
        """Report fiber/point counts, arrays and whether 3D Slicer is needed for a .vtp/.vtk
        file. has_tensor_data marks tensors (active tensors or 9-component arrays):
        wma_harden_transform rotates them with engine 'pure_python' or 'auto' and
        refuses them with engine 'slicer', which keeps tensors unrotated (drop_tensors=True
        removes them), while wma_parcellate_subject runs such a file with 3D Slicer (its
        outputs are hardened back to subject space, where the input tensors are right). Reads only the header when it
        can; full_read=True also returns bounds_ras."""
        return await in_thread(core.inspect_tractogram, policy, path, full_read)

    async def wma_parcellate_subject(
            input_file: str, output_dir: str, atlas_dir: str,
            atlas_family: Literal['auto', 'org', 'east-west', 'naba'] = 'auto',
            reg_mode: Literal['rig', 'nonrig'] = 'rig',
            case_id: Optional[str] = None, transform: Optional[str] = None,
            fiber_length: float = 40.0, fiber_length_max: float = 260.0, jobs: int = 1,
            keep_intermediates: Literal[0, 1, 2] = 0, outlier_std: float = 2.0,
            outlier_sigma: float = 20.0, gpu: Optional[bool] = None,
            gpu_float32: Optional[bool] = None, gpu_devices: Optional[str] = None,
            nonrigid_analytic_grad: Optional[bool] = None, async_mode: bool = True,
            wait_timeout_s: float = 50.0, ctx: Context = None) -> Dict[str, Any]:
        """Queue a whole-brain ORG parcellation (registration, clustering, outlier removal,
        anatomical tracts) of one subject into <output_dir>/<case_id>. Returns a job_id;
        poll wma_job_status (it reports the current stage). With async_mode=False, waits up
        to wait_timeout_s (max 600), sends a progress notification per stage if the client
        asked for progress, and returns the job status. Existing non-empty outputs are
        never overwritten."""
        check_wait(wait_timeout_s)
        spec = await in_thread(
            jobs_mod.prepare_request, policy, input_file, output_dir, atlas_dir,
            atlas_family=atlas_family, reg_mode=reg_mode, case_id=case_id,
            transform=transform, fiber_length=fiber_length, fiber_length_max=fiber_length_max,
            jobs=jobs, keep_intermediates=keep_intermediates, outlier_std=outlier_std,
            outlier_sigma=outlier_sigma, gpu=gpu, gpu_float32=gpu_float32,
            gpu_devices=gpu_devices, nonrigid_analytic_grad=nonrigid_analytic_grad)
        submitted = manager.submit(spec)
        if async_mode:
            return submitted
        return await wait_for(submitted['job_id'], wait_timeout_s, ctx, since=0)

    async def wma_parcellate_batch(
            output_dir: str, atlas_dir: str, input_dir: Optional[str] = None,
            input_files: Optional[List[str]] = None,
            atlas_family: Literal['auto', 'org', 'east-west', 'naba'] = 'auto',
            reg_mode: Literal['rig', 'nonrig'] = 'rig', transform: Optional[str] = None,
            fiber_length: float = 40.0, fiber_length_max: float = 260.0, jobs: int = 1,
            keep_intermediates: Literal[0, 1, 2] = 0, outlier_std: float = 2.0,
            outlier_sigma: float = 20.0, gpu: Optional[bool] = None,
            gpu_float32: Optional[bool] = None, gpu_devices: Optional[str] = None,
            nonrigid_analytic_grad: Optional[bool] = None, continue_on_error: bool = False,
            skip_existing: bool = False, async_mode: bool = True,
            wait_timeout_s: float = 50.0, ctx: Context = None) -> Dict[str, Any]:
        """Queue an ORG parcellation of several subjects as one job (wraps
        ORGParcellationPipeline.run_batch: the atlas loads once). Give input_dir (its
        .vtp/.vtk files, sorted by name; case_id = file stem) or input_files. Each subject
        goes to <output_dir>/<case_id>; the job also writes
        <output_dir>/batch_qc_summary.json. transform: one file for all subjects, or a
        directory with itk_txform_<case_id>.tfm or <case_id>.tfm. Returns a job_id;
        wma_job_status shows the subject in progress (subject_index of subject_count) and
        its stage, and wma_wait_job waits with progress. With async_mode=False, waits up to
        wait_timeout_s (max 600) with a progress notification per subject stage, and
        returns the job status. continue_on_error=True runs the other subjects after a
        failure; the job then ends 'failed' with the counts in its result.
        skip_existing=True skips subjects whose output is complete; without it, existing
        non-empty outputs refuse the job."""
        check_wait(wait_timeout_s)
        spec = await in_thread(
            jobs_mod.prepare_batch_request, policy, output_dir, atlas_dir,
            input_dir=input_dir, input_files=input_files, atlas_family=atlas_family,
            reg_mode=reg_mode, transform=transform, fiber_length=fiber_length,
            fiber_length_max=fiber_length_max, jobs=jobs,
            keep_intermediates=keep_intermediates, outlier_std=outlier_std,
            outlier_sigma=outlier_sigma, gpu=gpu, gpu_float32=gpu_float32,
            gpu_devices=gpu_devices, nonrigid_analytic_grad=nonrigid_analytic_grad,
            continue_on_error=continue_on_error, skip_existing=skip_existing)
        submitted = manager.submit(spec)
        if async_mode:
            return submitted
        return await wait_for(submitted['job_id'], wait_timeout_s, ctx, since=0)

    async def wma_harden_transform(
            input_dir: str, output_dir: str, transform: str, inverse: bool = False,
            jobs: int = 1, skip_existing: bool = False,
            engine: Literal['auto', 'pure_python', 'slicer'] = 'auto',
            split_output_dir: Optional[str] = None, drop_tensors: bool = False,
            async_mode: bool = True,
            wait_timeout_s: float = 50.0, ctx: Context = None) -> Dict[str, Any]:
        """Queue a job that applies an ITK transform to every .vtp/.vtk file in input_dir
        and writes them under the same names to output_dir (wraps `wma harden`).
        transform is one file for all inputs (-t), or a directory whose *.tfm files pair
        with the inputs by sorted name (-ts; the reply lists the pairs). engine:
        'pure_python' (linear, BSpline or a composite of them; no active vector or normal
        arrays), 'slicer' (the server's 3D Slicer; also other transforms, and active vector
        and normal arrays), or 'auto' (pure Python if it reads every transform, else Slicer
        if the server has it). The Slicer engine refuses a composite .tfm whose
        CompositeTransform block has a FixedParameters line, which 3D Slicer 5.10.0
        cannot load. Tensor data (active tensors or 9-component arrays; has_tensor_data
        in wma_inspect_tractogram) is rotated by pure Python with the transform's Jacobian
        (preservation of principal directions; eigenvalues, so FA and MD, are kept). The
        Slicer engine keeps tensors unrotated, so it fails such a job, as does a file with
        tensors and active vectors or normals; drop_tensors=True removes the tensor arrays
        instead, so the outputs have no tensors (other arrays are kept). split_output_dir also writes each file's left, right and commissural fibers
        to tracts_left_hemisphere/, tracts_right_hemisphere/ and tracts_commissural/
        (needs the HemisphereLocation point array). inverse=True passes -i. Existing
        output files refuse the job unless skip_existing=True, which keeps them (each
        output is renamed into place once complete, so this also resumes a failed or
        cancelled run). The job
        runs after earlier jobs in the queue; async_mode=False waits up to
        wait_timeout_s (max 600) and returns its status."""
        check_wait(wait_timeout_s)
        spec = await in_thread(jobs_mod.prepare_harden_request, policy, input_dir,
                               output_dir, transform, inverse=inverse, jobs=jobs,
                               skip_existing=skip_existing, engine=engine,
                               split_output_dir=split_output_dir,
                               slicer_configured=bool(cfg.slicer),
                               drop_tensors=drop_tensors)
        submitted = manager.submit(spec)
        if async_mode:
            return submitted
        return await wait_for(submitted['job_id'], wait_timeout_s, ctx, since=0)

    def check_wait(wait_timeout_s):
        if not 0 <= wait_timeout_s <= jobs_mod.WAIT_TIMEOUT_MAX_S:
            raise ValueError(f'wait_timeout_s must be between 0 and '
                             f'{jobs_mod.WAIT_TIMEOUT_MAX_S}, got {wait_timeout_s}')

    async def wait_for(job_id, wait_timeout_s, ctx, since=None):
        """Wait for a job, sending a progress notification per stage it enters.

        ``since=0`` (a job submitted by this call) replays every stage from the start;
        ``since=None`` (wma_wait_job) starts at the job's current stage. Waiting only
        polls: a timeout or a cancelled call leaves the job running.
        """
        cursor = since

        async def report_new_stages():
            # Send every event since the last poll, so a fast stage is not skipped;
            # progress only increases (the manager keeps the events increasing).
            nonlocal cursor
            events, cursor = manager.progress_events(job_id, cursor)
            for progress, total, message in events:
                if ctx is not None:
                    await ctx.report_progress(progress=progress, total=total, message=message)

        if since is None and manager.is_done(job_id):  # wma_wait_job on an ended job
            return manager.status(job_id, include_tracts=False)
        deadline = anyio.current_time() + wait_timeout_s
        while not manager.is_done(job_id) and anyio.current_time() < deadline:
            await report_new_stages()
            await anyio.sleep(min(SYNC_POLL_S, max(deadline - anyio.current_time(), 0)))
        await report_new_stages()
        return manager.status(job_id, include_tracts=False)

    async def wma_wait_job(job_id: str, wait_timeout_s: float = 50.0,
                           ctx: Context = None) -> Dict[str, Any]:
        """Wait up to wait_timeout_s (max 600) for a queued or running job of any kind
        (also one submitted with async_mode=True), then return its status, as
        wma_job_status does. While it waits it sends an MCP progress notification per
        stage, if the client asked for progress: first the stage the job is in, then
        each new one. A batch counts 1 + 5 x subjects steps, with messages like
        'sub-02 (2/5): registration'. A timeout leaves the job running: call again."""
        check_wait(wait_timeout_s)
        manager.status(job_id, tail_log_lines=0)  # unknown job_id: KeyError now
        return await wait_for(job_id, wait_timeout_s, ctx)

    async def wma_job_status(job_id: str, include_tracts: bool = False,
                             tail_log_lines: int = 40) -> Dict[str, Any]:
        """Status, timing, recent log lines and (when finished) the QC summary of a job."""
        return manager.status(job_id, include_tracts=include_tracts,
                              tail_log_lines=tail_log_lines)

    async def wma_list_jobs(status: Literal['all', 'queued', 'running', 'succeeded', 'failed',
                                            'cancelled'] = 'all',
                            limit: int = 20) -> Dict[str, Any]:
        """List queued, running and recent jobs of this server process, newest first."""
        return manager.list_jobs(status=status, limit=limit)

    async def wma_cancel_job(job_id: str) -> Dict[str, Any]:
        """Cancel a job. A queued job will not run (cancelled=true). A running job gets
        cancel_requested=true: a harden job's subprocess is stopped at once; a subject or
        batch job stops when its current stage ends (no stop point inside a stage), its
        staging directory is removed, and subjects already published stay. The job then
        ends with status 'cancelled' and its output target is free again. A finished job
        is left as it is."""
        return manager.cancel(job_id)

    async def wma_clear_pipeline_cache() -> Dict[str, Any]:
        """Close the cached pipelines to free their GPU memory (atlas tensors) on a shared
        GPU. A running job keeps its pipeline until it ends; then that pipeline is closed
        too. The next job loads its atlas again."""
        return await in_thread(manager.clear_pipeline_cache)

    async def wma_read_qc(path: str, tract_filter: Optional[str] = None,
                          nonempty_only: bool = False,
                          include_tracts: bool = True) -> Dict[str, Any]:
        """Read a subject qc_summary.json (or batch_qc_summary.json); filter tracts by a
        case-insensitive name substring and/or fibers > 0."""
        return await in_thread(core.read_qc, policy, path, tract_filter, nonempty_only,
                               include_tracts)

    async def wma_list_atlas_tracts(
            atlas_family: Literal['auto', 'org', 'east-west', 'naba'] = 'org',
            atlas_dir: Optional[str] = None) -> Dict[str, Any]:
        """List the anatomical tract files a parcellation writes, per hemisphere folder.
        Each `file` is the tract key in qc_summary.json (use it for tract_filter). Without
        atlas_dir the names come from the built-in registry; with it, from the atlas
        checkout (adds extra T_*.mrml tracts and cluster counts)."""
        return await in_thread(core.list_atlas_tracts, policy, atlas_family, atlas_dir)

    async def wma_inspect_transform(path: str, case_id: Optional[str] = None) -> Dict[str, Any]:
        """Check an ITK transform (.tfm/.txt/.h5) before passing it as `transform`: block
        types, parameter counts, and whether pure-Python hardening reads it (else the job
        needs the server's 3D Slicer). A directory needs case_id, as in a job."""
        return await in_thread(core.inspect_transform, policy, path, case_id,
                               bool(cfg.slicer))

    async def wma_compare_qc(paths: List[str], tract_filter: Optional[str] = None,
                             low_retention_fraction: float = 0.5, slow_factor: float = 2.0,
                             max_subjects: int = 200) -> Dict[str, Any]:
        """Compare qc_summary.json of several subjects (directories, files, or a batch
        summary): retained fibers, empty tracts, timings, with flags for failed, low
        retention (< fraction x cohort median), slow (> factor x median) and tracts empty
        here but non-empty in most others. tract_filter adds per-tract fiber columns."""
        return await in_thread(core.compare_qc, policy, paths, tract_filter,
                               low_retention_fraction, slow_factor, max_subjects)

    for fn in (wma_doctor, wma_detect_atlas, wma_list_tractograms, wma_inspect_tractogram,
               wma_job_status, wma_wait_job, wma_list_jobs, wma_read_qc, wma_list_atlas_tracts,
               wma_inspect_transform, wma_compare_qc):
        server.add_tool(fn, annotations=read_only)
    for fn in (wma_parcellate_subject, wma_parcellate_batch, wma_harden_transform):
        server.add_tool(fn, annotations=submit_hint)
    server.add_tool(wma_cancel_job, annotations=cancel_hint)
    server.add_tool(wma_clear_pipeline_cache, annotations=clear_hint)
    return server


class BearerAuthMiddleware(object):
    """Pure ASGI middleware: HTTP requests need ``Authorization: Bearer <token>`` (§6.3).

    Other scope types (``lifespan``) pass through, so the session manager starts.
    """

    def __init__(self, app, token):
        self.app = app
        self._token = token.encode('utf-8')

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            return await self.app(scope, receive, send)
        auth = b''
        for key, value in scope.get('headers') or ():
            if key.lower() == b'authorization':
                auth = value
        scheme, _, given = auth.partition(b' ')
        if scheme.lower() == b'bearer' and hmac.compare_digest(given.strip(), self._token):
            return await self.app(scope, receive, send)
        body = json.dumps({'error': 'unauthorized',
                           'message': 'Missing or invalid bearer token'}).encode('utf-8')
        await send({'type': 'http.response.start', 'status': 401, 'headers': [
            (b'content-type', b'application/json'),
            (b'content-length', str(len(body)).encode('ascii')),
            (b'www-authenticate', b'Bearer')]})
        await send({'type': 'http.response.body', 'body': body})


def build_http_app(server, token):
    app = server.streamable_http_app()
    return BearerAuthMiddleware(app, token) if token else app


def _isolate_stdio():
    """Keep fds 0 and 1 for JSON-RPC only (§5.3).

    Everything else that writes fd 1 goes to stderr, and anything that reads
    fd 0 (a subprocess such as Slicer or xvfb-run, a C library) gets EOF
    from /dev/null instead of consuming the client's requests. The dup'ed
    protocol fds are not inheritable, so child processes never see them.
    """
    proto_in = os.dup(0)
    proto_out = os.dup(1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto_in, proto_out


async def _run_stdio(server, proto_fds):
    import anyio
    from mcp.server.stdio import stdio_server

    proto_in, proto_out = proto_fds
    reader = anyio.wrap_file(io.TextIOWrapper(os.fdopen(proto_in, 'rb'),
                                              encoding='utf-8', errors='replace'))
    writer = anyio.wrap_file(io.TextIOWrapper(os.fdopen(proto_out, 'wb'), encoding='utf-8'))
    async with stdio_server(stdin=reader, stdout=writer) as (read_stream, write_stream):
        await server._mcp_server.run(read_stream, write_stream,
                                     server._mcp_server.create_initialization_options())


def _exit_on_sigterm(signum, frame):
    # Turn SIGTERM into SystemExit so `finally` shuts the job manager down.
    # uvicorn restores this handler and re-raises the signal after it stops.
    raise SystemExit(0)


def main(argv=None):
    """Entry point of ``wma mcp`` and ``wma-mcp``; returns the exit code."""
    try:
        cfg = parse_config(sys.argv[1:] if argv is None else list(argv))
        warnings = check_startup(cfg)
    except SystemExit as exc:  # argparse: --help (0) or bad arguments (2)
        return exc.code if isinstance(exc.code, int) else 2
    except StartupError as exc:
        print(f'wma mcp: {exc}', file=sys.stderr)
        return 2
    try:
        if sys.version_info < (3, 10):
            raise ImportError('Python < 3.10')
        import mcp  # noqa: F401
    except ImportError:
        print(f'wma mcp: {INSTALL_HINT}', file=sys.stderr)
        return 1
    for message in warnings:
        print(f'wma mcp: warning: {message}', file=sys.stderr)

    # Before anything else can print: isolate the protocol fd (stdio), then route
    # Python-level stdout/stderr through the job log tee.
    proto_fds = _isolate_stdio() if cfg.transport == 'stdio' else None
    real_stderr = sys.stderr
    policy = core.PathPolicy(cfg.allowed_root)
    manager = jobs.JobManager(max_cached_pipelines=cfg.max_cached_pipelines,
                              max_jobs=cfg.max_jobs,
                              staging_cleanup=not cfg.no_staging_cleanup,
                              slicer=cfg.slicer, no_xvfb=cfg.no_xvfb,
                              job_store=cfg.job_store)
    sys.stdout = sys.stderr = jobs.LogTee(real_stderr, manager)
    atexit.register(manager.shutdown)
    if cfg.transport == 'streamable-http':
        # Not for stdio: there the SDK's stdin reader blocks in a thread, so
        # SystemExit would wait for the client's next line. The default
        # SIGTERM action ends the process; stale staging is removed later.
        try:
            signal.signal(signal.SIGTERM, _exit_on_sigterm)
        except ValueError:  # not the main thread (embedded use): keep the default
            pass
    try:
        server = create_server(cfg, manager, policy)
        if cfg.transport == 'stdio':
            import anyio
            anyio.run(_run_stdio, server, proto_fds)
        elif cfg.transport == 'streamable-http':
            import uvicorn
            app = build_http_app(server, cfg.auth_token)
            uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.port,
                                          log_level='info')).run()
    except KeyboardInterrupt:
        pass
    finally:
        atexit.unregister(manager.shutdown)
        manager.shutdown(timeout=5.0)
        sys.stdout, sys.stderr = sys.__stdout__, real_stderr
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
