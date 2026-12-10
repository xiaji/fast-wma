"""Serial job queue and pipeline cache for the MCP server (no ``mcp`` SDK, no ``torch``).

One worker thread runs jobs in FIFO order (one subject, a batch of subjects,
or a transform hardening, in pure Python or with 3D Slicer), an output-target table rejects two live
jobs for the same ``<output_dir>/<case_id>``, a job can be cancelled (a running
one at its next stage boundary), an
LRU cache keeps ``ORGParcellationPipeline`` instances (and can be cleared to free
GPU memory), a stdout tee feeds each job's log, stale
``.staging_<case_id>_<pid>`` directories of dead processes are removed before a
job starts, and an optional ``JobStore`` keeps the job table across restarts.
"""

import collections
import datetime
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from .core import TRACTOGRAPHY_SUFFIXES
from .job_store import JobStore

ATLAS_FAMILIES = ('auto', 'org', 'east-west', 'naba')
REG_MODES = ('rig', 'nonrig')
JOB_STATUSES = ('queued', 'running', 'succeeded', 'failed', 'cancelled')
JOB_KINDS = ('subject', 'batch', 'harden')
WAIT_TIMEOUT_MAX_S = 600.0
TAIL_LOG_MAX = 200
LIST_JOBS_MAX = 100
LOG_LINES_KEPT = 500
STORED_LOG_LINES = 200  # log lines of each job written to the job store
RESTART_FAILURE = 'The server stopped before the job finished'
NONRIG_ENV = 'WMA_NONRIGID_ANALYTIC_GRAD'
PREPARE_STAGE = 'prepare'  # stale staging cleanup, pipeline build and atlas load
HARDEN_STAGE = 'harden'
HARDEN_SCRIPT = 'wm_harden_transform.py'
HARDEN_MARKER = 'transform_complete.log'
HARDEN_ENGINES = ('auto', 'pure_python', 'slicer')
SPLIT_FOLDERS = ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural')
SLICER_LOG_TAIL = 20  # lines of each Slicer worker log copied to a failed job's log
BATCH_SUMMARY = 'batch_qc_summary.json'


def job_stages(kind='subject'):
    """All stages of a job in order.

    A subject job: ``prepare`` plus the pipeline's own stages. A batch job goes
    through the same stages for each subject. A harden job has one stage.
    """
    if kind == 'harden':
        return (HARDEN_STAGE,)
    from ..pipelines.org import PIPELINE_STAGES  # lazy: keeps this module light
    return (PREPARE_STAGE,) + tuple(PIPELINE_STAGES)


class JobCancelled(BaseException):
    """Raised from a job's progress callback to stop it at a stage boundary.

    Not an ``Exception``: the pipeline's ``_report_stage`` lets it through, and
    ``run()`` removes its staging directory as for any error."""


class BatchSubjectsFailed(RuntimeError):
    """Some subjects of a ``continue_on_error`` batch failed; ``job_result`` has the counts."""

    def __init__(self, message, job_result):
        super().__init__(message)
        self.job_result = job_result
_GPU_DEVICES_RE = re.compile(r'^\d+(,\d+)*$')

# Request fields that change how ORGParcellationPipeline is built (§5.2): the GPU
# tensors it keeps depend on them. Together with the resolved atlas directory and
# family they form the cache key.
PIPELINE_FIELDS = ('gpu', 'gpu_float32', 'gpu_devices')
# Request fields passed to each run() / run_batch() call; a cached pipeline
# serves every value of them.
RUN_FIELDS = ('reg_mode', 'fiber_length', 'fiber_length_max', 'jobs',
              'keep_intermediates', 'outlier_std', 'outlier_sigma', 'verbose')


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def _check_positive(name, value):
    value = float(value)
    if not value > 0 or value != value or value == float('inf'):
        raise ValueError(f'{name} must be a positive finite number, got {value!r}')
    return value


def _check_jobs(jobs):
    jobs = int(jobs)
    cpu_max = os.cpu_count() or 1
    if not 1 <= jobs <= cpu_max:
        raise ValueError(f'jobs must be between 1 and {cpu_max}, got {jobs}')
    return jobs


def _resolve_tractogram(policy, path, name):
    resolved = policy.resolve(path, name)
    if resolved.suffix.lower() not in TRACTOGRAPHY_SUFFIXES:
        raise ValueError(f'{name} must be .vtp or .vtk, got {resolved.name}')
    if not resolved.is_file():
        raise FileNotFoundError(f'Input tractography file does not exist: {resolved}')
    return resolved


def _list_input_dir(policy, directory, name='input_dir', exact_suffix=False):
    """Return ``(dir, [(file name, resolved path)])`` for the ``.vtk``/``.vtp`` files
    directly in ``directory``, sorted by name, as ``wma org`` (any suffix case) and
    ``wma harden`` (``exact_suffix``: lower case only, like its glob) list them.
    Hidden names are skipped; a link that leaves the allowed roots is refused."""
    base = policy.resolve(directory, name)
    if not base.is_dir():
        raise NotADirectoryError(f'{name} is not a directory: {base}')
    found = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        suffix = entry.suffix if exact_suffix else entry.suffix.lower()
        if entry.name.startswith('.') or suffix not in TRACTOGRAPHY_SUFFIXES:
            continue
        if entry.is_file():
            found.append((entry.name, policy.resolve(entry, name)))
    if not found:
        raise FileNotFoundError(f'No .vtp or .vtk files in {name}: {base}')
    return base, found


def _resolve_output_root(policy, output_dir, name='output_dir'):
    output_root = policy.resolve(output_dir, name)
    if output_root.exists() and not output_root.is_dir():
        raise NotADirectoryError(f'{name} is not a directory: {output_root}')
    return output_root


def _check_settings(atlas_family, reg_mode, fiber_length, fiber_length_max, jobs,
                    keep_intermediates, outlier_std, outlier_sigma, gpu, gpu_float32,
                    gpu_devices, nonrigid_analytic_grad, verbose):
    """Check the pipeline settings of a subject or batch request; return them normalized."""
    if atlas_family not in ATLAS_FAMILIES:
        raise ValueError(f'atlas_family must be one of {ATLAS_FAMILIES}, got {atlas_family!r}')
    if reg_mode not in REG_MODES:
        raise ValueError(f'reg_mode must be one of {REG_MODES}, got {reg_mode!r}')
    fiber_length = _check_positive('fiber_length', fiber_length)
    fiber_length_max = _check_positive('fiber_length_max', fiber_length_max)
    if fiber_length_max <= fiber_length:
        raise ValueError('fiber_length_max must be larger than fiber_length')
    jobs = _check_jobs(jobs)
    keep_intermediates = int(keep_intermediates)
    if keep_intermediates not in (0, 1, 2):
        raise ValueError(f'keep_intermediates must be 0, 1 or 2, got {keep_intermediates}')
    outlier_std = _check_positive('outlier_std', outlier_std)
    outlier_sigma = _check_positive('outlier_sigma', outlier_sigma)
    if gpu_devices is not None:
        gpu_devices = str(gpu_devices).replace(' ', '')
        if not _GPU_DEVICES_RE.match(gpu_devices):
            raise ValueError(f'gpu_devices must look like "0" or "0,1", got {gpu_devices!r}')
    return {
        'reg_mode': reg_mode,
        'fiber_length': fiber_length,
        'fiber_length_max': fiber_length_max,
        'jobs': jobs,
        'keep_intermediates': keep_intermediates,
        'outlier_std': outlier_std,
        'outlier_sigma': outlier_sigma,
        'gpu': None if gpu is None else bool(gpu),
        'gpu_float32': None if gpu_float32 is None else bool(gpu_float32),
        'gpu_devices': gpu_devices,
        'nonrigid_analytic_grad': (None if nonrigid_analytic_grad is None
                                   else bool(nonrigid_analytic_grad)),
        'verbose': bool(verbose),
    }


def _atlas_fields(atlas_root, atlas_family):
    # The resolved atlas location and family form the cache key, so two spellings
    # of one atlas (relative path, symlink) share one pipeline (§5.2).
    from ..atlases import resolve_atlas
    resolved = resolve_atlas(atlas_root, family=atlas_family)
    return {'atlas_dir': str(Path(resolved.base_dir).resolve()), 'atlas_family': resolved.family}


def prepare_request(policy, input_file, output_dir, atlas_dir, atlas_family='auto',
                    reg_mode='rig', case_id=None, transform=None, fiber_length=40.0,
                    fiber_length_max=260.0, jobs=1, keep_intermediates=0, outlier_std=2.0,
                    outlier_sigma=20.0, gpu=None, gpu_float32=None, gpu_devices=None,
                    nonrigid_analytic_grad=None, verbose=False):
    """Check a ``wma_parcellate_subject`` request and return a normalized spec dict.

    Runs every check that can fail fast (Tool 5): path policy, existence,
    value ranges, ``case_id``, a non-empty published output, and the atlas
    layout. It touches the disk, so the server calls it in a worker thread.
    """
    from ..pipelines.org import _validate_case_id, resolve_subject_transform  # the SDK's own case_id rule

    input_path = _resolve_tractogram(policy, input_file, 'input_file')
    output_root = _resolve_output_root(policy, output_dir)
    atlas_root = policy.resolve(atlas_dir, 'atlas_dir')
    if not atlas_root.is_dir():
        raise NotADirectoryError(f'atlas_dir is not a directory: {atlas_root}')
    transform_path = None
    if transform is not None:
        transform_path = policy.resolve(transform, 'transform')
        if not transform_path.exists():
            raise FileNotFoundError(f'Initial transform does not exist: {transform_path}')
    settings = _check_settings(atlas_family, reg_mode, fiber_length, fiber_length_max, jobs,
                               keep_intermediates, outlier_std, outlier_sigma, gpu,
                               gpu_float32, gpu_devices, nonrigid_analytic_grad, verbose)

    cid = case_id if case_id is not None else os.path.splitext(input_path.name)[0]
    cid = _validate_case_id(str(cid), output_root)
    if transform_path is not None and transform_path.is_dir():
        policy.resolve(resolve_subject_transform(transform_path, cid), 'transform')
    target = output_root / cid
    if _non_empty(target):
        raise FileExistsError(f'Output directory already exists and is non-empty: {target}')

    spec = {
        'kind': 'subject',
        'input_file': str(input_path),
        'output_root': str(output_root),
        'target': str(target),
        'targets': [str(target)],
        'case_id': cid,
        'transform': str(transform_path) if transform_path is not None else None,
    }
    spec.update(_atlas_fields(atlas_root, atlas_family))
    spec.update(settings)
    return spec


def _non_empty(target):
    return target.exists() and (not target.is_dir() or any(target.iterdir()))


def prepare_batch_request(policy, output_dir, atlas_dir, input_dir=None, input_files=None,
                          atlas_family='auto', reg_mode='rig', transform=None,
                          fiber_length=40.0, fiber_length_max=260.0, jobs=1,
                          keep_intermediates=0, outlier_std=2.0, outlier_sigma=20.0,
                          gpu=None, gpu_float32=None, gpu_devices=None,
                          nonrigid_analytic_grad=None, verbose=False,
                          continue_on_error=False, skip_existing=False):
    """Check a ``wma_parcellate_batch`` request and return a normalized spec dict.

    The subject list is fixed here: every input file and every per-case
    transform passes the path policy, and the job runs exactly these
    ``(case_id, path)`` pairs. Without ``skip_existing`` a non-empty
    ``<output_dir>/<case_id>`` refuses the request, as for one subject.
    """
    from ..pipelines.org import _validate_case_id, resolve_subject_transform

    if (input_dir is None) == (not input_files):
        raise ValueError('Give exactly one of input_dir and input_files')
    if input_dir is not None:
        _, found = _list_input_dir(policy, input_dir)
        pairs = [(os.path.splitext(name)[0], path) for name, path in found]
    else:
        if isinstance(input_files, (str, bytes)):
            raise ValueError('input_files must be a list of paths')
        pairs = []
        for item in input_files:
            path = _resolve_tractogram(policy, item, 'input_files')
            pairs.append((os.path.splitext(path.name)[0], path))
    output_root = _resolve_output_root(policy, output_dir)
    atlas_root = policy.resolve(atlas_dir, 'atlas_dir')
    if not atlas_root.is_dir():
        raise NotADirectoryError(f'atlas_dir is not a directory: {atlas_root}')
    transform_path = None
    if transform is not None:
        transform_path = policy.resolve(transform, 'transform')
        if not transform_path.exists():
            raise FileNotFoundError(f'Initial transform does not exist: {transform_path}')
    settings = _check_settings(atlas_family, reg_mode, fiber_length, fiber_length_max, jobs,
                               keep_intermediates, outlier_std, outlier_sigma, gpu,
                               gpu_float32, gpu_devices, nonrigid_analytic_grad, verbose)

    seen = {}
    existing = []
    for cid, path in pairs:
        _validate_case_id(cid, output_root)
        if cid in seen:
            raise ValueError(f'Duplicate case_id {cid!r} in the batch: {seen[cid]} and {path}')
        seen[cid] = path
        target = output_root / cid
        if _non_empty(target):
            existing.append(str(target))
            if skip_existing:
                qc = target / 'qc_summary.json'
                if qc.exists() or qc.is_symlink():
                    policy.resolve(qc, 'output_dir')
                if transform_path is not None and transform_path.is_dir():
                    try:
                        policy.resolve(resolve_subject_transform(transform_path, cid), 'transform')
                    except FileNotFoundError:
                        for cand_name in (f'itk_txform_{cid}.tfm', f'{cid}.tfm'):
                            cand = transform_path / cand_name
                            if cand.exists() or cand.is_symlink():
                                policy.resolve(cand, 'transform')
                continue  # run_batch skips it if complete; otherwise it fails there
        if transform_path is not None and transform_path.is_dir():
            policy.resolve(resolve_subject_transform(transform_path, cid), 'transform')
    if existing and not skip_existing:
        shown = ', '.join(existing[:5]) + (' ...' if len(existing) > 5 else '')
        raise FileExistsError(f'{len(existing)} output directories already exist and are '
                              f'non-empty (pass skip_existing=True to skip complete ones): '
                              f'{shown}')
    summary_file = output_root / BATCH_SUMMARY
    if summary_file.exists() and not skip_existing:
        raise FileExistsError(f'{summary_file} already exists (pass skip_existing=True to '
                              f'resume that batch; the summary is then rewritten)')

    targets = [str(output_root / cid) for cid, _ in pairs]
    spec = {
        'kind': 'batch',
        'inputs': [[cid, str(path)] for cid, path in pairs],
        'case_ids': [cid for cid, _ in pairs],
        'output_root': str(output_root),
        'target': str(output_root),
        # Each subject directory and the batch summary file are reserved.
        'targets': targets + [str(output_root / BATCH_SUMMARY)],
        'case_id': None,
        'transform': str(transform_path) if transform_path is not None else None,
        'continue_on_error': bool(continue_on_error),
        'skip_existing': bool(skip_existing),
    }
    spec.update(_atlas_fields(atlas_root, atlas_family))
    spec.update(settings)
    return spec


def _list_transform_dir(policy, transform_dir, names):
    """Pair the inputs with the ``*.tfm`` files of ``transform_dir`` as ``wma harden -ts``
    does: both sorted by name, by position. Return ``(paths, pairs, warnings)``."""
    # Same files as the script's glob('*.tfm'): lower-case suffix, no hidden names.
    found = sorted(p for p in transform_dir.iterdir()
                   if p.suffix == '.tfm' and not p.name.startswith('.') and p.is_file())
    if not found:
        raise FileNotFoundError(f'No .tfm files in the transform directory {transform_dir} '
                                f'(a directory transform reads only *.tfm, as wma harden -ts)')
    if len(found) != len(names):
        raise ValueError(f'The transform directory {transform_dir} has {len(found)} .tfm files '
                         f'for {len(names)} input files; they pair by sorted name, so the '
                         f'counts must match')
    # Resolve each one again: a link may point out of the allowed roots.
    paths = [str(policy.resolve(p, 'transform')) for p in found]
    pairs = [[name, p.name] for name, p in zip(names, found)]
    warnings = [f'{tfm} does not contain the input name {Path(name).stem!r}: check the pairing'
                for name, tfm in pairs if Path(name).stem not in tfm]
    return paths, pairs, warnings


def prepare_harden_request(policy, input_dir, output_dir, transform, inverse=False, jobs=1,
                           skip_existing=False, engine='auto', split_output_dir=None,
                           slicer_configured=False, drop_tensors=False):
    """Check a ``wma_harden_transform`` request and return a normalized spec dict.

    ``transform`` is one file for every input (``wma harden -t``) or a directory
    of ``*.tfm`` files that pair with the inputs by sorted name (``-ts``).
    ``engine`` picks the hardening tool, fixed here: ``pure_python`` needs
    transforms that ``read_itk_transform_ras`` reads, ``slicer`` needs the
    server's 3D Slicer (``slicer_configured``), and ``auto`` uses pure Python if
    it reads every transform, else Slicer if the server has it. The inputs are
    not read here, so a file with active vector or normal arrays needs
    ``engine='slicer'``. Pure Python rotates tensor data (active tensors or
    9-component arrays); the Slicer engine keeps it unrotated, so such a file fails
    that job unless ``drop_tensors`` removes those arrays from the outputs
    (``--drop-tensors``).
    """
    from ..transform import read_itk_transform_ras, slicer_transform_problem

    if engine not in HARDEN_ENGINES:
        raise ValueError(f'engine must be one of {HARDEN_ENGINES}, got {engine!r}')
    input_root, found = _list_input_dir(policy, input_dir, exact_suffix=True)
    output_root = _resolve_output_root(policy, output_dir)
    if output_root == input_root:
        raise ValueError('output_dir must differ from input_dir')
    split_root = None
    if split_output_dir is not None:
        split_root = _resolve_output_root(policy, split_output_dir, 'split_output_dir')
        if split_root == input_root:
            raise ValueError('split_output_dir must differ from input_dir')
        for folder in SPLIT_FOLDERS:
            subfolder = split_root / folder
            if subfolder.exists() or subfolder.is_symlink():
                policy.resolve(subfolder, 'split_output_dir')
    jobs = _check_jobs(jobs)
    names = [name for name, _ in found]
    transform_path = policy.resolve(transform, 'transform')
    pairs, warnings = None, []
    if transform_path.is_dir():
        transform_files, pairs, warnings = _list_transform_dir(policy, transform_path, names)
    elif transform_path.is_file():
        transform_files = [str(transform_path)]
    else:
        raise FileNotFoundError(f'Transform file does not exist: {transform_path}')

    if engine == 'slicer':
        if not slicer_configured:
            raise ValueError("engine='slicer' needs the server's 3D Slicer "
                             "(--slicer / WMA_MCP_SLICER); this server has none")
        resolved_engine = 'slicer'
    else:
        unreadable = [path for path in transform_files
                      if read_itk_transform_ras(path, inverse=bool(inverse)) is None]
        if not unreadable:
            resolved_engine = 'pure_python'
        elif engine == 'auto' and slicer_configured:
            resolved_engine = 'slicer'
        else:
            shown = ', '.join(unreadable[:3]) + (' ...' if len(unreadable) > 3 else '')
            hint = ("engine='auto' or 'slicer' uses the server's 3D Slicer" if slicer_configured
                    else 'the server has no 3D Slicer (--slicer / WMA_MCP_SLICER)')
            raise ValueError(f'Pure-Python hardening cannot read {len(unreadable)} transform '
                             f'file(s) (only linear, BSpline, or a composite of them): {shown}. '
                             f'Check them with wma_inspect_transform; {hint}.')
    if resolved_engine == 'slicer':
        for path in transform_files:
            problem = slicer_transform_problem(path)
            if problem is not None:
                raise ValueError(f"3D Slicer cannot read {path}: {problem}. "
                                 f"engine='pure_python' reads this form.")

    existing = [name for name in names if (output_root / name).exists()]
    if split_root is not None:
        existing += [f'{folder}/{name}' for folder in SPLIT_FOLDERS for name in names
                     if (split_root / folder / name).exists()]
    # wm_harden_transform.py writes each output under a temporary name and renames
    # it when complete, so an existing output (even of a failed or cancelled run)
    # is whole and skip_existing can keep it.
    if existing and not skip_existing:
        shown = ', '.join(existing[:5]) + (' ...' if len(existing) > 5 else '')
        raise FileExistsError(f'{len(existing)} output files already exist '
                              f'(pass skip_existing=True to keep them): {shown}')
    targets = [str(output_root)]
    if split_root is not None and split_root != output_root:
        targets.append(str(split_root))
    return {
        'kind': 'harden',
        'input_dir': str(input_root),
        'files': names,
        'output_root': str(output_root),
        'target': str(output_root),
        'targets': targets,
        'case_id': None,
        'reg_mode': None,
        'transform': str(transform_path),
        'transform_is_dir': pairs is not None,
        'transform_pairs': pairs,
        'inverse': bool(inverse),
        'jobs': jobs,
        'skip_existing': bool(skip_existing),
        'engine': resolved_engine,
        'split_output_dir': str(split_root) if split_root is not None else None,
        'drop_tensors': bool(drop_tensors),
        'warnings': warnings,
    }


def pipeline_key(spec):
    return (spec['atlas_dir'], spec['atlas_family']) + tuple(spec[f] for f in PIPELINE_FIELDS)


def _run_settings(spec):
    return {field: spec[field] for field in RUN_FIELDS}


def _default_pipeline_factory(**kwargs):
    from ..pipelines.org import ORGParcellationPipeline
    return ORGParcellationPipeline(**kwargs)


def _is_fatal(exc):
    """True if a pipeline that raised ``exc`` should not be reused (§5.2)."""
    if isinstance(exc, JobCancelled):
        return False  # raised between stages; the resident atlas is intact
    if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
        return True  # SystemExit, KeyboardInterrupt, ...
    return type(exc).__name__ == 'OutOfMemoryError' or 'out of memory' in str(exc).lower()


def _is_fatal_text(text):
    """``_is_fatal`` for a ``'<Type>: <message>'`` string from ``BatchResult.errors``."""
    name = str(text).split(':', 1)[0].strip()
    return name in ('MemoryError', 'OutOfMemoryError') or 'out of memory' in str(text).lower()


class PipelineCache(object):
    """LRU cache of pipelines; capacity 0 closes each pipeline after its run."""

    def __init__(self, capacity=1, factory=None, fixed_kwargs=None):
        if int(capacity) < 0:
            raise ValueError('capacity must be >= 0')
        self.capacity = int(capacity)
        self._factory = factory or _default_pipeline_factory
        self._fixed = dict(fixed_kwargs or {})
        self._items = collections.OrderedDict()
        # Guards _items only; a pipeline is popped while it runs, so close_all()
        # from another thread never closes the pipeline in use.
        self._lock = threading.Lock()
        self._closed = False
        # clear() bumps this; a pipeline taken out under an older generation is
        # closed after its run instead of going back into the cache.
        self._generation = 0

    def __len__(self):
        return len(self._items)

    def _build(self, spec):
        kwargs = dict(self._fixed)
        kwargs.update(atlas_dir=spec['atlas_dir'], atlas_family=spec['atlas_family'],
                      keep_resident=True, atomic_publish=True)
        kwargs.update((f, spec[f]) for f in PIPELINE_FIELDS)
        return self._factory(**kwargs)

    def run(self, spec, progress=None):
        """Run one subject with a cached (or new) pipeline and return its result.

        ``progress`` is passed to this run only, never kept on the pipeline.
        """
        return self._use(spec, lambda pipe: pipe.run(
            spec['input_file'], spec['output_root'], case_id=spec['case_id'],
            transform=spec['transform'], progress=progress, **_run_settings(spec)))

    def run_batch(self, spec, progress=None):
        """Run a batch spec with a cached (or new) pipeline; return its ``BatchResult``.

        A subject error that ``continue_on_error`` absorbed still drops the
        pipeline from the cache when it was fatal (out of memory).
        """
        pairs = [(cid, path) for cid, path in spec['inputs']]
        return self._use(
            spec,
            lambda pipe: pipe.run_batch(
                pairs, spec['output_root'], transform=spec['transform'],
                continue_on_error=spec['continue_on_error'],
                skip_existing=spec['skip_existing'], progress=progress,
                **_run_settings(spec)),
            reusable=lambda res: not any(_is_fatal_text(m) for m in res.errors.values()))

    def _use(self, spec, call, reusable=None):
        key = pipeline_key(spec)
        with self._lock:
            generation = self._generation
            pipe = self._items.pop(key, None)
            stale = []
            if pipe is None:
                # Free the old pipelines' GPU memory before the new one loads its atlas.
                while self._items and len(self._items) >= max(self.capacity, 1):
                    stale.append(self._items.popitem(last=False)[1])
        for old in stale:
            self._close(old)
        if pipe is None:
            pipe = self._build(spec)
        keep = self.capacity > 0
        try:
            result = call(pipe)
            if reusable is not None and not reusable(result):
                keep = False
            return result
        except BaseException as exc:
            if _is_fatal(exc):
                keep = False
            raise
        finally:
            with self._lock:
                keep = keep and not self._closed and generation == self._generation
                if keep:
                    self._items[key] = pipe
            if not keep:
                self._close(pipe)

    def clear(self):
        """Close the cached pipelines and return how many were closed.

        A pipeline in use by a running job is closed when that run ends. The
        cache stays open: the next job builds a new pipeline.
        """
        with self._lock:
            self._generation += 1
            pipes = list(self._items.values())
            self._items.clear()
        for pipe in pipes:
            self._close(pipe)
        return len(pipes)

    def close_all(self):
        with self._lock:
            self._closed = True
        self.clear()

    @staticmethod
    def _close(pipe):
        try:
            pipe.close()
        except Exception as exc:  # closing must not hide the job's own outcome
            print(f'[wma-mcp] pipeline close failed: {type(exc).__name__}: {exc}',
                  file=sys.__stderr__)


def _pid_alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except OSError:
        return True  # e.g. PermissionError: the process exists under another user
    return True


def cleanup_stale_staging(output_root, case_id):
    """Remove ``.staging_<case_id>_<pid>`` directories of dead local processes (§5.5).

    Only this ``case_id`` is touched; this process's own pid and live pids
    are kept. Returns the removed paths. Does nothing on Windows, where
    ``os.kill(pid, 0)`` would terminate the process.
    """
    root = Path(output_root)
    if os.name == 'nt' or not root.is_dir():
        return []
    prefix = f'.staging_{case_id}_'
    removed = []
    for entry in root.iterdir():
        rest = entry.name[len(prefix):] if entry.name.startswith(prefix) else ''
        if not rest.isdigit() or int(rest) == os.getpid():
            continue
        if entry.is_symlink() or not entry.is_dir() or _pid_alive(int(rest)):
            continue
        shutil.rmtree(str(entry), ignore_errors=True)
        if not entry.exists():
            removed.append(str(entry))
    return removed


class Job(object):
    def __init__(self, spec, seq):
        self.job_id = f"wma-{datetime.datetime.now():%Y%m%d}-{uuid.uuid4().hex[:8]}"
        self.seq = seq
        self.spec = spec
        self.kind = spec.get('kind', 'subject')
        self.status = 'queued'
        self.created_at = _now()
        self.started_at = None
        self.finished_at = None
        self._t_start = None
        self._t_end = None
        self.log = collections.deque(maxlen=LOG_LINES_KEPT)
        self._log_lock = threading.Lock()
        self.result = None
        self.error = None
        self.done = threading.Event()
        self.stage = None
        # [{'stage', 'started_at', 'seconds'}]; 'seconds' is None while the stage runs.
        # A batch job keeps the history of its current subject only.
        self.stage_history = []
        self._stage_t = None
        self.subject = None  # batch: case_id of the subject in progress
        # MCP progress, one (progress, total, message) per stage entered; progress
        # only increases. Not stored in the job store.
        self.progress_events = []
        self.cancel_requested = False  # wma_cancel_job on a running job
        self._cached_record = None

    @property
    def elapsed_seconds(self):
        if self._t_start is None:
            return None
        end = self._t_end if self._t_end is not None else time.monotonic()
        return round(end - self._t_start, 2)

    def append_log(self, line):
        with self._log_lock:
            self.log.append(line)

    def extend_log(self, lines):
        with self._log_lock:
            self.log.extend(lines)

    def log_tail(self, n):
        if not n:
            return []
        with self._log_lock:
            return list(self.log)[-n:]

    def log_snapshot(self):
        with self._log_lock:
            return list(self.log)

    def to_record(self):
        """The job as JSON-ready data for the job store (cached once finished)."""
        if self._cached_record is not None:
            return self._cached_record
        rec = {
            'job_id': self.job_id, 'seq': self.seq, 'kind': self.kind, 'status': self.status,
            'spec': self.spec, 'created_at': self.created_at, 'started_at': self.started_at,
            'finished_at': self.finished_at, 'elapsed_seconds': self.elapsed_seconds,
            'stage': self.stage, 'stage_history': [dict(e) for e in self.stage_history],
            'subject': self.subject, 'log': self.log_tail(STORED_LOG_LINES),
            'result': self.result, 'error': self.error,
        }
        if self.done.is_set():
            self._cached_record = rec
        return rec

    @classmethod
    def from_record(cls, rec):
        """A finished job from a stored record. A job that was queued or running
        when its server stopped comes back failed; nothing runs it again."""
        job = cls(rec['spec'], int(rec['seq']))
        job.job_id = str(rec['job_id'])
        job.status = rec['status']
        if job.kind not in JOB_KINDS or job.status not in JOB_STATUSES:
            raise ValueError(f'kind {job.kind!r} / status {job.status!r}')
        job.created_at = rec.get('created_at')
        job.started_at = rec.get('started_at')
        job.finished_at = rec.get('finished_at')
        job.stage = rec.get('stage')
        job.stage_history = [dict(e) for e in rec.get('stage_history') or []]
        job.subject = rec.get('subject')
        job.extend_log(rec.get('log') or [])
        job.result = rec.get('result')
        job.error = rec.get('error')
        elapsed = rec.get('elapsed_seconds')
        if job.status in ('queued', 'running'):
            job.status = 'failed'
            job.error = {'type': 'RuntimeError', 'message': RESTART_FAILURE}
            job.finished_at = _now()
            job.append_log(f'[wma-mcp] {RESTART_FAILURE}; marked failed at restart')
        elif elapsed is not None:
            job._t_start, job._t_end = 0.0, float(elapsed)
        job.done.set()
        return job


class JobManager(object):
    """Single-worker FIFO job queue with an output-target table (§5.1)."""

    def __init__(self, pipeline_factory=None, max_cached_pipelines=1, max_jobs=100,
                 staging_cleanup=True, slicer=None, no_xvfb=False, gpu_strict=None,
                 job_store=None, stage_save_interval_s=0.25):
        """``job_store`` is the path of the job-table file, or None to keep jobs
        in memory only (see ``JobStore``). ``slicer`` and ``no_xvfb`` go to the
        pipelines and to harden jobs with the Slicer engine."""
        if int(max_jobs) < 1:
            raise ValueError('max_jobs must be >= 1')
        self.max_jobs = int(max_jobs)
        self.slicer = slicer
        self.no_xvfb = bool(no_xvfb)
        self.staging_cleanup = bool(staging_cleanup)
        self._cache = PipelineCache(
            max_cached_pipelines, pipeline_factory,
            {'slicer': slicer, 'no_xvfb': bool(no_xvfb), 'gpu_strict': gpu_strict})
        self._lock = threading.RLock()
        self._jobs = collections.OrderedDict()
        self._targets = {}
        self._queue = queue.Queue()
        self._seq = 0
        self._current = None
        self._closed = False
        self._worker = None
        self._child = None  # the running harden subprocess, stopped on shutdown
        self._store = None
        self._store_lock = threading.Lock()
        self._save_gen = 0
        self._flushed_gen = 0
        self._last_stage_save_t = 0.0
        self._stage_save_interval_s = max(0.0, float(stage_save_interval_s))
        self.store_info = {'path': None, 'persistent': False, 'reason': 'disabled',
                           'restored_jobs': 0, 'marked_failed': 0}
        if job_store is not None:
            store = JobStore(job_store)
            records = store.open()
            self.store_info = store.info
            if records is not None:
                self._store = store
                with self._lock:
                    self._restore(records)
                    init_snap = self._prepare_save_locked(force=True, fsync=True)
                self._commit_save(init_snap)
        self._ensure_worker()

    # ----- public API -------------------------------------------------
    @property
    def current_job(self):
        return self._current

    @property
    def max_cached_pipelines(self):
        return self._cache.capacity

    def submit(self, spec):
        """Queue a spec from ``prepare_request``, ``prepare_batch_request`` or
        ``prepare_harden_request``; return the submit summary."""
        targets = _targets(spec)
        with self._lock:
            if self._closed:
                raise RuntimeError('The job manager is shut down')
            self._ensure_worker()
            for target in targets:
                owner = self._targets.get(target)
                if owner is not None:
                    raise FileExistsError(
                        f"Output target {target} is already used by job {owner} "
                        f"({self._jobs[owner].status})")
            self._seq += 1
            job = Job(dict(spec), self._seq)
            self._jobs[job.job_id] = job
            for target in targets:
                self._targets[target] = job.job_id
            self._evict_finished()
            self._queue.put(job)
            save_snap = self._prepare_save_locked(force=True, fsync=True)
            out = {'job_id': job.job_id, 'kind': job.kind, 'status': job.status}
            if job.kind == 'subject':
                out.update(case_id=spec['case_id'], input_file=spec['input_file'])
            elif job.kind == 'batch':
                out.update(subject_count=len(spec['inputs']), case_ids=list(spec['case_ids']))
            else:
                out.update(input_dir=spec['input_dir'], file_count=len(spec['files']),
                           transform=spec['transform'], inverse=spec['inverse'],
                           engine=spec.get('engine', 'pure_python'),
                           split_output_dir=spec.get('split_output_dir'),
                           drop_tensors=bool(spec.get('drop_tensors')))
                if spec.get('transform_pairs'):
                    out['transform_pairs'] = spec['transform_pairs']
                if spec.get('warnings'):
                    out['warnings'] = list(spec['warnings'])
            out.update(output_dir=spec['target'], reg_mode=spec['reg_mode'],
                       submitted_at=job.created_at)
        self._commit_save(save_snap)
        return out

    def is_done(self, job_id):
        return self._get(job_id).done.is_set()

    def stage_names(self, job_id):
        """Names of the stages the job has entered, in order (for progress replay)."""
        with self._lock:
            return [entry['stage'] for entry in self._get(job_id).stage_history]

    def progress_events(self, job_id, since=None):
        """Return ``(events, cursor)``: the job's progress events from index
        ``since`` on, and the index to pass next time. ``since=None`` starts at the
        latest event, so a new watcher of a long batch gets one event, not all."""
        with self._lock:
            events = self._get(job_id).progress_events
            if since is None:
                since = max(len(events) - 1, 0)
            return list(events[since:]), len(events)

    def wait(self, job_id, timeout=None):
        """Block until the job ends or ``timeout`` passes; return is_done."""
        return self._get(job_id).done.wait(timeout)

    def status(self, job_id, include_tracts=False, tail_log_lines=40):
        tail = int(tail_log_lines)
        if not 0 <= tail <= TAIL_LOG_MAX:
            raise ValueError(f'tail_log_lines must be between 0 and {TAIL_LOG_MAX}, got {tail}')
        with self._lock:
            self._ensure_worker()
            job = self._get(job_id)
            out = self._summary(job)
            del out['reg_mode'], out['output_dir']
            out['stage_elapsed_s'] = (round(time.monotonic() - job._stage_t, 2)
                                      if job.status == 'running' and job._stage_t is not None
                                      else None)
            out['stage_history'] = [dict(entry) for entry in job.stage_history]
            out['log_tail'] = job.log_tail(tail)
            out['result'] = self._result_view(job.result, include_tracts)
            out['error'] = dict(job.error) if job.error else None
            return out

    def list_jobs(self, status='all', limit=20):
        if status != 'all' and status not in JOB_STATUSES:
            raise ValueError(f"status must be 'all' or one of {JOB_STATUSES}, got {status!r}")
        limit = int(limit)
        if not 1 <= limit <= LIST_JOBS_MAX:
            raise ValueError(f'limit must be between 1 and {LIST_JOBS_MAX}, got {limit}')
        with self._lock:
            self._ensure_worker()
            jobs = [j for j in reversed(self._jobs.values())
                    if status == 'all' or j.status == status]
            return {
                'total_tracked': len(self._jobs),
                'active_count': sum(j.status == 'running' for j in self._jobs.values()),
                'queued_count': sum(j.status == 'queued' for j in self._jobs.values()),
                'jobs': [self._summary(j) for j in jobs[:limit]],
            }

    def cancel(self, job_id):
        """Cancel a job. A queued job ends at once. A running harden job's
        subprocess is stopped at once; a running subject or batch job stops at
        its next stage boundary (the pipeline has no stop point inside a stage)."""
        child = None
        save_snap = None
        with self._lock:
            self._ensure_worker()
            job = self._get(job_id)
            previous = job.status
            requested = False
            if previous == 'queued':
                job.append_log('[wma-mcp] cancelled while queued')
                self._finish(job, status='cancelled', defer_save=True)
                save_snap = self._prepare_save_locked(force=True, fsync=True)
                message = 'The queued job was cancelled; its output target is free again.'
            elif previous == 'running':
                requested = True
                if not job.cancel_requested:
                    job.cancel_requested = True
                    job.append_log(f'[wma-mcp] cancel requested in stage {job.stage}')
                if job.kind == 'harden':
                    child = self._child if self._current is job else None
                    message = ('The harden subprocess is being stopped. The files it '
                               'finished stay in output_dir, each complete (a file is '
                               'renamed to its name once written); submit again with '
                               'skip_existing=True to do the rest.')
                else:
                    message = ('The job stops when its current stage ends (no stop point '
                               'inside a stage); its staging directory is removed and '
                               'nothing more is published. A cancel in the last stage '
                               '(output) lets the job succeed. Use wma_wait_job or '
                               'wma_job_status to see it end.')
            else:
                message = f'The job already ended ({previous}).'
            reply = {
                'job_id': job.job_id,
                'cancelled': previous == 'queued',
                'cancel_requested': requested,
                'previous_status': previous,
                'status': job.status,
                'message': message,
            }
        self._commit_save(save_snap)
        # Outside the lock: send SIGTERM immediately and escalate to SIGKILL if it ignores SIGTERM.
        if child is not None and child.poll() is None:
            _stop_process_tree(child)
            threading.Thread(
                target=_escalate_stop_process_tree,
                args=(child, 3.0),
                name='wma-mcp-cancel-kill',
                daemon=True,
            ).start()
        return reply

    def clear_pipeline_cache(self):
        """Close the cached pipelines to free their GPU and host memory."""
        with self._lock:
            current = self._current
        closed = self._cache.clear()
        return {
            'closed_pipelines': closed,
            'running_job_id': current.job_id if current is not None else None,
            'running_job_pipeline_closed_after_run': current is not None,
        }

    def append_log(self, text):
        """Add captured output to the running job's log (used by LogTee)."""
        job = self._current
        if job is not None:
            job.append_log(text)

    def shutdown(self, timeout=None):
        """Stop the worker, fail queued jobs and close cached pipelines (§5.5)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            child = self._child
            for job in self._jobs.values():
                if job.status == 'queued':
                    self._finish(
                        job,
                        error={'type': 'RuntimeError',
                               'message': 'The MCP server shut down before the job ran'},
                        defer_save=True,
                    )
            shutdown_snap = self._prepare_save_locked(force=True, fsync=True)
            self._queue.put(None)
            worker = self._worker
        self._commit_save(shutdown_snap)
        if child is not None and child.poll() is None:
            _stop_process_tree(child)  # the worker is a daemon: do not orphan the child
        # The running job's staging directory is left alone: deleting it here
        # races the worker's os.replace() into <output_dir>/<case_id> and can
        # strip files from a just-published subject. A failed run removes its
        # own staging; a killed one is removed by cleanup_stale_staging later.
        if worker is not None and timeout:
            worker.join(timeout)
            if child is not None and child.poll() is None:
                _end_process_group(child, grace_s=0.5)
                worker.join(min(2.0, float(timeout)))
        self._cache.close_all()
        # A job that is still running keeps saving its end; the process exit
        # releases the store lock then.
        if self._store is not None and not (worker and worker.is_alive()):
            self._store.close()

    # ----- internals --------------------------------------------------
    def _get(self, job_id):
        job = self._jobs.get(job_id)
        if job is None:
            where = ('kept across restarts' if self._store is not None
                     else 'kept in memory only')
            raise KeyError(f'Unknown job_id {job_id!r} (the server keeps the last '
                           f'{self.max_jobs} jobs, {where})')
        return job

    def _restore(self, records):
        """Load stored jobs (oldest first), newest ``max_jobs`` of them."""
        restored = []
        for rec in records:
            try:
                job = Job.from_record(rec)
                self._summary(job)  # the record has what status() needs
            except Exception as exc:  # one bad record must not stop the server
                print(f'wma mcp: warning: skipped a stored job record: {exc!r}', file=sys.stderr)
                continue
            if job.job_id not in self._jobs:
                restored.append((job, rec.get('status')))
                self._jobs[job.job_id] = job
        for job_id in list(self._jobs)[:max(0, len(self._jobs) - self.max_jobs)]:
            del self._jobs[job_id]
        self._seq = max([job.seq for job in self._jobs.values()] + [0])
        self.store_info['restored_jobs'] = len(self._jobs)
        self.store_info['marked_failed'] = sum(
            1 for job, old in restored if job.job_id in self._jobs and old in ('queued', 'running'))

    def _prepare_save_locked(self, force=True, fsync=True):
        """Capture an in-memory record snapshot under ``self._lock`` for lock-free disk flush."""
        if self._store is None:
            return None
        now = time.monotonic()
        if not force and (now - self._last_stage_save_t) < self._stage_save_interval_s:
            return None
        self._save_gen += 1
        self._last_stage_save_t = now
        try:
            records = [job.to_record() for job in self._jobs.values()]
        except Exception as exc:
            print(f'wma mcp: warning: could not save the job table: {exc!r}', file=sys.stderr)
            return None
        return (self._save_gen, records, bool(fsync))

    def _commit_save(self, snapshot):
        """Persist ``snapshot`` outside ``self._lock``, skipping superseded generations."""
        if snapshot is None or self._store is None:
            return
        gen, records, do_fsync = snapshot
        with self._store_lock:
            if gen <= self._flushed_gen:
                return
            if self._store.save(records, fsync=do_fsync):
                self._flushed_gen = gen

    def _save(self):
        """Write the job table to the store, if there is one (never raises)."""
        with self._lock:
            snap = self._prepare_save_locked(force=True, fsync=True)
        self._commit_save(snap)

    def _queue_position(self, job):
        if job.status != 'queued':
            return None
        return 1 + sum(1 for j in self._jobs.values() if j.status == 'queued' and j.seq < job.seq)

    def _summary(self, job):
        stages = job_stages(job.kind)
        out = {
            'job_id': job.job_id,
            'kind': job.kind,
            'status': job.status,
            # Batch: the subject in progress (or the last one that started a stage).
            'case_id': job.subject if job.kind == 'batch' else job.spec['case_id'],
            'reg_mode': job.spec['reg_mode'],
            'queue_position': self._queue_position(job),
            # Running: the current stage. Ended: the last stage entered (where a
            # failed or cancelled job stopped). Queued, or cancelled while queued: None.
            'stage': job.stage,
            'stage_index': stages.index(job.stage) + 1 if job.stage in stages else None,
            'stage_count': len(stages),
            'created_at': job.created_at,
            'started_at': job.started_at,
            'finished_at': job.finished_at,
            'elapsed_seconds': job.elapsed_seconds,
            'output_dir': job.spec['target'],
        }
        if job.cancel_requested and job.status == 'running':
            out['cancel_requested'] = True
        if job.kind == 'batch':
            case_ids = job.spec['case_ids']
            out['subject_index'] = (case_ids.index(job.subject) + 1
                                    if job.subject in case_ids else None)
            out['subject_count'] = len(case_ids)
        return out

    @staticmethod
    def _result_view(result, include_tracts):
        if result is None:
            return None
        out = dict(result)
        if 'qc_summary' in out:  # subject jobs; batch and harden results have none
            qc = dict(out['qc_summary'] or {})
            if not include_tracts:
                qc.pop('tracts', None)
            out['qc_summary'] = qc
        return out

    def _evict_finished(self):
        excess = len(self._jobs) - self.max_jobs
        for job_id in [j.job_id for j in self._jobs.values() if j.done.is_set()]:
            if excess <= 0:
                break
            del self._jobs[job_id]
            excess -= 1

    def _enter_stage(self, job, stage, subject=None):
        """The pipeline's progress callback: stop here if a cancel was requested."""
        if job.cancel_requested:
            raise JobCancelled(f'cancelled before stage {stage}')
        self._set_stage(job, stage, subject)

    def _set_stage(self, job, stage, subject=None):
        """Record that ``job`` entered ``stage`` (called on the worker thread).

        ``subject`` is the batch case_id; a new subject starts a new history.
        """
        with self._lock:
            if job.done.is_set() or (job.stage, job.subject) == (stage, subject):
                return
            now = time.monotonic()
            self._close_stage(job, now)
            prefix = '[wma-mcp] '
            if subject != job.subject:
                job.stage_history = []
                job.subject = subject
            if subject is not None:
                case_ids = job.spec['case_ids']
                index = case_ids.index(subject) + 1 if subject in case_ids else '?'
                prefix += f'subject {index}/{len(case_ids)} {subject}: '
            job.stage = stage
            job._stage_t = now
            job.stage_history.append({'stage': stage, 'started_at': _now(), 'seconds': None})
            stages = job_stages(job.kind)
            pos = f'{stages.index(stage) + 1}/{len(stages)}' if stage in stages else '?'
            job.append_log(f'{prefix}stage {pos}: {stage}')
            self._add_progress(job, stage, subject)
            first_stage = len(job.progress_events) <= 2
            save_snap = self._prepare_save_locked(force=first_stage, fsync=False)
        self._commit_save(save_snap)

    @staticmethod
    def _add_progress(job, stage, subject):
        """Append the MCP progress event of a stage (under the manager lock).

        Subject job: ``progress`` 1-6 of 6, message the stage. Batch job: ``prepare``
        is 1, then 5 stages per subject: 1 + 5 x subjects in all, message
        ``<case_id> (<i>/<n>): <stage>``. Harden job: 1 of 1.
        """
        stages = job_stages(job.kind)
        if stage not in stages:
            return
        index = stages.index(stage)
        if job.kind == 'batch' and index > 0:
            case_ids = job.spec['case_ids']
            if subject not in case_ids:
                return
            i = case_ids.index(subject)
            per_subject = len(stages) - 1
            event = (2 + i * per_subject + index - 1, 1 + per_subject * len(case_ids),
                     f'{subject} ({i + 1}/{len(case_ids)}): {stage}')
        elif job.kind == 'batch':
            event = (1, 1 + (len(stages) - 1) * len(job.spec['case_ids']), stage)
        else:
            event = (index + 1, len(stages), stage)
        if not job.progress_events or event[0] > job.progress_events[-1][0]:
            job.progress_events.append(event)

    @staticmethod
    def _close_stage(job, now):
        if job.stage_history and job.stage_history[-1]['seconds'] is None:
            job.stage_history[-1]['seconds'] = round(now - job._stage_t, 3)

    def _finish(self, job, result=None, error=None, status=None, defer_save=False):
        with self._lock:
            self._close_stage(job, time.monotonic())
            job.result = result
            job.error = error
            job.status = status or ('failed' if error else 'succeeded')
            job.finished_at = _now()
            if job._t_start is not None:
                job._t_end = time.monotonic()
            for target in _targets(job.spec):
                if self._targets.get(target) == job.job_id:
                    del self._targets[target]
            job._cached_record = None
            job.done.set()
            job._cached_record = job.to_record()
            snap = None if defer_save else self._prepare_save_locked(force=True, fsync=True)
        self._commit_save(snap)
        return None

    def _ensure_worker(self):
        """Restart the worker if it died; its running job is marked failed (§5.1)."""
        if self._closed or (self._worker is not None and self._worker.is_alive()):
            return
        recovered = False
        for job in list(self._jobs.values()):
            if job.status == 'running' and not job.done.is_set():
                self._finish(job, error={'type': 'RuntimeError',
                                         'message': 'The job worker thread died'},
                             defer_save=True)
                recovered = True
        if recovered:
            snap = self._prepare_save_locked(force=True, fsync=True)
            self._commit_save(snap)
        self._current = None
        self._worker = threading.Thread(target=self._loop, name='wma-mcp-worker', daemon=True)
        self._worker.start()

    def _loop(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                if job.done.is_set():  # cancelled, or failed at shutdown, while queued
                    continue
                job.status = 'running'
                job.started_at = _now()
                job._t_start = time.monotonic()
                self._current = job
                start_snap = self._prepare_save_locked(force=True, fsync=True)
            self._commit_save(start_snap)
            result = error = status = None
            try:
                result = self._execute(job)
            except BaseException as exc:  # SystemExit from legacy exit() must not kill the worker
                result = getattr(exc, 'job_result', None)
                if isinstance(exc, JobCancelled):
                    status = 'cancelled'
                    job.append_log(f'[wma-mcp] cancelled in stage {job.stage}')
                else:
                    error = {'type': type(exc).__name__, 'message': str(exc)}
            finally:
                end_snap = None
                try:
                    with self._lock:
                        self._finish(
                            job, result=result, error=error, status=status, defer_save=True)
                        self._current = None
                        end_snap = self._prepare_save_locked(force=True, fsync=True)
                finally:
                    self._commit_save(end_snap)

    def _execute(self, job):
        spec = job.spec
        if job.kind == 'harden':
            return self._execute_harden(job)
        self._set_stage(job, PREPARE_STAGE)
        if self.staging_cleanup:
            case_ids = spec['case_ids'] if job.kind == 'batch' else [spec['case_id']]
            for cid in case_ids:
                for path in cleanup_stale_staging(spec['output_root'], cid):
                    job.append_log(f'[wma-mcp] removed stale staging directory {path}')
        old_env = os.environ.get(NONRIG_ENV)
        override = spec.get('nonrigid_analytic_grad')
        if override is not None:
            os.environ[NONRIG_ENV] = '1' if override else '0'
        started = time.time()
        try:
            if job.kind == 'batch':
                res = self._cache.run_batch(
                    spec, progress=lambda cid, stage: self._enter_stage(job, stage, cid))
            else:
                res = self._cache.run(spec, progress=lambda stage: self._enter_stage(job, stage))
        except JobCancelled as exc:
            if job.kind == 'batch':
                exc.job_result = _cancelled_batch_result(spec, started)
            raise
        finally:
            if override is not None:
                if old_env is None:
                    os.environ.pop(NONRIG_ENV, None)
                else:
                    os.environ[NONRIG_ENV] = old_env
        if job.kind == 'batch':
            return _batch_result(res)
        output_dir = Path(res.output_dir)
        return {
            'output_dir': str(output_dir),
            'tracts_dir': str(res.tracts_dir),
            'qc_summary_path': str(output_dir / 'qc_summary.json'),
            'qc_summary': dict(res.qc_summary),
        }

    def _harden_command(self, spec):
        """The ``wm_harden_transform.py`` command line of a harden job."""
        from ..cli import resolve_script

        script = resolve_script(HARDEN_SCRIPT)
        if script is None:
            raise FileNotFoundError(f'Could not locate {HARDEN_SCRIPT}')
        cmd = [sys.executable, script, '-j', str(spec['jobs']),
               '-ts' if spec.get('transform_is_dir') else '-t', spec['transform']]
        if spec['inverse']:
            cmd.append('-i')
        if spec.get('split_output_dir'):
            cmd += ['--split-output-directory', spec['split_output_dir']]
        if spec.get('drop_tensors'):
            cmd.append('--drop-tensors')
        if spec.get('engine', 'pure_python') != 'slicer':
            return cmd + ['--pure-python', spec['input_dir'], spec['output_root']]
        from ..pipelines.org import resolve_slicer_executable

        slicer = resolve_slicer_executable(self.slicer)
        if slicer is None or not slicer.is_file():
            raise FileNotFoundError(f'3D Slicer executable not found: {self.slicer!r} '
                                    f'(--slicer / WMA_MCP_SLICER)')
        if self.no_xvfb:
            cmd.append('--no-xvfb')
        return cmd + [spec['input_dir'], spec['output_root'], str(slicer)]

    def _execute_harden(self, job):
        """Run ``wm_harden_transform.py`` (pure Python or 3D Slicer) and stream its
        output to the log."""
        spec = job.spec
        self._set_stage(job, HARDEN_STAGE)
        cmd = self._harden_command(spec)
        env = os.environ.copy()
        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / 'pyproject.toml').is_file():  # source checkout, as in `wma <cmd>`
            parts = [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p]
            if str(repo_root) not in parts:
                env['PYTHONPATH'] = os.pathsep.join([str(repo_root)] + parts)
        if job.cancel_requested:
            raise JobCancelled('cancelled before the harden subprocess started')
        job.append_log('[wma-mcp] run: ' + ' '.join(cmd))
        # fds 0 and 1 may carry JSON-RPC (stdio): the child gets /dev/null and a pipe.
        # Its own session, so a stop reaches the Slicer workers and xvfb-run too.
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env, text=True,
                                errors='replace', start_new_session=(os.name == 'posix'))
        with self._lock:
            self._child = proc
            stopping = self._closed or job.cancel_requested
        try:
            if stopping:
                _stop_process_tree(proc)
            for line in proc.stdout:
                job.append_log(line.rstrip('\n'))
        finally:
            with self._lock:
                self._child = None
            # Stop any lingering workers/xvfb in proc's process group BEFORE proc.wait()
            # reaps proc.pid so killpg never signals a reused PID.
            if proc.poll() is None:
                _end_process_group(proc, grace_s=1.0)
                if proc.poll() is None:
                    _stop_process_tree(proc, getattr(signal, 'SIGKILL', signal.SIGTERM))
            else:
                _end_process_group(proc)
            proc.stdout.close()
            returncode = proc.wait()
        output_root = Path(spec['output_root'])
        if returncode != 0 and job.cancel_requested:
            raise JobCancelled(f'{HARDEN_SCRIPT} stopped by wma_cancel_job (exit code {returncode})')
        if returncode != 0:
            snapshot = job.log_snapshot()
            last = next((line for line in reversed(snapshot) if line.strip()), '')
            if spec.get('engine') == 'slicer':
                _append_slicer_logs(job)
                snapshot = job.log_snapshot()
            # Slicer refuses a file with tensor data, and both engines one with
            # tensors plus vectors or normals; with Slicer the reason is in a worker
            # log, which _append_slicer_logs just added.
            refused = next((line.strip() for line in reversed(snapshot)
                            if 'has tensor data' in line), None)
            if refused is None and '--drop-tensors' in last:
                refused = last  # a tensor array that pure Python cannot rotate
            if refused is not None:
                last = (refused.replace('Pass --drop-tensors to harden it with 3D Slicer',
                                        "Pass drop_tensors=True with engine='slicer' to harden it")
                        .replace('--drop-tensors', 'drop_tensors=True')
                        .replace('(--pure-python, or auto when it reads the transform)',
                                 "(engine='pure_python', or 'auto' when it reads the transform)"))
            elif 'vector/normal' in last and spec.get('engine', 'pure_python') == 'pure_python':
                last += (" (engine='slicer' transforms them" if self.slicer
                         else ' (they need a server with 3D Slicer')
                last += ')'
            raise RuntimeError(f'{HARDEN_SCRIPT} exited with code {returncode}: {last}')
        marker = output_root / HARDEN_MARKER
        missing = [name for name in spec['files'] if not (output_root / name).is_file()]
        split_dir = spec.get('split_output_dir')
        if split_dir:
            missing += [f'{folder}/{name}' for folder in SPLIT_FOLDERS for name in spec['files']
                        if not (Path(split_dir) / folder / name).is_file()]
        if missing or not marker.is_file():
            raise RuntimeError(f'{HARDEN_SCRIPT} ended without all outputs: '
                               f'{len(missing)} missing, marker present: {marker.is_file()}')
        result = {
            'output_dir': str(output_root),
            'transform': spec['transform'],
            'inverse': spec['inverse'],
            'engine': spec.get('engine', 'pure_python'),
            'drop_tensors': bool(spec.get('drop_tensors')),
            'file_count': len(spec['files']),
            'files': list(spec['files']),
            'marker_path': str(marker),
        }
        if split_dir:
            result['split_output_dir'] = split_dir
            result['split_folders'] = list(SPLIT_FOLDERS)
        if spec.get('transform_pairs'):
            result['transform_pairs'] = spec['transform_pairs']
        return result


def _stop_process_tree(proc, sig=signal.SIGTERM):
    """Signal a child started with ``start_new_session`` and everything it started."""
    try:
        if hasattr(os, 'killpg'):
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
    except (ProcessLookupError, PermissionError):
        pass


def _escalate_stop_process_tree(proc, grace_s=3.0):
    """Escalate SIGTERM to SIGKILL if ``proc`` does not exit within ``grace_s``."""
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    if proc.poll() is None:
        _stop_process_tree(proc, getattr(signal, 'SIGKILL', signal.SIGTERM))


def _end_process_group(proc, grace_s=5.0):
    """Stop what a child started with ``start_new_session`` left in its process
    group after it exited, and wait until the group is empty (SIGTERM, then SIGKILL)."""
    if os.name != 'posix':
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return  # the group is empty
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.05)


def _append_slicer_logs(job):
    """Copy the tail of each Slicer worker log of a failed run into the job log.

    ``wm_harden_transform.py`` prints ``Slicer worker logs: <dir>`` (a
    ``wma-harden-*`` directory in ``output_dir``) and keeps it when a run fails."""
    prefix = 'Slicer worker logs: '
    log_dir = next((line[len(prefix):].strip() for line in reversed(job.log_snapshot())
                    if line.startswith(prefix)), None)
    if not log_dir:
        return
    for log in sorted(Path(log_dir).glob('worker_*.log')):
        try:
            lines = log.read_text(errors='replace').splitlines()[-SLICER_LOG_TAIL:]
        except OSError:
            continue
        job.append_log(f'[wma-mcp] tail of {log}:')
        job.extend_log(lines)


def _targets(spec):
    return list(spec.get('targets') or [spec['target']])


def _batch_counts(summary, output_root, summary_path, errors):
    return {
        'output_dir': str(output_root),
        'summary_path': str(summary_path),
        'total_subjects': summary['total_subjects'],
        'succeeded_subjects': summary['succeeded_subjects'],
        'failed_subjects': summary['failed_subjects'],
        'skipped_subjects': summary['skipped_subjects'],
        'total_wall_seconds': summary['total_wall_seconds'],
        'subjects': [{'case_id': rec['case_id'], 'status': rec['status']}
                     for rec in summary['subjects']],
        'errors': dict(errors),
    }


def _batch_result(res):
    """Compact result of a batch job; raise ``BatchSubjectsFailed`` if a subject failed."""
    result = _batch_counts(res.summary, res.output_root, res.summary_path, res.errors)
    if result['failed_subjects']:
        # Mirrors `wma org` batch, which exits 1 when a subject failed.
        raise BatchSubjectsFailed(
            f"{result['failed_subjects']} of {result['total_subjects']} subjects failed; "
            f"see result.errors and {result['summary_path']}", result)
    return result


def _cancelled_batch_result(spec, started):
    """The counts of a cancelled batch, from the ``batch_qc_summary.json`` that
    ``run_batch`` wrote as it stopped; None if this run wrote none (an older file
    is not this job's result)."""
    path = Path(spec['output_root']) / BATCH_SUMMARY
    try:
        if path.stat().st_mtime < started - 1:
            return None
        summary = json.loads(path.read_text(encoding='utf-8'))
        errors = {rec['case_id']: rec['error'] for rec in summary['subjects']
                  if rec.get('status') == 'failed' and 'error' in rec}
        return _batch_counts(summary, spec['output_root'], path, errors)
    except (OSError, ValueError, KeyError, TypeError):
        return None


class LogTee(object):
    """Stream that writes to ``stream`` and copies whole lines to the running job (§5.3)."""

    def __init__(self, stream, manager):
        self._stream = stream
        self._manager = manager
        self._pending = ''
        self._lock = threading.Lock()

    def write(self, text):
        n = self._stream.write(text)
        with self._lock:
            data = self._pending + text
            *lines, self._pending = data.split('\n')
        for line in lines:
            self._manager.append_log(line)
        return len(text) if n is None else n

    def flush(self):
        self._stream.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):  # fileno, encoding, buffer, ...
        return getattr(self._stream, name)
