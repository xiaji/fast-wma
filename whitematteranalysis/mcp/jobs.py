"""Serial job queue and pipeline cache for the MCP server (no ``mcp`` SDK, no ``torch``).

One worker thread runs parcellation jobs in FIFO order, an output-target table
rejects two live jobs for the same ``<output_dir>/<case_id>``, a queued job can
be cancelled, an LRU cache keeps ``ORGParcellationPipeline`` instances (and can
be cleared to free GPU memory), a stdout tee feeds each job's log, and stale
``.staging_<case_id>_<pid>`` directories of dead processes are removed before a
job starts.
"""

import collections
import datetime
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
import uuid

from .core import TRACTOGRAPHY_SUFFIXES

ATLAS_FAMILIES = ('auto', 'org', 'east-west', 'naba')
REG_MODES = ('rig', 'nonrig')
JOB_STATUSES = ('queued', 'running', 'succeeded', 'failed', 'cancelled')
WAIT_TIMEOUT_MAX_S = 600.0
TAIL_LOG_MAX = 200
LIST_JOBS_MAX = 100
LOG_LINES_KEPT = 500
NONRIG_ENV = 'WMA_NONRIGID_ANALYTIC_GRAD'
PREPARE_STAGE = 'prepare'  # stale staging cleanup, pipeline build and atlas load


def job_stages():
    """All stages of a job in order: ``prepare`` plus the pipeline's own stages."""
    from ..pipelines.org import PIPELINE_STAGES  # lazy: keeps this module light
    return (PREPARE_STAGE,) + tuple(PIPELINE_STAGES)
_GPU_DEVICES_RE = re.compile(r'^\d+(,\d+)*$')

# Request fields that change how ORGParcellationPipeline is built (§5.2).
# Together with the resolved atlas directory and family they form the cache key.
PIPELINE_FIELDS = ('reg_mode', 'fiber_length', 'fiber_length_max', 'jobs',
                   'keep_intermediates', 'outlier_std', 'outlier_sigma',
                   'gpu', 'gpu_float32', 'gpu_devices', 'verbose')


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def _check_positive(name, value):
    value = float(value)
    if not value > 0 or value != value or value == float('inf'):
        raise ValueError(f'{name} must be a positive finite number, got {value!r}')
    return value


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
    from ..atlases import resolve_atlas
    from ..pipelines.org import _validate_case_id  # the SDK's own case_id rule

    input_path = policy.resolve(input_file, 'input_file')
    if input_path.suffix.lower() not in TRACTOGRAPHY_SUFFIXES:
        raise ValueError(f'input_file must be .vtp or .vtk, got {input_path.name}')
    if not input_path.is_file():
        raise FileNotFoundError(f'Input tractography file does not exist: {input_path}')
    output_root = policy.resolve(output_dir, 'output_dir')
    if output_root.exists() and not output_root.is_dir():
        raise NotADirectoryError(f'output_dir is not a directory: {output_root}')
    atlas_root = policy.resolve(atlas_dir, 'atlas_dir')
    if not atlas_root.is_dir():
        raise NotADirectoryError(f'atlas_dir is not a directory: {atlas_root}')
    transform_path = None
    if transform is not None:
        transform_path = policy.resolve(transform, 'transform')
        if not transform_path.exists():
            raise FileNotFoundError(f'Initial transform does not exist: {transform_path}')

    if atlas_family not in ATLAS_FAMILIES:
        raise ValueError(f'atlas_family must be one of {ATLAS_FAMILIES}, got {atlas_family!r}')
    if reg_mode not in REG_MODES:
        raise ValueError(f'reg_mode must be one of {REG_MODES}, got {reg_mode!r}')
    fiber_length = _check_positive('fiber_length', fiber_length)
    fiber_length_max = _check_positive('fiber_length_max', fiber_length_max)
    if fiber_length_max <= fiber_length:
        raise ValueError('fiber_length_max must be larger than fiber_length')
    jobs = int(jobs)
    cpu_max = os.cpu_count() or 1
    if not 1 <= jobs <= cpu_max:
        raise ValueError(f'jobs must be between 1 and {cpu_max}, got {jobs}')
    keep_intermediates = int(keep_intermediates)
    if keep_intermediates not in (0, 1, 2):
        raise ValueError(f'keep_intermediates must be 0, 1 or 2, got {keep_intermediates}')
    outlier_std = _check_positive('outlier_std', outlier_std)
    outlier_sigma = _check_positive('outlier_sigma', outlier_sigma)
    if gpu_devices is not None:
        gpu_devices = str(gpu_devices).replace(' ', '')
        if not _GPU_DEVICES_RE.match(gpu_devices):
            raise ValueError(f'gpu_devices must look like "0" or "0,1", got {gpu_devices!r}')

    cid = case_id if case_id is not None else os.path.splitext(input_path.name)[0]
    cid = _validate_case_id(str(cid), output_root)
    target = output_root / cid
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f'Output directory already exists and is non-empty: {target}')

    # The resolved atlas location and family form the cache key, so two spellings
    # of one atlas (relative path, symlink) share one pipeline (§5.2).
    resolved = resolve_atlas(atlas_root, family=atlas_family)
    return {
        'input_file': str(input_path),
        'output_root': str(output_root),
        'target': str(target),
        'case_id': cid,
        'atlas_dir': str(Path(resolved.base_dir).resolve()),
        'atlas_family': resolved.family,
        'transform': str(transform_path) if transform_path is not None else None,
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


def pipeline_key(spec):
    return (spec['atlas_dir'], spec['atlas_family']) + tuple(spec[f] for f in PIPELINE_FIELDS)


def _default_pipeline_factory(**kwargs):
    from ..pipelines.org import ORGParcellationPipeline
    return ORGParcellationPipeline(**kwargs)


def _is_fatal(exc):
    """True if a pipeline that raised ``exc`` should not be reused (§5.2)."""
    if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
        return True  # SystemExit, KeyboardInterrupt, ...
    return type(exc).__name__ == 'OutOfMemoryError' or 'out of memory' in str(exc).lower()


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
            return pipe.run(spec['input_file'], spec['output_root'], case_id=spec['case_id'],
                            transform=spec['transform'], progress=progress)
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
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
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
        self.status = 'queued'
        self.created_at = _now()
        self.started_at = None
        self.finished_at = None
        self._t_start = None
        self._t_end = None
        self.log = collections.deque(maxlen=LOG_LINES_KEPT)
        self.result = None
        self.error = None
        self.done = threading.Event()
        self.stage = None
        # [{'stage', 'started_at', 'seconds'}]; 'seconds' is None while the stage runs.
        self.stage_history = []
        self._stage_t = None

    @property
    def elapsed_seconds(self):
        if self._t_start is None:
            return None
        end = self._t_end if self._t_end is not None else time.monotonic()
        return round(end - self._t_start, 2)


class JobManager(object):
    """Single-worker FIFO job queue with an output-target table (§5.1)."""

    def __init__(self, pipeline_factory=None, max_cached_pipelines=1, max_jobs=100,
                 staging_cleanup=True, slicer=None, no_xvfb=False, gpu_strict=None):
        if int(max_jobs) < 1:
            raise ValueError('max_jobs must be >= 1')
        self.max_jobs = int(max_jobs)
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
        self._ensure_worker()

    # ----- public API -------------------------------------------------
    @property
    def current_job(self):
        return self._current

    @property
    def max_cached_pipelines(self):
        return self._cache.capacity

    def submit(self, spec):
        """Queue a spec from ``prepare_request``; return the Tool 5 summary."""
        with self._lock:
            if self._closed:
                raise RuntimeError('The job manager is shut down')
            self._ensure_worker()
            owner = self._targets.get(spec['target'])
            if owner is not None:
                raise FileExistsError(
                    f"Output target {spec['target']} is already used by job {owner} "
                    f"({self._jobs[owner].status})")
            self._seq += 1
            job = Job(dict(spec), self._seq)
            self._jobs[job.job_id] = job
            self._targets[spec['target']] = job.job_id
            self._evict_finished()
            self._queue.put(job)
            return {
                'job_id': job.job_id,
                'status': job.status,
                'case_id': spec['case_id'],
                'input_file': spec['input_file'],
                'output_dir': spec['target'],
                'reg_mode': spec['reg_mode'],
                'submitted_at': job.created_at,
            }

    def is_done(self, job_id):
        return self._get(job_id).done.is_set()

    def stage_names(self, job_id):
        """Names of the stages the job has entered, in order (for progress replay)."""
        with self._lock:
            return [entry['stage'] for entry in self._get(job_id).stage_history]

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
            out['log_tail'] = list(job.log)[-tail:] if tail else []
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
        """Cancel a queued job. A running or finished job is left as it is."""
        with self._lock:
            self._ensure_worker()
            job = self._get(job_id)
            previous = job.status
            if previous == 'queued':
                job.log.append('[wma-mcp] cancelled while queued')
                self._finish(job, status='cancelled')
                message = 'The queued job was cancelled; its output target is free again.'
            elif previous == 'running':
                message = ('The job is running and cannot be cancelled; only queued jobs '
                           'can. It runs to the end, or until the server stops.')
            else:
                message = f'The job already ended ({previous}).'
            return {
                'job_id': job.job_id,
                'cancelled': previous == 'queued',
                'previous_status': previous,
                'status': job.status,
                'message': message,
            }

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
            job.log.append(text)

    def shutdown(self, timeout=None):
        """Stop the worker, fail queued jobs and close cached pipelines (§5.5)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for job in self._jobs.values():
                if job.status == 'queued':
                    self._finish(job, error={'type': 'RuntimeError',
                                             'message': 'The MCP server shut down before the job ran'})
            self._queue.put(None)
        # The running job's staging directory is left alone: deleting it here
        # races the worker's os.replace() into <output_dir>/<case_id> and can
        # strip files from a just-published subject. A failed run removes its
        # own staging; a killed one is removed by cleanup_stale_staging later.
        if self._worker is not None and timeout:
            self._worker.join(timeout)
        self._cache.close_all()

    # ----- internals --------------------------------------------------
    def _get(self, job_id):
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f'Unknown job_id {job_id!r} (jobs are kept in memory only)')
        return job

    def _queue_position(self, job):
        if job.status != 'queued':
            return None
        return 1 + sum(1 for j in self._jobs.values() if j.status == 'queued' and j.seq < job.seq)

    def _summary(self, job):
        stages = job_stages()
        return {
            'job_id': job.job_id,
            'status': job.status,
            'case_id': job.spec['case_id'],
            'reg_mode': job.spec['reg_mode'],
            'queue_position': self._queue_position(job),
            # Running: the current stage. Ended: the last stage entered (where a
            # failed job stopped). Queued or cancelled: None.
            'stage': job.stage,
            'stage_index': stages.index(job.stage) + 1 if job.stage in stages else None,
            'stage_count': len(stages),
            'created_at': job.created_at,
            'started_at': job.started_at,
            'finished_at': job.finished_at,
            'elapsed_seconds': job.elapsed_seconds,
            'output_dir': job.spec['target'],
        }

    @staticmethod
    def _result_view(result, include_tracts):
        if result is None:
            return None
        out = dict(result)
        qc = dict(out.get('qc_summary') or {})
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

    def _set_stage(self, job, stage):
        """Record that ``job`` entered ``stage`` (called on the worker thread)."""
        with self._lock:
            if job.done.is_set() or job.stage == stage:
                return
            now = time.monotonic()
            self._close_stage(job, now)
            job.stage = stage
            job._stage_t = now
            job.stage_history.append({'stage': stage, 'started_at': _now(), 'seconds': None})
            stages = job_stages()
            pos = f'{stages.index(stage) + 1}/{len(stages)}' if stage in stages else '?'
            job.log.append(f'[wma-mcp] stage {pos}: {stage}')

    @staticmethod
    def _close_stage(job, now):
        if job.stage_history and job.stage_history[-1]['seconds'] is None:
            job.stage_history[-1]['seconds'] = round(now - job._stage_t, 3)

    def _finish(self, job, result=None, error=None, status=None):
        self._close_stage(job, time.monotonic())
        job.result = result
        job.error = error
        job.status = status or ('failed' if error else 'succeeded')
        job.finished_at = _now()
        if job._t_start is not None:
            job._t_end = time.monotonic()
        if self._targets.get(job.spec['target']) == job.job_id:
            del self._targets[job.spec['target']]
        job.done.set()

    def _ensure_worker(self):
        """Restart the worker if it died; its running job is marked failed (§5.1)."""
        if self._closed or (self._worker is not None and self._worker.is_alive()):
            return
        for job in list(self._jobs.values()):
            if job.status == 'running' and not job.done.is_set():
                self._finish(job, error={'type': 'RuntimeError',
                                         'message': 'The job worker thread died'})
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
            result = error = None
            try:
                result = self._execute(job)
            except BaseException as exc:  # SystemExit from legacy exit() must not kill the worker
                error = {'type': type(exc).__name__, 'message': str(exc)}
            finally:
                with self._lock:
                    self._finish(job, result=result, error=error)
                    self._current = None

    def _execute(self, job):
        spec = job.spec
        self._set_stage(job, PREPARE_STAGE)
        if self.staging_cleanup:
            for path in cleanup_stale_staging(spec['output_root'], spec['case_id']):
                job.log.append(f'[wma-mcp] removed stale staging directory {path}')
        old_env = os.environ.get(NONRIG_ENV)
        override = spec.get('nonrigid_analytic_grad')
        if override is not None:
            os.environ[NONRIG_ENV] = '1' if override else '0'
        try:
            res = self._cache.run(spec, progress=lambda stage: self._set_stage(job, stage))
        finally:
            if override is not None:
                if old_env is None:
                    os.environ.pop(NONRIG_ENV, None)
                else:
                    os.environ[NONRIG_ENV] = old_env
        output_dir = Path(res.output_dir)
        return {
            'output_dir': str(output_dir),
            'tracts_dir': str(res.tracts_dir),
            'qc_summary_path': str(output_dir / 'qc_summary.json'),
            'qc_summary': dict(res.qc_summary),
        }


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
