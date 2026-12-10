#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from joblib import Parallel, delayed, effective_n_jobs
import numpy
import vtk

_repo_root = Path(__file__).resolve().parents[1]
if (_repo_root / 'whitematteranalysis').is_dir():
    _repo_str = str(_repo_root)
    if _repo_str not in sys.path:
        sys.path.insert(0, _repo_str)

import whitematteranalysis as wma
from whitematteranalysis._hemisphere import read_mask_location_from_vtk, split_polydata
from whitematteranalysis._memory import SmallPages


def _build_arg_parser():
    parser = argparse.ArgumentParser(description="Harden transforms with independent Slicer processes.",
                                     epilog="Original script by Fan Zhang, fzhang@bwh.harvard.edu.")
    parser.add_argument('-v', '--version', action='version', version='1.0')
    parser.add_argument('inputDirectory', help='Directory of input VTK/VTP files.')
    parser.add_argument('outputDirectory', help='Directory of transformed results.')
    parser.add_argument('Slicer', nargs='?', default=None,
                        help="Path of 3D Slicer, or 'none'/'auto' for pure-Python hardening.")
    transforms = parser.add_mutually_exclusive_group(required=True)
    transforms.add_argument('-t', dest='transform_file', help='One transform for all input files.')
    transforms.add_argument('-ts', dest='transform_folder', help='Sorted transforms matching sorted input files.')
    parser.add_argument('-i', action='store_true', dest='inverse_transform', help='Invert the transform.')
    parser.add_argument('-j', dest='numberOfJobs', type=int, default=1,
                        help='Number of Slicer workers. A shared transform uses one batch per worker.')
    parser.add_argument('--split-output-directory', default=None,
                        help='Also write hemisphere subsets from each hardened file.')
    parser.add_argument('--pure-python', action='store_true', dest='pure_python',
                        help='Apply ITK affine, BSpline, or Composite (.tfm/.h5) transforms directly in Python (no active vector or normal arrays). Tensor data is rotated with the transform.')
    tensors = parser.add_mutually_exclusive_group()
    tensors.add_argument('--drop-tensors', action='store_true',
                         help='Remove tensor data (active tensors and 9-component arrays) '
                              'before hardening, so the outputs have no tensors. Without it, '
                              'pure Python rotates tensor data and 3D Slicer refuses it '
                              '(Slicer does not rotate tensors).')
    tensors.add_argument('--keep-tensors-unrotated', action='store_true',
                        help='Keep the values of tensor data (active tensors or 9-component '
                             'arrays) as they are: pure Python does not rotate them, and 3D '
                             'Slicer hardens such files (without it, or --drop-tensors, '
                             'Slicer refuses them). '
                             'wma org uses it: it hardens clusters back to subject space, '
                             'where the unrotated tensors are right.')
    parser.add_argument('-no_xvfb', '--no-xvfb', action='store_true', dest='no_xvfb',
                        help='Disable automatic xvfb-run wrapper on headless Linux.')
    parser.add_argument('--profile', action='store_true',
                        help='Keep worker logs and JSON timings after successful processing.')
    parser.add_argument('--input-catalogue',
                        help='Directory listing expected input filenames before preparation.')
    parser.add_argument('--prepare-command', nargs=argparse.REMAINDER,
                        help='Prepare inputs while Slicer starts; place this command last.')
    return parser


def _run_slicer(polydata, transform, inverse, slicer_path, helper, outdir, partition,
                partitions, log, split_output_dir=None, profile_output=None, input_status=None,
                no_xvfb=False, keep_tensors_unrotated=False, drop_tensors=False):
    command = [str(slicer_path), '--no-main-window', '--disable-modules',
               '--python-script', helper,
               str(polydata), str(transform), str(int(inverse)), str(outdir),
               str(partition), str(partitions)]
    if split_output_dir is not None:
        command.extend(['--split-output-directory', str(split_output_dir)])
    if profile_output is not None:
        command.extend(['--profile-output', str(profile_output)])
    if input_status is not None:
        command.extend(['--input-status', str(input_status)])
    if keep_tensors_unrotated:
        command.append('--keep-tensors-unrotated')
    if drop_tensors:
        command.append('--drop-tensors')
    command.extend(['--python-code', 'slicer.app.quit()'])
    use_xvfb = (
        not no_xvfb
        and sys.platform.startswith('linux')
        and not os.environ.get('DISPLAY')
        and os.environ.get('WMA_NO_XVFB', '').strip().lower() not in ('1', 'true', 'yes', 'on')
    )
    if use_xvfb:
        xvfb = shutil.which('xvfb-run')
        if xvfb:
            command = [xvfb, '-a'] + command
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'):
        environment[name] = '1'
    if split_output_dir is not None:
        environment.setdefault('WMA_VTP_COMPRESSION', 'lz4')
    if profile_output is not None:
        environment['WMA_HARDEN_LAUNCH_TIME'] = str(time.monotonic())
    with log.open('w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env=environment)


def _worker_refusal(logs):
    """The helper's refusal (tensor data, an unreadable transform) from a failed worker's log."""
    for log in sorted(Path(logs).glob('worker_*.log')):
        for line in reversed(log.read_text(errors='replace').splitlines()):
            if 'has tensor data' in line or 'Could not load transform file' in line:
                return line.split('RuntimeError: ', 1)[-1].strip()
    return None


def _publish_status(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def _cancel_preparation(signum, frame):
    raise SystemExit(128 + signum)


def _run_prepared(runs, workers, command, status, inputdir, expected):
    previous = signal.signal(signal.SIGTERM, _cancel_preparation)
    released = False
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                futures = [pool.submit(run) for run in runs]
                started = time.perf_counter()
                subprocess.run(command, check=True)
                prepare_seconds = time.perf_counter() - started
                actual = {Path(path).name for path in wma.io.list_vtk_files(str(inputdir))}
                if actual != expected:
                    raise RuntimeError('Prepared input filenames do not match the catalogue.')
                _publish_status(status, 'ready')
                released = True
            finally:
                if not released:
                    _publish_status(status, 'failed')
            for future in futures:
                future.result()
    finally:
        signal.signal(signal.SIGTERM, previous)
    return prepare_seconds


def _split_hardened_polydata(polydata, out_name, split_output_dir):
    found, labels = read_mask_location_from_vtk(polydata)
    # An empty .vtk file has no point arrays at all (the legacy writer drops empty
    # ones): it splits into three empty files.
    if not found and polydata.GetNumberOfLines() > 0:
        raise RuntimeError('HemisphereLocation is missing from transformed file: ' + str(out_name))
    if (labels == 0).sum() > 1:
        raise RuntimeError('Hemisphere labels are incomplete: ' + str(out_name))
    split_polydata(polydata, labels, os.path.basename(str(out_name)), str(split_output_dir))


def _load_pure_python_transforms(transform_paths, inverse, allow_fallback):
    transform_cache = {}
    for tf_path in transform_paths:
        key = str(tf_path)
        if key not in transform_cache:
            tx = wma.transform.read_itk_transform_ras(key, inverse=inverse)
            if tx is None:
                if allow_fallback:
                    return None
                raise RuntimeError(
                    'Pure-Python hardening requires linear, BSpline, or composite ITK '
                    'transforms; unsupported transform: ' + key)
            transform_cache[key] = tx
    return transform_cache


def _is_lps_polydata(polydata):
    """Return True if polydata FieldData SPACE explicitly declares LPS coordinates."""
    if polydata is None:
        return False
    field_data = polydata.GetFieldData()
    if field_data is None:
        return False
    arr = field_data.GetAbstractArray('SPACE')
    if arr is None or not hasattr(arr, 'GetValue') or arr.GetNumberOfValues() == 0:
        return False
    return str(arr.GetValue(0)).strip().upper() == 'LPS'


def _set_ras_space_field(polydata):
    space = vtk.vtkStringArray()
    space.SetName('SPACE')
    space.InsertNextValue('RAS')
    polydata.GetFieldData().AddArray(space)


_MIXED_ARRAYS_MESSAGE = (
    '%s has tensor data (%s) and active vectors or normals. Pure-Python hardening rotates '
    'tensors but does not map vectors or normals, and 3D Slicer maps vectors and normals but '
    'keeps tensors as they are. Pass --drop-tensors to harden it with 3D Slicer without tensors.')
_AUTO_PREFETCH_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB cap for auto-mode pre-scan cache


def _run_pure_python(inputs, transform_paths, transform_cache, outdir, workers,
                     split_output_dir=None, allow_fallback=False, keep_tensors_unrotated=False,
                     drop_tensors=False):
    cached_polydatas = {}
    cached_bytes = 0
    if allow_fallback:
        for pd_path in inputs:
            out_name = outdir / Path(pd_path).name
            if out_name.exists():
                continue
            pd = wma.io.read_polydata(str(pd_path))
            if drop_tensors:
                wma.transform.drop_tensor_data(pd)
            if wma.transform.has_vector_or_normal_arrays(pd):
                # Only 3D Slicer maps vectors and normals, and it keeps tensors as they are.
                if not keep_tensors_unrotated and wma.transform.has_tensor_data(pd):
                    raise RuntimeError(_MIXED_ARRAYS_MESSAGE % (pd_path, ', '.join(
                        wma.transform.tensor_data_arrays(pd))))
                cached_polydatas.clear()
                return False
            # Cap retained polydatas so auto pre-scan never OOMs on large multi-subject/cluster sets.
            pd_bytes = int(pd.GetActualMemorySize()) * 1024
            if cached_bytes + pd_bytes <= _AUTO_PREFETCH_CACHE_BYTES:
                cached_polydatas[str(pd_path)] = pd
                cached_bytes += pd_bytes

    has_nonlinear = any(not isinstance(tx, numpy.ndarray) for tx in transform_cache.values())
    label = 'pure-Python/VTK nonrigid' if has_nonlinear else 'pure-Python affine'
    print('Harden %d files with %s (%d worker(s)).' % (len(inputs), label, workers), flush=True)

    lps_to_ras = numpy.diag([-1.0, -1.0, 1.0, 1.0])
    thread_state = threading.local()

    def _thread_transform(tf_key):
        tx = transform_cache[tf_key]
        if workers <= 1 or isinstance(tx, numpy.ndarray):
            return tx
        per_thread = getattr(thread_state, 'transforms', None)
        if per_thread is None:
            per_thread = {}
            thread_state.transforms = per_thread
        if tf_key not in per_thread:
            per_thread[tf_key] = wma.transform.clone_transform(tx)
        return per_thread[tf_key]

    def _harden_one(item):
        pd_path, tf_path = item
        out_name = outdir / Path(pd_path).name
        if out_name.exists():
            cached_polydatas.pop(str(pd_path), None)
            if split_output_dir is None:
                return
            split_files = [split_output_dir / folder / Path(pd_path).name
                           for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere',
                                          'tracts_commissural')]
            if all(path.is_file() for path in split_files):
                return
            with SmallPages():
                _split_hardened_polydata(wma.io.read_polydata(str(out_name)), out_name, split_output_dir)
            return

        with SmallPages():
            pd = cached_polydatas.pop(str(pd_path), None)
            if pd is None:
                pd = wma.io.read_polydata(str(pd_path))
            if drop_tensors:
                wma.transform.drop_tensor_data(pd)
            if wma.transform.has_vector_or_normal_arrays(pd):
                raise RuntimeError(
                    'Pure-Python hardening cannot transform active vector/normal arrays; '
                    'use 3D Slicer (with SlicerDMRI for fiber bundles): ' + str(pd_path))
            is_lps = _is_lps_polydata(pd)
            if pd.GetNumberOfCells() == 0 and not is_lps:
                with wma.io.atomic_output(out_name) as tmp:
                    if (not drop_tensors and os.path.splitext(str(out_name))[1]
                            == os.path.splitext(str(pd_path))[1]):
                        shutil.copyfile(str(pd_path), tmp)
                    else:
                        wma.io.write_polydata(pd, tmp)
                hardened = pd
            else:
                tx = _thread_transform(str(tf_path))
                if is_lps:
                    tx = wma.transform.compose_ras_transforms([lps_to_ras, tx])
                hardened = wma.transform.apply_transform_to_polydata(pd, tx, points_only=True)
                if not keep_tensors_unrotated and wma.transform.has_tensor_data(pd):
                    try:
                        rotated = wma.transform.reorient_tensor_data(pd, hardened, tx)
                    except ValueError as exc:
                        raise RuntimeError('%s: %s' % (pd_path, exc)) from None
                    print('Rotated tensor data (%s) of %s with the transform (PPD).'
                          % (', '.join(rotated), Path(pd_path).name), flush=True)
                if out_name.suffix.lower() == '.vtp' or is_lps:
                    _set_ras_space_field(hardened)
                with wma.io.atomic_output(out_name) as tmp:
                    wma.io.write_polydata(hardened, tmp)
            if split_output_dir is not None:
                _split_hardened_polydata(hardened, out_name, split_output_dir)

    items = list(zip(inputs, transform_paths))
    if workers <= 1:
        for item in items:
            _harden_one(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_harden_one, items))
    return True


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    inputdir, outdir = map(lambda p: Path(p).resolve(), (args.inputDirectory, args.outputDirectory))
    split_output_dir = (Path(args.split_output_directory).resolve()
                        if args.split_output_directory else None)
    if bool(args.input_catalogue) != bool(args.prepare_command):
        parser.error('--input-catalogue and --prepare-command must be used together.')
    catalogue = Path(args.input_catalogue).resolve() if args.input_catalogue else inputdir
    if not catalogue.is_dir():
        parser.error('Input catalogue does not exist: ' + str(catalogue))
    if not args.prepare_command and not inputdir.is_dir():
        parser.error('Input directory does not exist: ' + str(inputdir))

    slicer_arg = args.Slicer
    slicer_mode_keyword = slicer_arg.lower() if isinstance(slicer_arg, str) else None
    if not args.pure_python and slicer_arg is None:
        parser.error('Slicer executable is required unless --pure-python or Slicer=none/auto is given.')

    pure_python_requested = args.pure_python or slicer_mode_keyword == 'none'
    auto_requested = (not pure_python_requested) and slicer_mode_keyword == 'auto'

    slicer_path = None
    if not pure_python_requested:
        if auto_requested:
            found_slicer = shutil.which('Slicer')
            slicer_path = Path(found_slicer).resolve() if found_slicer else None
        else:
            slicer_path = Path(slicer_arg).resolve()
            if not slicer_path.is_file():
                parser.error('Slicer executable does not exist: ' + str(slicer_path))

    outdir.mkdir(parents=True, exist_ok=True)
    if split_output_dir is not None:
        for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
            (split_output_dir / folder).mkdir(parents=True, exist_ok=True)
    # Each output is written under a hidden temporary name and then renamed, so an
    # existing output is complete and is skipped. A killed run leaves only its
    # temporary files: remove them.
    stale = wma.io.remove_stale_partials(outdir)
    if split_output_dir is not None:
        for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
            stale += wma.io.remove_stale_partials(split_output_dir / folder)
    if stale:
        print('Removed %d partial file(s) of an earlier run.' % len(stale), flush=True)
    inputs = [str(inputdir / Path(path).name) for path in wma.io.list_vtk_files(str(catalogue))]
    if args.prepare_command and not inputs:
        parser.error('The preparation catalogue must contain input VTK/VTP files.')
    workers = min(effective_n_jobs(args.numberOfJobs), max(1, len(inputs)))
    helper = str(Path(__file__).resolve().with_name('harden_transform_with_slicer.py'))
    if args.transform_folder:
        transform_path = Path(args.transform_folder).resolve()
        if not transform_path.is_dir():
            parser.error('Transform directory does not exist: ' + str(transform_path))
        transforms = wma.io.list_transform_files(str(transform_path))
        if len(inputs) != len(transforms):
            parser.error('The input and transform file counts must match.')
        transform_list = transforms
        tasks = [(polydata, transform, 0, 1) for polydata, transform in zip(inputs, transforms)]
    else:
        transform_path = Path(args.transform_file).resolve()
        if not transform_path.is_file():
            parser.error('Transform file does not exist: ' + str(transform_path))
        transform_list = [transform_path] * len(inputs)
        tasks = [(inputdir, transform_path, index, workers) for index in range(workers)] if inputs else []

    if not tasks:
        return

    marker = outdir / 'transform_complete.log'
    if marker.exists():
        marker.unlink()

    prepare_already_ran = False
    prepare_seconds = None
    expected = {Path(path).name for path in inputs}

    if args.drop_tensors:
        print('Tensor data (active tensors and 9-component arrays) is left out of the '
              'outputs (--drop-tensors).', flush=True)
    if pure_python_requested or auto_requested:
        transform_cache = _load_pure_python_transforms(
            transform_list, args.inverse_transform, allow_fallback=auto_requested)
        if transform_cache is not None:
            if args.prepare_command:
                prep_started = time.perf_counter()
                subprocess.run(args.prepare_command, check=True)
                prepare_seconds = time.perf_counter() - prep_started
                prepare_already_ran = True
                actual = {Path(path).name for path in wma.io.list_vtk_files(str(inputdir))}
                if actual != expected:
                    raise RuntimeError('Prepared input filenames do not match the catalogue.')
            if _run_pure_python(inputs, transform_list, transform_cache, outdir,
                                workers, split_output_dir, allow_fallback=auto_requested,
                                keep_tensors_unrotated=args.keep_tensors_unrotated,
                                drop_tensors=args.drop_tensors):
                actual = {Path(path).name for path in wma.io.list_vtk_files(str(outdir))}
                if not expected.issubset(actual):
                    raise RuntimeError('Transformed files are missing in ' + str(outdir))
                if split_output_dir is not None:
                    for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
                        split_files = {Path(path).name for path in wma.io.list_vtk_files(str(split_output_dir / folder))}
                        if not expected.issubset(split_files):
                            raise RuntimeError('Hemisphere outputs are missing from %s' % folder)
                marker.write_text('Transforms completed for %d files.\n' % len(inputs))
                print('Transforms completed for %d files.' % len(inputs), flush=True)
                return
        if slicer_path is None or not slicer_path.is_file():
            raise RuntimeError('Slicer executable is required for transforms that pure Python '
                               'cannot read, or inputs with active vector/normal arrays.')

    for tf_path in dict.fromkeys(str(path) for path in transform_list):
        problem = wma.transform.slicer_transform_problem(tf_path)
        if problem is not None:
            raise RuntimeError('3D Slicer cannot read %s: %s. Pure-Python hardening '
                               '(--pure-python) reads this form.' % (tf_path, problem))
    print('Harden %d files with %d Slicer worker(s).' % (len(inputs), workers), flush=True)
    logs = Path(tempfile.mkdtemp(prefix='wma-harden-', dir=str(outdir)))
    print('Slicer worker logs: ' + str(logs), flush=True)
    run_prepare_via_gate = bool(args.prepare_command and not prepare_already_ran)
    status = logs / 'input.status' if run_prepare_via_gate else None
    xvfb_kw = {'no_xvfb': True} if args.no_xvfb else {}
    if args.keep_tensors_unrotated:
        xvfb_kw['keep_tensors_unrotated'] = True
    if args.drop_tensors:
        xvfb_kw['drop_tensors'] = True
    runs = [partial(_run_slicer, polydata, transform, args.inverse_transform, slicer_path, helper,
            outdir, index, count, logs/('worker_%04d.log' % task), split_output_dir,
            logs/('worker_%04d.json' % task) if args.profile else None, status, **xvfb_kw)
        for task, (polydata, transform, index, count) in enumerate(tasks)]
    started = time.perf_counter()
    try:
        if run_prepare_via_gate:
            prepare_seconds = _run_prepared(runs, workers, args.prepare_command, status, inputdir, expected)
        else:
            Parallel(n_jobs=workers, prefer='threads')(delayed(run)() for run in runs)
    except subprocess.CalledProcessError:
        refused = _worker_refusal(logs)
        if refused is None:
            raise
        raise RuntimeError(refused) from None
    if run_prepare_via_gate:
        if args.profile:
            (logs / 'preparation.json').write_text(json.dumps({
                'prepare_s': prepare_seconds, 'combined_s': time.perf_counter() - started,
                'command': args.prepare_command}, indent=2) + '\n')
    else:
        if args.profile and prepare_already_ran:
            (logs / 'preparation.json').write_text(json.dumps({
                'prepare_s': prepare_seconds,
                'combined_s': prepare_seconds + (time.perf_counter() - started),
                'command': args.prepare_command}, indent=2) + '\n')
    actual = {Path(path).name for path in wma.io.list_vtk_files(str(outdir))}
    if not expected.issubset(actual):
        raise RuntimeError('Transformed files are missing; inspect Slicer logs: ' + str(logs))
    if split_output_dir is not None:
        for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
            split_files = {Path(path).name for path in wma.io.list_vtk_files(str(split_output_dir / folder))}
            if not expected.issubset(split_files):
                raise RuntimeError('Hemisphere outputs are missing from %s; inspect Slicer logs: %s'
                                   % (folder, logs))
    if not args.profile:
        shutil.rmtree(logs)
    marker.write_text('Transforms completed for %d files.\n' % len(inputs))
    print('Transforms completed for %d files.' % len(inputs), flush=True)


if __name__ == '__main__':
    main()
