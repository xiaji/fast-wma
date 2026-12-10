# -*- coding: utf-8 -*-
"""Single-process in-memory ORG / multi-atlas parcellation pipeline and Python SDK."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, replace as _dc_replace
import gc
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypedDict,
    Union,
)

import numpy
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import whitematteranalysis as wma
from ..atlases import ATLAS_SPECS
from ..gpu.atlas_cache import load_reference
from .._hemisphere import (
    assess_polydata,
    load_location_policy,
    read_mask_location_from_vtk,
    split_polydata_subsets,
)
from .._memory import SmallPages


# Default ORG tract lists; the atlas-family definitions live in whitematteranalysis.atlases.
AtlasFamily = Literal['auto', 'org', 'east-west', 'naba']
RegMode = Literal['rig', 'nonrig']
KeepIntermediates = Literal[0, 1, 2]
PathLikeStr = Union[str, os.PathLike]


class TractStats(TypedDict):
    """Per-tract fiber and point counts recorded in ``qc_summary.json``."""

    fibers: int
    points: int


class QCSummary(TypedDict, total=False):
    """Schema of ``<output>/<case_id>/qc_summary.json``.

    ``total=False`` because outputs written by older versions may lack keys.
    """

    case_id: str
    input_file: str
    atlas_dir: str
    atlas_family: str
    reg_mode: str
    fiber_length_mm: float
    fiber_length_max_mm: float
    hardening_backend: str
    has_tensor_arrays: bool
    gpu_used: bool
    gpu_float32: bool
    input_fibers: int
    registered_fibers: int
    filtered_fibers: int
    excluded_short_fibers: int
    total_clusters: int
    nonempty_clusters: int
    outlier_removed_fibers: int
    retained_clustered_fibers: int
    anatomical_tracts_expected: int
    anatomical_tracts_written: int
    tracts: Dict[str, TractStats]
    stage_timings_s: Dict[str, float]


class BatchSubjectRecord(TypedDict, total=False):
    """Per-subject record inside ``batch_qc_summary.json``."""

    index: int
    case_id: str
    input_file: str
    output_dir: str
    status: Literal['ok', 'failed', 'skipped', 'interrupted']
    total_seconds: float
    retained_clustered_fibers: Optional[int]  # None for a skipped subject with an old qc_summary
    stage_timings_s: Dict[str, float]
    error: str


class BatchQCSummary(TypedDict, total=False):
    """Schema of ``<output>/batch_qc_summary.json``."""

    atlas_dir: str
    atlas_family: str
    reg_mode: str
    total_subjects: int
    succeeded_subjects: int
    failed_subjects: int
    skipped_subjects: int
    total_wall_seconds: float
    subjects: List[BatchSubjectRecord]


HEMISPHERIC_TRACTS = ATLAS_SPECS['org'].hemispheric_tracts
COMMISSURAL_TRACTS = ATLAS_SPECS['org'].commissural_tracts

_PRESETS = {
    'rigid_affine_fast': {
        'sigma': [30, 30, 10, 7.5, 5],
        'iterations': [2, 2, 2, 2, 2],
        'maxfun': [45, 45, 60, 75, 90],
        'mean_brain_size': [1000, 1000, 3000, 4000, 5000],
        'subject_brain_size': [250, 250, 1500, 1750, 2000],
        'initial_step': [10, 10, 5, 5, 5],
        'final_step': [5, 5, 2, 2, 2],
        'points_per_fiber': 10,
        'rigid_scale': [1, 1, 1, 0, 0],
    },
    'affine': {
        'sigma': [20, 10, 10, 5, 5],
        'iterations': [3, 3, 3, 3, 3],
        'maxfun': [50, 80, 80, 80, 100],
        'mean_brain_size': [2000, 3000, 3000, 3500, 4000],
        'subject_brain_size': [1000, 1500, 1500, 1500, 1500],
        'initial_step': [10, 8, 5, 3, 2],
        'final_step': [2, 2, 1, 1, 1],
        'points_per_fiber': 10,
    },
    'nonrigid': {
        'grid_resolution': [4, 5, 6, 7, 8],
        'initial_step': [5, 4, 3, 2, 1.5],
        'final_step': [3, 3, 2, 1, 1],
        'sigma': [5, 3, 2, 2, 2],
        'iterations': [10, 10, 8, 5, 2],
        'mean_brain_size': [1000, 1000, 1000, 1000, 1000],
        'subject_brain_size': [500, 500, 500, 500, 500],
        'maxfun': [205, 390, 670, 1049, 1556],
        'points_per_fiber': 3,
    },
}


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Apply the ORG white matter atlas in a single in-memory Python process.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '-i', '--input', default=None,
        help='Input tractography (.vtk or .vtp) in RAS coordinates, or a directory of files for batch mode.')
    input_group.add_argument(
        '--input-dir', default=None,
        help='Directory of input tractography files (.vtk or .vtp) for single-process batch mode.')
    input_group.add_argument(
        '--input-list', default=None,
        help='Text manifest listing input tractography paths (one per line, ignoring # comments).')
    parser.add_argument('-o', '--output', required=True,
                        help='Output root directory; subject outputs are published under <output>/<caseID>.')
    parser.add_argument('-a', '--atlas', required=True,
                        help='Atlas root directory (ORG, East-West, NABA, or parent atlas folder).')
    parser.add_argument('--atlas-family', choices=('auto', 'org', 'east-west', 'naba'), default='auto',
                        help='Atlas family layout: auto (default), org, east-west, or naba.')
    parser.add_argument('-s', '--slicer', default=None,
                        help='Path to 3D Slicer executable (optional for tensor-free rigid mode).')
    parser.add_argument('-r', '--reg-mode', choices=('rig', 'nonrig'), default='rig',
                        help='Registration mode: rig (rigid+affine, default) or nonrig (affine+nonrigid).')
    parser.add_argument('-l', '--fiber-length', type=float, default=40.0,
                        help='Minimum fiber length in mm (default: 40).')
    parser.add_argument('--fiber-length-max', type=float, default=260.0,
                        help='Maximum fiber length in mm for registration sampling (default: 260).')
    parser.add_argument('-t', '--transform', default=None,
                        help='Optional initial ITK .tfm transform (or directory of per-subject .tfm files) into adult atlas size.')
    parser.add_argument('-j', '--jobs', type=int, default=1,
                        help='Number of CPU/IO worker threads (default: 1).')
    parser.add_argument('--keep-intermediates', type=int, choices=(0, 1, 2), default=0,
                        help='0: AnatomicalTracts + qc_summary only (default); '
                             '1: also keep SeparatedClusters and transforms; 2: keep all stages.')
    parser.add_argument('--no-atomic-publish', action='store_true', default=False,
                        help='Write directly to <output>/<caseID> instead of staging and atomic rename.')
    parser.add_argument('--continue-on-error', action='store_true', default=False,
                        help='In batch mode, continue processing remaining subjects if one subject fails.')
    parser.add_argument('--skip-existing', action='store_true', default=False,
                        help='In batch mode, skip subjects whose <output>/<caseID> is already complete '
                             '(qc_summary.json and anatomical_tracts_complete.log present). Fails if that '
                             'output was made with a different atlas family or registration mode.')
    parser.add_argument('-no_xvfb', '--no-xvfb', action='store_true', dest='no_xvfb',
                        help='Disable automatic xvfb-run wrapper when calling Slicer.')
    parser.add_argument('--outlier-std', type=float, default=2.0,
                        help='Outlier standard deviation threshold (default: 2.0).')
    parser.add_argument('--outlier-sigma', type=float, default=20.0,
                        help='Local sigma in mm for cluster outlier removal (default: 20.0).')
    parser.add_argument('--nonrigid-analytic-grad', dest='nonrigid_analytic_grad',
                        action='store_true', default=None,
                        help='Use analytic gradient with precomputed sparse B-spline backward in '
                             'nonrig registration (20x-100x faster and reaches lower registration '
                             'objective, though borderline fiber cluster assignments may differ '
                             'from legacy finite differences; default: off or WMA_NONRIGID_ANALYTIC_GRAD).')
    parser.add_argument('--no-nonrigid-analytic-grad', dest='nonrigid_analytic_grad',
                        action='store_false',
                        help='Force legacy finite-difference gradient in nonrig registration even '
                             'when WMA_NONRIGID_ANALYTIC_GRAD=1 is set.')
    parser.add_argument('--verbose', action='store_true', default=False,
                        help='Print detailed per-cluster diagnostics.')
    wma.gpu.add_gpu_arguments(parser)
    return parser


def _effective_workers(requested):
    if requested is None or requested == 0:
        return 1
    if requested < 0:
        return max(1, (os.cpu_count() or 1) + 1 + requested)
    return max(1, int(requested))


def _matrix_from_vtk_transform(vtk_tx):
    m = vtk_tx.GetMatrix()
    return numpy.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)], dtype=numpy.float64)


def _add_ras_space_field(polydata):
    space = vtk.vtkStringArray()
    space.SetName('SPACE')
    space.InsertNextValue('RAS')
    polydata.GetFieldData().AddArray(space)


def _roundtrip_harden_enabled():
    return os.environ.get('WMA_ORG_ROUNDTRIP_HARDEN', '0').strip().lower() in (
        '1', 'true', 'yes', 'on')


def _async_batch_enabled():
    return os.environ.get('WMA_ORG_ASYNC_BATCH', '1').strip().lower() not in (
        '0', 'false', 'no', 'off')


def _is_lps_polydata(polydata):
    if polydata is None or polydata.GetFieldData() is None:
        return False
    arr = polydata.GetFieldData().GetAbstractArray('SPACE')
    if arr is None or arr.GetNumberOfValues() < 1:
        return False
    return str(arr.GetValue(0)).strip().upper() == 'LPS'


def _convert_lps_polydata_to_ras(polydata):
    """Convert an LPS-tagged polydata (points, vectors/normals, 9-comp tensors) to RAS."""
    out = vtk.vtkPolyData()
    in_pts = polydata.GetPoints()
    if in_pts is not None and in_pts.GetNumberOfPoints() > 0:
        pts_arr = vtk_to_numpy(in_pts.GetData()).copy()
        pts_arr[:, 0] *= -1
        pts_arr[:, 1] *= -1
        new_pts = vtk.vtkPoints()
        new_pts.SetData(numpy_to_vtk(pts_arr, deep=True, array_type=in_pts.GetDataType()))
        out.SetPoints(new_pts)
    elif in_pts is not None:
        new_pts = vtk.vtkPoints()
        new_pts.SetDataType(in_pts.GetDataType())
        out.SetPoints(new_pts)
    out.SetLines(polydata.GetLines())

    for src_data, dst_data in (
        (polydata.GetPointData(), out.GetPointData()),
        (polydata.GetCellData(), out.GetCellData()),
    ):
        if src_data is None:
            continue
        vec_arr = src_data.GetVectors()
        norm_arr = src_data.GetNormals()
        ten_arr = src_data.GetTensors()
        scal_arr = src_data.GetScalars()
        for idx in range(src_data.GetNumberOfArrays()):
            abs_arr = src_data.GetAbstractArray(idx)
            if abs_arr is None:
                continue
            if isinstance(abs_arr, vtk.vtkDataArray):
                n_comp = abs_arr.GetNumberOfComponents()
                if abs_arr is ten_arr or n_comp == 9:
                    vals = vtk_to_numpy(abs_arr).reshape(-1, 9).copy()
                    # Exact conjugation C @ T @ C with C = diag(-1, -1, 1)
                    vals[:, [2, 5, 6, 7]] *= -1
                    mapped = numpy_to_vtk(vals, deep=True, array_type=abs_arr.GetDataType())
                    mapped.SetName(abs_arr.GetName())
                    dst_data.AddArray(mapped)
                    if abs_arr is ten_arr:
                        dst_data.SetTensors(mapped)
                    continue
                if (abs_arr is vec_arr or abs_arr is norm_arr) and n_comp == 3:
                    vals = vtk_to_numpy(abs_arr).reshape(-1, 3).copy()
                    vals[:, :2] *= -1
                    mapped = numpy_to_vtk(vals, deep=True, array_type=abs_arr.GetDataType())
                    mapped.SetName(abs_arr.GetName())
                    dst_data.AddArray(mapped)
                    if abs_arr is vec_arr:
                        dst_data.SetVectors(mapped)
                    if abs_arr is norm_arr:
                        dst_data.SetNormals(mapped)
                    continue
            dst_data.AddArray(abs_arr)
        if scal_arr is not None and scal_arr.GetName() and dst_data.GetArray(scal_arr.GetName()) is not None:
            dst_data.SetScalars(dst_data.GetArray(scal_arr.GetName()))

    src_fd = polydata.GetFieldData()
    dst_fd = out.GetFieldData()
    if src_fd is not None:
        for idx in range(src_fd.GetNumberOfArrays()):
            farr = src_fd.GetAbstractArray(idx)
            if farr is not None and farr.GetName() != 'SPACE':
                dst_fd.AddArray(farr)
    _add_ras_space_field(out)
    return out


def _strip_to_registration_geometry(polydata):
    """Return a lightweight polydata sharing Points/Lines without heavy tensor/attribute payloads."""
    geom = vtk.vtkPolyData()
    geom.SetPoints(polydata.GetPoints())
    geom.SetLines(polydata.GetLines())
    src_pd = polydata.GetPointData()
    if src_pd is not None:
        for idx in range(src_pd.GetNumberOfArrays()):
            arr = src_pd.GetArray(idx)
            if arr is not None and arr.GetName() in ('HemisphereLocation', 'HemisphereLocataion'):
                geom.GetPointData().AddArray(arr)
    return geom


def _run_registration_stage(subject_pd, atlas_pd, subject_id, atlas_id, preset_name,
                            fiber_length, fiber_length_max, reg_outdir, save_iter_tfms,
                            nonrigid_analytic_grad=None):
    preset = _PRESETS[preset_name]
    register = wma.congeal_to_atlas.SubjectToAtlasRegistration()
    register.output_directory = str(reg_outdir)
    register.input_polydata_filename = subject_id
    register.fiber_length = fiber_length
    register.fiber_length_max = fiber_length_max
    register.save_iteration_transforms = save_iter_tfms
    if preset_name == 'nonrigid':
        register.mode = "Nonrigid"
        register.nonrigid_analytic_grad = nonrigid_analytic_grad
    register.set_subject(subject_pd, subject_id)
    register.set_atlas(atlas_pd, atlas_id)
    register.points_per_fiber = preset['points_per_fiber']

    rigid_scale = preset.get('rigid_scale')
    for scale_idx in range(len(preset['sigma'])):
        register.sigma = preset['sigma'][scale_idx]
        register.initial_step = preset['initial_step'][scale_idx]
        register.final_step = preset['final_step'][scale_idx]
        register.maxfun = preset['maxfun'][scale_idx]
        register.mean_brain_size = preset['mean_brain_size'][scale_idx]
        register.subject_brain_size = preset['subject_brain_size'][scale_idx]
        if preset_name == 'nonrigid':
            register.nonrigid_grid_resolution = preset['grid_resolution'][scale_idx]
            register.update_nonrigid_grid()
        if rigid_scale is not None:
            register.mode = "Rigid" if rigid_scale[scale_idx] else "Affine"
        for _ in range(preset['iterations'][scale_idx]):
            register.iterate()

    return register.transform


def _parse_mrml_clusters(mrml_path, valid_cluster_names):
    members = []
    text = Path(mrml_path).read_text(encoding='utf-8', errors='replace')
    for line in text.splitlines():
        for match in re.findall(r'cluster_\d+\.vtp', line):
            if match not in valid_cluster_names:
                raise RuntimeError(f"MRML {mrml_path} references missing cluster {match}")
            members.append(match)
    return members


def _collect_tract_tasks(fc_atlas_dir, atlas_cluster_names, location_data,
                         hemispheric_tracts=None, commissural_tracts=None):
    valid_names = set(atlas_cluster_names)
    hemi_defs = hemispheric_tracts if hemispheric_tracts is not None else HEMISPHERIC_TRACTS
    comm_defs = commissural_tracts if commissural_tracts is not None else COMMISSURAL_TRACTS
    standard_hemi = [(t, fc_atlas_dir / f"{t}.mrml") for t in hemi_defs]
    standard_comm = [(t, fc_atlas_dir / f"{t}.mrml") for t in comm_defs]
    all_standard_present = all(p.is_file() for _, p in standard_hemi + standard_comm)
    if len(atlas_cluster_names) >= 800 and not all_standard_present:
        missing = [str(p) for _, p in standard_hemi + standard_comm if not p.is_file()]
        raise FileNotFoundError(f"Missing atlas MRML files: {missing[:5]}")

    tasks = []
    seen_mrml = set()
    for tract, mrml_path in standard_hemi:
        if not mrml_path.is_file():
            continue
        seen_mrml.add(mrml_path.name)
        members = _parse_mrml_clusters(mrml_path, valid_names)
        tasks.append((f"{tract}_left.vtp", 'tracts_left_hemisphere', members))
        tasks.append((f"{tract}_right.vtp", 'tracts_right_hemisphere', members))

    for tract, mrml_path in standard_comm:
        if not mrml_path.is_file():
            continue
        seen_mrml.add(mrml_path.name)
        members = _parse_mrml_clusters(mrml_path, valid_names)
        tasks.append((f"{tract}.vtp", 'tracts_commissural', members))

    # Support custom T_*.mrml definitions in synthetic or custom atlases
    for mrml_path in sorted(fc_atlas_dir.glob('T_*.mrml')):
        if mrml_path.name in seen_mrml:
            continue
        tract = mrml_path.stem
        members = _parse_mrml_clusters(mrml_path, valid_names)
        is_comm = False
        if members:
            idx_map = {name: i for i, name in enumerate(atlas_cluster_names)}
            labels = [location_data[idx_map[m]][1] for m in members if m in idx_map]
            is_comm = bool(labels) and all(lbl in (b'c', b'ng') for lbl in labels)
        if is_comm:
            tasks.append((f"{tract}.vtp", 'tracts_commissural', members))
        else:
            tasks.append((f"{tract}_left.vtp", 'tracts_left_hemisphere', members))
            tasks.append((f"{tract}_right.vtp", 'tracts_right_hemisphere', members))

    if not tasks:
        raise FileNotFoundError(f"No T_*.mrml tract definitions found in {fc_atlas_dir}")
    return tasks


def _assemble_single_tract(member_pds, output_path, indexed_source=None):
    if indexed_source is not None:
        if len(indexed_source) == 8:
            (hardened_geometry, all_lines, point_specs, cell_specs,
             tensor_names, extra_per_line_point_arrays,
             indexed_cell_specs, active_attrs) = indexed_source
        else:
            (hardened_geometry, all_lines, point_specs, cell_specs,
             tensor_names, extra_per_line_point_arrays) = indexed_source
            indexed_cell_specs, active_attrs = (), None
        pd_appended = wma.filter._build_polydata_from_indexed_lines(
            hardened_geometry,
            all_lines,
            point_specs=point_specs,
            cell_specs=cell_specs,
            tensor_names=tensor_names,
            extra_per_line_point_arrays=extra_per_line_point_arrays,
            indexed_cell_specs=indexed_cell_specs,
            active_attrs=active_attrs,
        )
        _add_ras_space_field(pd_appended)
        wma.io.write_polydata(pd_appended, str(output_path))
        return int(pd_appended.GetNumberOfLines()), int(pd_appended.GetNumberOfPoints())

    appender = vtk.vtkAppendPolyData()
    active_attrs = wma.filter._extract_active_attribute_names(member_pds[0]) if member_pds else None
    for c_idx, pd_cluster in enumerate(member_pds):
        pd_copy = vtk.vtkPolyData()
        pd_copy.ShallowCopy(pd_cluster)
        vtk_array = numpy_to_vtk(
            numpy.full(pd_copy.GetNumberOfPoints(), c_idx, dtype=numpy.int32), deep=True)
        vtk_array.SetName('cluster_idx')
        pd_copy.GetPointData().AddArray(vtk_array)
        if vtk.vtkVersion().GetVTKMajorVersion() >= 6.0:
            appender.AddInputData(pd_copy)
        else:
            appender.AddInput(pd_copy)
    appender.Update()
    pd_appended = appender.GetOutput()
    if active_attrs is not None:
        out_pd = pd_appended.GetPointData()
        out_cd = pd_appended.GetCellData()
        for key, setter in (('point_scalars', out_pd.SetScalars),
                            ('point_vectors', out_pd.SetVectors),
                            ('point_normals', out_pd.SetNormals),
                            ('point_tensors', out_pd.SetTensors)):
            aname = active_attrs.get(key)
            if aname and out_pd.GetArray(aname) is not None:
                setter(out_pd.GetArray(aname))
        for key, setter in (('cell_vectors', out_cd.SetVectors),
                            ('cell_normals', out_cd.SetNormals),
                            ('cell_tensors', out_cd.SetTensors)):
            aname = active_attrs.get(key)
            if aname and out_cd.GetArray(aname) is not None:
                setter(out_cd.GetArray(aname))
    if pd_appended.GetFieldData().GetAbstractArray('SPACE') is None:
        _add_ras_space_field(pd_appended)
    wma.io.write_polydata(pd_appended, str(output_path))
    return int(pd_appended.GetNumberOfLines()), int(pd_appended.GetNumberOfPoints())


@contextlib.contextmanager
def _default_lz4_compression():
    prev_comp = os.environ.get('WMA_VTP_COMPRESSION')
    if not prev_comp:
        os.environ['WMA_VTP_COMPRESSION'] = 'lz4'
    try:
        yield
    finally:
        if prev_comp is None:
            os.environ.pop('WMA_VTP_COMPRESSION', None)
        else:
            os.environ['WMA_VTP_COMPRESSION'] = prev_comp


def _invoke_slicer_hardening(in_dir, out_dir, tfm_path, slicer_path, jobs,
                             inverse=True, split_output_dir=None, no_xvfb=False):
    harden_cli = wma.cli.resolve_script('wm_harden_transform.py')
    if harden_cli is None:
        fallback = Path(__file__).resolve().parents[2] / 'bin' / 'wm_harden_transform.py'
        if not fallback.is_file():
            raise FileNotFoundError('Could not locate wm_harden_transform.py')
        harden_cli = str(fallback)
    cmd = [
        sys.executable, harden_cli,
        '-j', str(jobs),
        '-t', str(tfm_path),
    ]
    if inverse:
        cmd.append('-i')
    if split_output_dir is not None:
        cmd.extend(['--split-output-directory', str(split_output_dir)])
    if no_xvfb:
        cmd.append('-no_xvfb')
    # Slicer keeps tensor values unrotated. ORG hardens clusters back to subject
    # space (and a -t pre-transform round-trips), where the input tensors are right.
    cmd.append('--keep-tensors-unrotated')
    cmd.extend(['--profile', str(in_dir), str(out_dir), str(slicer_path)])
    env = os.environ.copy()
    if not env.get('WMA_VTP_COMPRESSION'):
        env['WMA_VTP_COMPRESSION'] = 'lz4'
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / 'pyproject.toml').is_file():
        existing_pp = env.get('PYTHONPATH', '')
        root_str = str(repo_root)
        if root_str not in existing_pp.split(os.pathsep):
            env['PYTHONPATH'] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
    subprocess.run(cmd, env=env, check=True)
    # Inspect profile json to detect FiberBundleNode vs ModelNode backend
    backend = 'slicer_fiber_bundle'
    for pjson in sorted(Path(out_dir).glob('wma-harden-*/worker_*.json')):
        try:
            info = json.loads(pjson.read_text())
            if 'backend' in info:
                backend = info['backend']
                break
        except Exception:
            pass
    for log_dir in Path(out_dir).glob('wma-harden-*'):
        if log_dir.is_dir():
            shutil.rmtree(log_dir, ignore_errors=True)
    return backend


def _dispatch_cluster_workers(atlas_cluster_paths, backend, workers, worker_fn):
    tasks = list(enumerate(atlas_cluster_paths))
    if backend == 'gpu' and workers > 1:
        import torch
        base_device = wma.gpu.get_device()
        n_gpus = wma.gpu.visible_device_count() if base_device.type != 'mps' else 1
        thread_local = threading.local()

        def _run_gpu(item):
            c_idx, ca_path = item
            dev = wma.gpu.get_device(c_idx % n_gpus) if n_gpus > 1 else base_device
            dev_ctx = (torch.cuda.device(dev)
                       if dev.type == 'cuda' and torch.cuda.is_available()
                       else contextlib.nullcontext())
            with dev_ctx:
                if dev.type == 'cuda':
                    streams = getattr(thread_local, 'streams', None)
                    if streams is None:
                        streams = {}
                        thread_local.streams = streams
                    stream = streams.get(dev.index)
                    if stream is None:
                        stream = torch.cuda.Stream(device=dev)
                        streams[dev.index] = stream
                    stream_ctx = torch.cuda.stream(stream)
                else:
                    stream_ctx = contextlib.nullcontext()
                with stream_ctx:
                    worker_fn(c_idx, ca_path, device=dev)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_run_gpu, tasks))
    elif workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda item: worker_fn(item[0], item[1]), tasks))
    else:
        for c_idx, ca_path in tasks:
            worker_fn(c_idx, ca_path)


def _store_reference(ref_cache, key, loaded):
    """Keep ``loaded`` under ``key`` (first writer wins). A run with another outlier
    sigma drops the reference sets of the previous sigma, so a resident pipeline
    holds one set per device, not one per sigma it has seen."""
    for stale in [k for k in ref_cache if k[1] != key[1]]:
        del ref_cache[stale]
    return ref_cache.setdefault(key, loaded)


def _load_cluster_reference(ca_path, sigmasq, distance_method, atlas_bilateral,
                            backend, device=None, ref_cache=None, ref_lock=None):
    if ref_cache is not None:
        f32 = bool(wma.gpu.float32_enabled()) if backend == 'gpu' else False
        # The device the tensors live on, resolved as load_reference does: one
        # pipeline can run with different jobs (cluster-to-device mapping) or devices.
        dev = str(device if device is not None else wma.gpu.get_device()) if backend == 'gpu' else None
        key = (ca_path, float(sigmasq), str(distance_method), bool(atlas_bilateral), str(backend),
               f32, dev)
        if ref_lock is not None:
            with ref_lock:
                cached = ref_cache.get(key)
        else:
            cached = ref_cache.get(key)
        if cached is not None:
            return cached
        loaded = load_reference(
            ca_path, sigmasq, distance_method, atlas_bilateral, backend, device=device)
        if ref_lock is not None:
            with ref_lock:
                return _store_reference(ref_cache, key, loaded)
        return _store_reference(ref_cache, key, loaded)
    return load_reference(
        ca_path, sigmasq, distance_method, atlas_bilateral, backend, device=device)


def _compute_cluster_outlier_scores(subject_array, atlas_array, total_similarity_atlas,
                                    sigmasq, outlier_std, atlas_bilateral, backend,
                                    device=None, verbose=False, c_num=0):
    distance_method = 'Mean'
    n_atlas = len(atlas_array)
    if backend == 'gpu':
        similarity_sums = wma.gpu.distance.similarity_row_sums_from_arrays(
            subject_array, atlas_array, 0.0, distance_method=distance_method,
            bilateral=atlas_bilateral, sigmasq=sigmasq,
            sqrt_distance_sums=False, device=device)
        total_similarity_subject = similarity_sums / n_atlas
        (total_similarity_subject, total_similarity_atlas,
         refined) = wma.gpu.distance.refine_outlier_probabilities_from_arrays(
            subject_array, atlas_array, total_similarity_subject,
            total_similarity_atlas, outlier_std,
            sigmasq=sigmasq, bilateral=atlas_bilateral,
            distance_method=distance_method)
        if verbose and refined:
            print(f"cluster {c_num} refined near-cutoff probabilities with CPU/NumPy")
    else:
        matrix = wma.gpu.cpu_backend._distance_matrix
        cluster_distances = matrix(
            subject_array, atlas_array, 0.0,
            distance_method=distance_method, bilateral=atlas_bilateral,
            number_of_jobs=1).T
        cluster_similarity_subject = wma.similarity.distance_to_similarity(
            cluster_distances, sigmasq)
        total_similarity_subject = numpy.sum(cluster_similarity_subject, axis=0) / n_atlas

    mean_sim_atlas = numpy.mean(total_similarity_atlas)
    cluster_std_atlas = numpy.std(total_similarity_atlas)
    cutoff = mean_sim_atlas - outlier_std * cluster_std_atlas
    return total_similarity_subject, cutoff


_PT_RANGE_40 = numpy.arange(40, dtype=numpy.float64)


def _assess_cluster_hemisphere_indexed(kept_lines, c_idx, location_data, geometry,
                                       has_existing_hemi, existing_hemi_labels):
    n_kept = len(kept_lines)
    if n_kept == 0:
        return numpy.zeros(0, dtype=numpy.float64)
    if has_existing_hemi:
        return numpy.asarray(existing_hemi_labels[kept_lines], dtype=numpy.float64)

    label_group = None if location_data is None else location_data[c_idx][1]
    labels = numpy.zeros(n_kept, dtype=numpy.float64)
    if label_group in (b'c', b'ng'):
        labels[:] = 3.0
        return labels

    offsets, conn, points = geometry
    starts = offsets[:-1][kept_lines]
    lengths = offsets[1:][kept_lines] - starts
    steps = (lengths.astype(numpy.float64) - 1.0) / 39.0
    local_ids = numpy.rint(_PT_RANGE_40 * steps[:, numpy.newaxis]).astype(numpy.int64)
    global_ids = conn[starts[:, numpy.newaxis] + local_ids]
    r_vals = points[global_ids, 0].astype(numpy.float64, copy=False)
    frac_left = numpy.count_nonzero(r_vals < 0.0, axis=1) / 40.0

    thresh = 0.5001 if label_group == b'h' else 0.6
    is_left = frac_left > thresh
    is_right = frac_left < (1.0 - thresh)
    is_comm = ~(is_left | is_right)
    labels[is_left] = 1.0
    labels[is_right] = 2.0
    if numpy.any(is_comm):
        if label_group == b'h':
            labels[is_comm] = 1.0 if int(numpy.count_nonzero(is_left)) <= int(numpy.count_nonzero(is_right)) else 2.0
        else:
            labels[is_comm] = 3.0
    return labels


def _outlier_and_assess_indexed(cluster_line_indices, queries_15, geometry,
                                has_existing_hemi, existing_hemi_labels,
                                atlas_cluster_paths, atlas_cluster_names,
                                atlas_bilateral, location_data, outlier_sigma,
                                outlier_std, backend, workers, verbose=False,
                                ref_cache=None, ref_lock=None):
    num_clusters = len(atlas_cluster_paths)
    kept_by_hemi = {
        'tracts_left_hemisphere': {},
        'tracts_right_hemisphere': {},
        'tracts_commissural': {},
    }
    stats = [{'removed': 0, 'retained': 0} for _ in range(num_clusters)]
    assessed_hemi = None if has_existing_hemi else numpy.zeros(len(queries_15), dtype=numpy.float32)
    sigmasq = outlier_sigma * outlier_sigma
    distance_method = 'Mean'
    empty_idx = numpy.empty(0, dtype=numpy.int64)

    def _process_one(c_idx, ca_path, device=None):
        c_num = c_idx + 1
        name = atlas_cluster_names[c_idx]
        c_lines = cluster_line_indices[c_idx]
        n_subj = int(len(c_lines))
        if n_subj == 0:
            kept_by_hemi['tracts_left_hemisphere'][name] = empty_idx
            kept_by_hemi['tracts_right_hemisphere'][name] = empty_idx
            kept_by_hemi['tracts_commissural'][name] = empty_idx
            return

        atlas_array, total_similarity_atlas = _load_cluster_reference(
            ca_path, sigmasq, distance_method, atlas_bilateral, backend,
            device=device, ref_cache=ref_cache, ref_lock=ref_lock)
        n_atlas = len(atlas_array)

        if n_atlas == 0:
            keep_lines = c_lines
            n_rejected = 0
            n_retained = n_subj
        else:
            subject_array = queries_15[c_lines]
            total_similarity_subject, cutoff = _compute_cluster_outlier_scores(
                subject_array, atlas_array, total_similarity_atlas,
                sigmasq, outlier_std, atlas_bilateral, backend,
                device=device, verbose=verbose, c_num=c_num)
            keep_mask = total_similarity_subject >= cutoff
            keep_lines = c_lines[keep_mask]
            n_retained = int(len(keep_lines))
            n_rejected = n_subj - n_retained

        labels = _assess_cluster_hemisphere_indexed(
            keep_lines, c_idx, location_data, geometry,
            has_existing_hemi, existing_hemi_labels)
        if len(numpy.where(labels == 0)[0]) > 1:
            raise RuntimeError(f"Hemisphere labels incomplete for cluster {c_num:05d}")
        if assessed_hemi is not None and n_retained > 0:
            assessed_hemi[keep_lines] = labels.astype(numpy.float32)

        kept_by_hemi['tracts_left_hemisphere'][name] = keep_lines[labels == 1]
        kept_by_hemi['tracts_right_hemisphere'][name] = keep_lines[labels == 2]
        kept_by_hemi['tracts_commissural'][name] = keep_lines[labels == 3]
        stats[c_idx]['removed'] = n_rejected
        stats[c_idx]['retained'] = n_retained

    _dispatch_cluster_workers(atlas_cluster_paths, backend, workers, _process_one)
    total_removed = sum(s['removed'] for s in stats)
    total_retained = sum(s['retained'] for s in stats)
    nonempty = sum(1 for s in stats if s['retained'] > 0)
    return kept_by_hemi, assessed_hemi, total_removed, total_retained, nonempty


def _outlier_and_assess_clusters(cluster_pds, atlas_cluster_paths, atlas_bilateral,
                                 location_data, outlier_sigma, outlier_std,
                                 backend, workers, verbose=False,
                                 ref_cache=None, ref_lock=None):
    num_clusters = len(atlas_cluster_paths)
    cleaned_pds = [None] * num_clusters
    log_rows = [None] * num_clusters
    stats = [{'removed': 0, 'retained': 0} for _ in range(num_clusters)]
    sigmasq = outlier_sigma * outlier_sigma
    distance_method = 'Mean'

    def _process_one(c_idx, ca_path, device=None):
        c_num = c_idx + 1
        pd_subject = cluster_pds[c_idx]
        cluster_pds[c_idx] = None
        n_subj = pd_subject.GetNumberOfLines()
        if n_subj == 0:
            with SmallPages():
                pd_out, labels, _ = assess_polydata(pd_subject, c_idx, location_data)
            if len(numpy.where(labels == 0)[0]) > 1:
                raise RuntimeError(f"Hemisphere labels incomplete for cluster {c_num:05d}")
            cleaned_pds[c_idx] = pd_out
            log_rows[c_idx] = f"{c_num}\t{n_subj}\t 0 \t 0 \t 0 \t 0 \t 0 \t 0 \t 0"
            return

        if backend:
            atlas_array, total_similarity_atlas = _load_cluster_reference(
                ca_path, sigmasq, distance_method, atlas_bilateral, backend,
                device=device, ref_cache=ref_cache, ref_lock=ref_lock)
            n_atlas = len(atlas_array)
        else:
            pd_atlas = wma.io.read_polydata(ca_path)
            n_atlas = pd_atlas.GetNumberOfLines()

        if n_atlas == 0:
            with SmallPages():
                pd_out, labels, _ = assess_polydata(pd_subject, c_idx, location_data)
            if len(numpy.where(labels == 0)[0]) > 1:
                raise RuntimeError(f"Hemisphere labels incomplete for cluster {c_num:05d}")
            cleaned_pds[c_idx] = pd_out
            stats[c_idx]['retained'] = n_subj
            log_rows[c_idx] = f"{c_num}\t{n_subj}\t{n_subj}\t0\t0.0\t0\t0\t0\t0"
            return

        if backend:
            subject_array = wma.gpu.fiber_tensors.polydata_to_numpy(pd_subject, 15)
            if backend == 'gpu':
                similarity_sums, distance_sums = wma.gpu.distance.similarity_row_sums_from_arrays(
                    subject_array, atlas_array, 0.0, distance_method=distance_method,
                    bilateral=atlas_bilateral, sigmasq=sigmasq,
                    sqrt_distance_sums=True, device=device)
                total_similarity_subject = similarity_sums / n_atlas
                cluster_mean_distances = distance_sums / n_atlas
                (total_similarity_subject, total_similarity_atlas,
                 refined) = wma.gpu.distance.refine_outlier_probabilities_from_arrays(
                    subject_array, atlas_array, total_similarity_subject,
                    total_similarity_atlas, outlier_std,
                    sigmasq=sigmasq, bilateral=atlas_bilateral,
                    distance_method=distance_method)
                if verbose and refined:
                    print(f"cluster {c_num} refined near-cutoff probabilities with CPU/NumPy")
            else:
                matrix = wma.gpu.cpu_backend._distance_matrix
                cluster_distances = matrix(
                    subject_array, atlas_array, 0.0,
                    distance_method=distance_method, bilateral=atlas_bilateral,
                    number_of_jobs=1).T
                cluster_similarity_subject = wma.similarity.distance_to_similarity(
                    cluster_distances, sigmasq)
                total_similarity_subject = numpy.sum(cluster_similarity_subject, axis=0) / n_atlas
        else:
            cluster_distances = wma.cluster._pairwise_distance_matrix(
                pd_atlas, 0.0, number_of_jobs=1, bilateral=atlas_bilateral,
                distance_method=distance_method)
            cluster_similarity_atlas = wma.similarity.distance_to_similarity(
                cluster_distances, sigmasq)
            cluster_distances = wma.cluster._rectangular_distance_matrix(
                pd_subject, pd_atlas, 0.0, number_of_jobs=1, bilateral=atlas_bilateral,
                distance_method=distance_method)
            cluster_similarity_subject = wma.similarity.distance_to_similarity(
                cluster_distances, sigmasq)
            total_similarity_atlas = (numpy.sum(cluster_similarity_atlas, axis=1) - 1.0) / n_atlas
            total_similarity_subject = numpy.sum(cluster_similarity_subject, axis=0) / n_atlas

        mean_sim_atlas = numpy.mean(total_similarity_atlas)
        cluster_std_atlas = numpy.std(total_similarity_atlas)
        cutoff = mean_sim_atlas - outlier_std * cluster_std_atlas
        reject_idx = [fidx for fidx, sim in enumerate(total_similarity_subject) if sim < cutoff]
        n_rejected = len(reject_idx)
        n_retained = n_subj - n_rejected

        mask = numpy.ones(n_subj)
        mask[reject_idx] = 0
        pd_c = wma.filter.mask(pd_subject, mask, verbose=False,
                               preserve_point_data=True, preserve_cell_data=True)
        with SmallPages():
            pd_c, labels, _ = assess_polydata(pd_c, c_idx, location_data)
        if len(numpy.where(labels == 0)[0]) > 1:
            raise RuntimeError(f"Hemisphere labels incomplete for cluster {c_num:05d}")

        if backend != 'gpu':
            cluster_distances = numpy.sqrt(cluster_distances)
            cluster_mean_distances = numpy.mean(cluster_distances, axis=0)
        keep_mask = mask == 1
        mean_dist_before = float(numpy.mean(cluster_mean_distances))
        mean_dist_after = float(numpy.mean(cluster_mean_distances[keep_mask])) if n_retained else 0.0
        mean_prob_before = float(numpy.mean(total_similarity_subject))
        mean_prob_after = float(numpy.mean(total_similarity_subject[keep_mask])) if n_retained else 0.0

        cleaned_pds[c_idx] = pd_c
        stats[c_idx]['removed'] = n_rejected
        stats[c_idx]['retained'] = n_retained
        log_rows[c_idx] = (
            f"{c_num}\t{n_subj}\t{n_retained}\t{n_rejected}\t"
            f"{float(n_rejected) / n_subj}\t{mean_dist_before}\t{mean_dist_after}\t"
            f"{mean_prob_before}\t{mean_prob_after}"
        )

    _dispatch_cluster_workers(atlas_cluster_paths, backend, workers, _process_one)

    total_removed = sum(s['removed'] for s in stats)
    total_retained = sum(s['retained'] for s in stats)
    nonempty = sum(1 for s in stats if s['retained'] > 0)
    return cleaned_pds, log_rows, total_removed, total_retained, nonempty


def _empty_like_schema(template_pd):
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    if template_pd.GetPoints() is not None:
        pts.SetDataType(template_pd.GetPoints().GetDataType())
    pd.SetPoints(pts)
    pd.SetLines(vtk.vtkCellArray())
    for src, dst in (
        (template_pd.GetPointData(), pd.GetPointData()),
        (template_pd.GetCellData(), pd.GetCellData()),
    ):
        for idx in range(src.GetNumberOfArrays()):
            arr = src.GetAbstractArray(idx)
            if arr is None:
                continue
            clone = arr.NewInstance()
            clone.SetName(arr.GetName())
            clone.SetNumberOfComponents(arr.GetNumberOfComponents())
            dst.AddArray(clone)
    return pd


def _clean_stale_outputs(work_dir):
    """Remove downstream outputs before an in-place --no-atomic-publish rerun."""
    for rel in (
        'AnatomicalTracts',
        'anatomical_tracts_complete.log',
        'qc_summary.json',
        'FiberClustering/InitialClusters',
        'FiberClustering/OutlierRemovedClusters',
        'FiberClustering/TransformedClusters',
        'FiberClustering/SeparatedClusters',
        'TransformedTracts',
        'SeparatedTracts',
        'InvTransformedTracts',
        'TractRegistration',
    ):
        target = work_dir / rel
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
    fc_dir = work_dir / 'FiberClustering'
    if fc_dir.is_dir() and not any(fc_dir.iterdir()):
        fc_dir.rmdir()


def _is_listed_tractogram(path):
    """A ``.vtp``/``.vtk`` file of an input directory. Hidden names are skipped:
    temporary files of an unfinished write (``.<stem>.partial-*``) and macOS
    ``._*`` files are not subjects."""
    return (not path.name.startswith('.') and path.suffix.lower() in ('.vtp', '.vtk')
            and path.is_file())


def _discover_inputs(args):
    if getattr(args, 'input', None) is not None:
        raw = Path(args.input)
        if raw.is_dir():
            is_batch = True
            paths = sorted(
                ((os.path.splitext(p.name)[0], p.resolve()) for p in raw.iterdir()
                 if _is_listed_tractogram(p)),
                key=lambda item: item[1].name,
            )
            if not paths:
                raise FileNotFoundError(f"No .vtp or .vtk files found in input directory: {raw}")
        elif raw.is_file():
            return False, [(os.path.splitext(raw.name)[0], raw.resolve())]
        else:
            raise FileNotFoundError(f"Input tractography file does not exist: {raw.resolve()}")
    elif getattr(args, 'input_dir', None) is not None:
        is_batch = True
        raw_dir = Path(args.input_dir)
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {raw_dir.resolve()}")
        paths = sorted(
            ((os.path.splitext(p.name)[0], p.resolve()) for p in raw_dir.iterdir()
             if _is_listed_tractogram(p)),
            key=lambda item: item[1].name,
        )
        if not paths:
            raise FileNotFoundError(f"No .vtp or .vtk files found in input directory: {raw_dir}")
    else:
        is_batch = True
        list_path = Path(args.input_list).resolve()
        if not list_path.is_file():
            raise FileNotFoundError(f"Input manifest file does not exist: {list_path}")
        paths = []
        for raw_line in list_path.read_text(encoding='utf-8').splitlines():
            entry = raw_line.strip()
            if not entry or entry.startswith('#'):
                continue
            cand = Path(entry)
            if not cand.is_absolute():
                cand = list_path.parent / cand
            case_id = os.path.splitext(cand.name)[0]
            resolved = cand.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"Listed input tractography file does not exist: {resolved}")
            paths.append((case_id, resolved))
        if not paths:
            raise FileNotFoundError(f"Input manifest contains no files: {list_path}")

    seen_cases = {}
    for cid, p in paths:
        if cid in seen_cases:
            raise ValueError(f"Duplicate case_id {cid!r} in batch inputs: {seen_cases[cid]} and {p}")
        seen_cases[cid] = p
    return is_batch, paths


def resolve_subject_transform(transform_arg, case_id):
    """Return the transform file a run uses for ``case_id``: the file itself, or
    ``itk_txform_<case_id>.tfm`` / ``<case_id>.tfm`` in a directory."""
    if not transform_arg:
        return None
    t_path = Path(transform_arg).resolve()
    if t_path.is_dir():
        for name in (f'itk_txform_{case_id}.tfm', f'{case_id}.tfm'):
            cand = t_path / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"No initial transform found for case {case_id} in {t_path}")
    if not t_path.is_file():
        raise FileNotFoundError(f"Initial transform file not found: {t_path}")
    return t_path


def resolve_slicer_executable(slicer_arg):
    """Return the 3D Slicer path of ``-s``/``--slicer`` (a file, or a name on PATH), or None."""
    if not slicer_arg:
        return None
    slicer_candidate = Path(slicer_arg)
    if slicer_candidate.is_file():
        return slicer_candidate.resolve()
    if os.sep not in slicer_arg and (not os.altsep or os.altsep not in slicer_arg):
        found_slicer = shutil.which(slicer_arg)
        if found_slicer:
            return Path(found_slicer).resolve()
        return None
    return slicer_candidate.resolve()


_ACTIVE_STAGING = set()
_ACTIVE_STAGING_LOCK = threading.Lock()


def _completed_subject_qc(output_root, case_id, atlas_family, reg_mode):
    """Return the qc summary of a finished subject output, or None if it must run."""
    final_dir = Path(output_root) / case_id
    qc_path = final_dir / 'qc_summary.json'
    log_path = final_dir / 'AnatomicalTracts' / 'anatomical_tracts_complete.log'
    if not (qc_path.is_file() and log_path.is_file()):
        return None
    qc = json.loads(qc_path.read_text())
    stored = (qc.get('atlas_family'), qc.get('reg_mode'))
    if stored != (atlas_family, reg_mode):
        raise RuntimeError(
            f"Cannot skip {final_dir}: it was made with atlas_family={stored[0]!r}, "
            f"reg_mode={stored[1]!r}, not {atlas_family!r}, {reg_mode!r}.")
    return qc


def _skipped_record(idx, case_id, subj_path, output_root, qc):
    return {
        'index': idx,
        'case_id': case_id,
        'input_file': str(subj_path),
        'output_dir': str(Path(output_root) / case_id),
        'status': 'skipped',
        'total_seconds': 0.0,
        'retained_clustered_fibers': qc.get('retained_clustered_fibers'),
    }


class _AtlasSession:
    """Shared atlas assets and optional GPU-resident state across subjects."""

    def __init__(self, args, keep_resident=False):
        self.resolved_atlas = wma.atlases.resolve_atlas(
            args.atlas, family=getattr(args, 'atlas_family', 'auto'), validate_mrml=True)
        self.atlas_base = self.resolved_atlas.base_dir
        self.reg_atlas_path = self.resolved_atlas.reg_atlas_path
        self.fc_atlas_dir = self.resolved_atlas.fc_dir
        self.atlas_cluster_paths = list(self.resolved_atlas.cluster_paths)
        self.atlas_cluster_names = list(self.resolved_atlas.cluster_names)
        self.location_data = self.resolved_atlas.location_data
        self.tract_tasks = _collect_tract_tasks(
            self.fc_atlas_dir,
            self.atlas_cluster_names,
            self.location_data,
            hemispheric_tracts=self.resolved_atlas.hemispheric_tracts,
            commissural_tracts=self.resolved_atlas.commissural_tracts,
        )
        self.keep_resident = bool(keep_resident)
        self._reg_atlas_pd = None
        self._spectral_atlas = None
        self._prepared_gpu = None
        self._prepared_gpu_key = None
        self.ref_cache = {} if self.keep_resident else None
        self.ref_lock = threading.Lock() if self.keep_resident else None

    def get_reg_atlas(self):
        if self._reg_atlas_pd is None:
            self._reg_atlas_pd = wma.io.read_polydata(str(self.reg_atlas_path), geometry_only=True)
        return self._reg_atlas_pd

    def release_reg_atlas(self):
        if not self.keep_resident:
            self._reg_atlas_pd = None

    def get_spectral_atlas(self):
        if self._spectral_atlas is None:
            atlas = wma.cluster.load_atlas(str(self.fc_atlas_dir), 'atlas', for_labeling=True)
            number_of_clusters = int(atlas.centroids.shape[0])
            if number_of_clusters != len(self.atlas_cluster_names):
                raise RuntimeError(
                    f"Atlas centroid count ({number_of_clusters}) does not match "
                    f"cluster VTP count ({len(self.atlas_cluster_names)})")
            self._spectral_atlas = atlas
        return self._spectral_atlas

    def get_prepared_gpu(self):
        if not self.keep_resident or not wma.gpu.use_gpu():
            return None
        base_dev = wma.gpu.get_device()
        n_gpus = wma.gpu.visible_device_count() if base_dev.type != 'mps' else 1
        devices = (
            [wma.gpu.get_device(i) for i in range(n_gpus)]
            if base_dev.type != 'mps' and n_gpus >= 1
            else [base_dev]
        )
        cache_key = (bool(wma.gpu.float32_enabled()), tuple(str(d) for d in devices))
        if self._prepared_gpu is None or self._prepared_gpu_key != cache_key:
            self._prepared_gpu = None
            atlas = self.get_spectral_atlas()
            prepared = {}
            for dev in devices:
                prepared[dev] = wma.gpu.linalg.prepare_atlas_gpu(atlas, device=dev)
            self._prepared_gpu = prepared
            self._prepared_gpu_key = cache_key
        return self._prepared_gpu

    def release_spectral_atlas(self):
        if not self.keep_resident:
            self._spectral_atlas = None
            self._prepared_gpu = None
            self._prepared_gpu_key = None

    def close(self):
        devices = list(self._prepared_gpu or ())
        self._prepared_gpu = None
        self._prepared_gpu_key = None
        self._reg_atlas_pd = None
        self._spectral_atlas = None
        if self.ref_cache is not None:
            self.ref_cache.clear()
        gc.collect()
        # Return the freed atlas tensors to the device. Never import torch here,
        # so CPU-only sessions stay torch-free.
        torch = sys.modules.get('torch')
        if torch is not None:
            if not devices and torch.cuda.is_initialized():
                devices = [torch.device('cuda')]
            from ..gpu import _memory
            for dev in devices:
                _memory.empty_cache(dev)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


# Stages a run reports to its ``progress`` callback, in order. Each maps to
# ``stage_timings_s`` keys:
#   load_input      -> load_input (plus a Slicer pre-hardening of a -t transform)
#   registration    -> registration, forward_transform
#   clustering      -> length_filter, clustering
#   outlier_removal -> outlier_and_hemisphere, hardening_and_separation
#   output          -> tract_assembly (then qc_summary.json and the publish)
PIPELINE_STAGES = ('load_input', 'registration', 'clustering', 'outlier_removal', 'output')


def _report_stage(progress, stage):
    """Call ``progress(stage)``; a failing callback must not fail the run.

    Only an ``Exception`` is caught: a ``BaseException`` that is not one (a
    caller's stop request, ``KeyboardInterrupt``) stops the run here, at a stage
    boundary."""
    if progress is None:
        return
    try:
        progress(stage)
    except Exception as exc:
        print(f'[wma] progress callback failed at stage {stage}: '
              f'{type(exc).__name__}: {exc}', file=sys.stderr)


def _validate_case_id(case_id, output_root=None):
    cid = str(case_id)
    if not cid or cid.strip() != cid or cid in ('.', '..'):
        raise ValueError(f'Invalid case_id {case_id!r}: must be a single directory name')
    bad_seps = {'/', '\\', '\x00'}
    if os.sep:
        bad_seps.add(os.sep)
    if os.altsep:
        bad_seps.add(os.altsep)
    if any(sep in cid for sep in bad_seps) or Path(cid).name != cid:
        raise ValueError(f'Invalid case_id {case_id!r}: must not contain path separators or traversal')
    if output_root is not None:
        root_resolved = Path(output_root).resolve()
        candidate = (root_resolved / cid).resolve()
        if candidate.parent != root_resolved:
            raise ValueError(f'Invalid case_id {case_id!r}: resolves outside output directory {root_resolved}')
    return cid


def _prefetch_input_polydata(subj_path):
    """Background Stage-1 reader for async batch execution (never touches global RNG)."""
    t0 = time.perf_counter()
    try:
        pd = wma.io.read_polydata(str(subj_path))
        return pd, time.perf_counter() - t0, None
    except Exception as exc:
        return None, time.perf_counter() - t0, exc


def _run_subject(case_id, input_path, args, session, workers, slicer_path, progress=None,
                 preloaded=None, defer_finalize=False):
    t_start = time.perf_counter()
    timings = {}
    output_root = Path(args.output).resolve()
    case_id = _validate_case_id(case_id, output_root)

    resolved_atlas = session.resolved_atlas
    atlas_base = session.atlas_base
    reg_atlas_path = session.reg_atlas_path
    atlas_cluster_paths = session.atlas_cluster_paths
    atlas_cluster_names = session.atlas_cluster_names
    location_data = session.location_data
    tract_tasks = session.tract_tasks

    output_root = Path(args.output).resolve()
    final_dir = output_root / case_id
    # Fail before the (possibly large) input read if the subject is already published.
    if not args.no_atomic_publish and final_dir.exists() and any(final_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {final_dir}")

    _report_stage(progress, 'load_input')
    if preloaded is not None:
        input_pd, load_elapsed, load_err = preloaded
        if load_err is not None:
            raise load_err
        timings['load_input'] = load_elapsed
    else:
        t0 = time.perf_counter()
        input_pd = wma.io.read_polydata(str(input_path))
        timings['load_input'] = time.perf_counter() - t0
    if input_pd is None or input_pd.GetNumberOfLines() == 0:
        raise RuntimeError(f"Input polydata contains no fibers: {input_path}")

    input_fibers = int(input_pd.GetNumberOfLines())
    has_tensors = wma.transform.has_tensor_arrays(input_pd)

    pre_fwd_tx = None
    pre_inv_tx = None
    pre_tfm_path = resolve_subject_transform(args.transform, case_id)
    if pre_tfm_path is not None:
        pre_fwd_tx = wma.transform.read_itk_transform_ras(str(pre_tfm_path), inverse=False)
        pre_inv_tx = wma.transform.read_itk_transform_ras(str(pre_tfm_path), inverse=True)

    roundtrip_harden = _roundtrip_harden_enabled()
    pre_tfm_readable = (pre_tfm_path is None) or (pre_fwd_tx is not None and pre_inv_tx is not None)
    explicit_slicer = (slicer_path is not None and slicer_path.is_file())
    use_slicer_pipeline = (
        (has_tensors and explicit_slicer)
        or (not pre_tfm_readable and explicit_slicer)
        or (roundtrip_harden and has_tensors and explicit_slicer)
    )
    if not use_slicer_pipeline:
        if not pre_tfm_readable:
            raise RuntimeError(
                "3D Slicer (-s/--slicer) is required for tensor-bearing tractography "
                "or unsupported pre-transforms.")
        if roundtrip_harden and has_tensors:
            raise RuntimeError(
                "3D Slicer (-s/--slicer) is required for tensor-bearing tractography "
                "when WMA_ORG_ROUNDTRIP_HARDEN=1.")
        tier1_eligible = True
        use_native_slice = not roundtrip_harden
    else:
        tier1_eligible = False
        use_native_slice = False

    native_pd = None
    if use_native_slice:
        if _is_lps_polydata(input_pd):
            input_pd = _convert_lps_polydata_to_ras(input_pd)
        native_pd = input_pd
        input_pd = _strip_to_registration_geometry(native_pd)

    if not args.no_atomic_publish:
        if final_dir.exists() and any(final_dir.iterdir()):
            raise FileExistsError(f"Output directory already exists and is non-empty: {final_dir}")
        output_root.mkdir(parents=True, exist_ok=True)
        work_dir = output_root / f'.staging_{case_id}_{os.getpid()}'
        with _ACTIVE_STAGING_LOCK:
            # The same case in the same process (e.g. two SDK threads) must not
            # delete a staging directory that a live run still writes to.
            if str(work_dir) in _ACTIVE_STAGING:
                raise RuntimeError(f"Subject {case_id!r} is already being processed into {output_root}")
            _ACTIVE_STAGING.add(str(work_dir))
        staging_key = str(work_dir)
        try:
            if work_dir.exists():
                shutil.rmtree(work_dir)  # left behind by an earlier process with this pid
            work_dir.mkdir(parents=True)
        except BaseException:
            with _ACTIVE_STAGING_LOCK:
                _ACTIVE_STAGING.discard(staging_key)
            raise
    else:
        staging_key = None
        final_dir.mkdir(parents=True, exist_ok=True)
        work_dir = final_dir
        _clean_stale_outputs(work_dir)

    scratch_dir = Path(tempfile.mkdtemp(prefix='wma_org_work_'))
    handed_off = False
    try:
        keep = int(args.keep_intermediates)

        # Optional initial pre-transform
        if pre_tfm_path is not None:
            if pre_fwd_tx is not None and not use_slicer_pipeline:
                input_pd = wma.transform.apply_transform_to_polydata(input_pd, pre_fwd_tx)
            else:
                pre_in = scratch_dir / 'pre_in'
                pre_out = scratch_dir / 'pre_out'
                pre_in.mkdir()
                with _default_lz4_compression():
                    wma.io.write_polydata(input_pd, str(pre_in / input_path.name))
                del input_pd
                _invoke_slicer_hardening(
                    pre_in, pre_out, pre_tfm_path, slicer_path, workers,
                    inverse=False, no_xvfb=args.no_xvfb)
                input_pd = wma.io.read_polydata(str(pre_out / input_path.name))

        # Registration stage
        _report_stage(progress, 'registration')
        t0 = time.perf_counter()
        atlas_reg_pd = session.get_reg_atlas()
        atlas_id = os.path.splitext(reg_atlas_path.name)[0]
        reg_root = (work_dir / 'TractRegistration') if keep >= 1 else (scratch_dir / 'TractRegistration')

        if args.reg_mode == 'rig':
            reg_case_dir = reg_root / case_id
            reg_out_dir = reg_case_dir / 'output_tractography'
            reg_out_dir.mkdir(parents=True, exist_ok=True)
            fwd_transform = _run_registration_stage(
                input_pd, atlas_reg_pd, case_id, atlas_id, 'rigid_affine_fast',
                args.fiber_length, args.fiber_length_max,
                reg_case_dir if keep >= 2 else (scratch_dir / 'reg_iters'),
                save_iter_tfms=(keep >= 2),
            )
            del atlas_reg_pd
            session.release_reg_atlas()
            timings['registration'] = time.perf_counter() - t0

            t0 = time.perf_counter()
            fwd_matrix = _matrix_from_vtk_transform(fwd_transform)
            if use_native_slice:
                is_linear_inv = (pre_inv_tx is None or isinstance(pre_inv_tx, numpy.ndarray))
                total_inv_tx = None
            else:
                inv_matrix = numpy.linalg.inv(fwd_matrix)
                total_inv_tx = wma.transform.compose_ras_transforms([inv_matrix, pre_inv_tx])
                is_linear_inv = isinstance(total_inv_tx, numpy.ndarray)
            reg_pd = wma.transform.apply_affine_to_polydata(input_pd, fwd_matrix)
            del input_pd
            gc.collect()
            if keep >= 1 or not tier1_eligible:
                wma.io.write_transforms_to_itk_format([fwd_transform], str(reg_out_dir), [case_id])
            if keep >= 2:
                wma.io.write_polydata(reg_pd, str(reg_out_dir / f'{case_id}_reg.vtk'))
            rig_tfm_path = reg_out_dir / f'itk_txform_{case_id}.tfm'
            nonrig_tfm_path = None
            timings['forward_transform'] = time.perf_counter() - t0
        else:
            aff_case_dir = reg_root / case_id
            aff_out_dir = aff_case_dir / 'output_tractography'
            aff_out_dir.mkdir(parents=True, exist_ok=True)
            aff_tx = _run_registration_stage(
                input_pd, atlas_reg_pd, case_id, atlas_id, 'affine',
                args.fiber_length, args.fiber_length_max,
                aff_case_dir if keep >= 2 else (scratch_dir / 'reg_aff_iters'),
                save_iter_tfms=(keep >= 2),
            )
            affine_pd = wma.transform.apply_affine_to_polydata(input_pd, aff_tx)
            del input_pd
            if keep >= 1 or not tier1_eligible:
                wma.io.write_transforms_to_itk_format([aff_tx], str(aff_out_dir), [case_id])
            rig_tfm_path = aff_out_dir / f'itk_txform_{case_id}.tfm'

            nonrig_id = f'{case_id}_reg'
            nonrig_case_dir = reg_root / nonrig_id
            nonrig_out_dir = nonrig_case_dir / 'output_tractography'
            nonrig_out_dir.mkdir(parents=True, exist_ok=True)
            nonrig_tx = _run_registration_stage(
                affine_pd, atlas_reg_pd, nonrig_id, atlas_id, 'nonrigid',
                args.fiber_length, args.fiber_length_max,
                nonrig_case_dir if keep >= 2 else (scratch_dir / 'reg_nonrig_iters'),
                save_iter_tfms=(keep >= 2),
                nonrigid_analytic_grad=getattr(args, 'nonrigid_analytic_grad', None),
            )
            del atlas_reg_pd
            session.release_reg_atlas()
            timings['registration'] = time.perf_counter() - t0

            t0 = time.perf_counter()
            if use_native_slice:
                total_inv_tx = None
                is_linear_inv = False
            else:
                aff_inv_matrix = numpy.linalg.inv(_matrix_from_vtk_transform(aff_tx))
                nonrig_inv = vtk.vtkBSplineTransform()
                nonrig_inv.DeepCopy(nonrig_tx)
                nonrig_inv.Inverse()
                total_inv_tx = wma.transform.compose_ras_transforms([nonrig_inv, aff_inv_matrix, pre_inv_tx])
                is_linear_inv = isinstance(total_inv_tx, numpy.ndarray)
            reg_pd = wma.transform.apply_transform_to_polydata(affine_pd, nonrig_tx)
            del affine_pd
            gc.collect()
            if keep >= 1 or not tier1_eligible:
                wma.io.write_transforms_to_itk_format([nonrig_tx], str(nonrig_out_dir), [nonrig_id])
            if keep >= 2:
                wma.io.write_polydata(reg_pd, str(nonrig_out_dir / f'{nonrig_id}_reg.vtk'))
            nonrig_tfm_path = nonrig_out_dir / f'itk_txform_{nonrig_id}.tfm'
            timings['forward_transform'] = time.perf_counter() - t0

        # Classification-stage minimum-length preprocessing (default 40 mm, matching wm_cluster_from_atlas.py)
        _report_stage(progress, 'clustering')
        t0 = time.perf_counter()
        registered_fibers = int(reg_pd.GetNumberOfLines())
        kept_orig_indices = None
        if use_native_slice:
            if registered_fibers > 0:
                filtered_reg_pd, raw_kept = wma.filter.preprocess(
                    reg_pd, args.fiber_length, return_indices=True,
                    preserve_point_data=True, preserve_cell_data=True, verbose=False)
                kept_orig_indices = (
                    numpy.empty(0, dtype=numpy.int64) if isinstance(raw_kept, int)
                    else numpy.asarray(raw_kept, dtype=numpy.int64)
                )
            else:
                filtered_reg_pd = reg_pd
                kept_orig_indices = numpy.empty(0, dtype=numpy.int64)
        else:
            filtered_reg_pd = wma.filter.preprocess(
                reg_pd, args.fiber_length, return_indices=False,
                preserve_point_data=True, preserve_cell_data=True, verbose=False)
        del reg_pd
        gc.collect()
        filtered_fibers = int(filtered_reg_pd.GetNumberOfLines())
        excluded_short_fibers = registered_fibers - filtered_fibers
        timings['length_filter'] = time.perf_counter() - t0

        # Spectral atlas labeling + in-memory per-cluster split or indexed partition
        t0 = time.perf_counter()
        atlas = session.get_spectral_atlas()
        number_of_clusters = int(atlas.centroids.shape[0])
        atlas_bilateral = bool(atlas.bilateral)
        prepared_gpu = session.get_prepared_gpu()

        backend = 'gpu' if wma.gpu.use_gpu() else ('cpu' if wma.gpu.config.cpu_fast_enabled() else None)
        use_indexed = (
            tier1_eligible
            and keep == 0
            and backend is not None
            and filtered_fibers > 0
            and wma.filter._lines_offsets_connectivity(filtered_reg_pd) is not None
            and (not use_native_slice or wma.filter._lines_offsets_connectivity(native_pd) is not None)
        )
        queries_15 = None
        cluster_line_indices = None
        labeled_pd = None
        if filtered_fibers > 0:
            if use_native_slice and not use_indexed:
                orig_id_vtk = numpy_to_vtk(kept_orig_indices.astype(numpy.int32), deep=True)
                orig_id_vtk.SetName('__wma_orig_line__')
                filtered_reg_pd.GetCellData().AddArray(orig_id_vtk)
            if backend is not None:
                queries_15 = wma.gpu.fiber_tensors.polydata_to_numpy(filtered_reg_pd, 15)
            labeled_pd, cluster_numbers, color, embed = wma.cluster.spectral_atlas_label(
                filtered_reg_pd, atlas, number_of_jobs=workers,
                queries_15=queries_15, prepared_gpu=prepared_gpu)
            if use_indexed:
                labels_arr = numpy.asarray(cluster_numbers, dtype=numpy.int64)
                valid_order = numpy.flatnonzero(labels_arr >= 0)
                valid_order = valid_order[numpy.argsort(labels_arr[valid_order], kind='stable')]
                boundaries = numpy.searchsorted(
                    labels_arr[valid_order], numpy.arange(number_of_clusters + 1))
                cluster_line_indices = [
                    valid_order[boundaries[c]:boundaries[c + 1]]
                    for c in range(number_of_clusters)
                ]
                del labels_arr, valid_order, boundaries
            else:
                cluster_pds = wma.cluster.mask_all_clusters(
                    labeled_pd, cluster_numbers, number_of_clusters,
                    preserve_point_data=True, preserve_cell_data=True, verbose=args.verbose,
                    number_of_jobs=workers)
                if keep >= 2:
                    init_dir = work_dir / 'FiberClustering' / 'InitialClusters' / case_id
                    init_dir.mkdir(parents=True, exist_ok=True)
                    init_fnames = [str(init_dir / name) for name in atlas_cluster_names]
                    with _default_lz4_compression():
                        wma.io.write_polydatas_parallel(
                            cluster_pds, init_fnames, jobs=workers, use_threads=True)
                del labeled_pd
                labeled_pd = None
            del cluster_numbers, color, embed
        else:
            use_indexed = False
            schema_src = native_pd if use_native_slice else filtered_reg_pd
            empty_pd = _empty_like_schema(schema_src)
            cluster_pds = [_empty_like_schema(empty_pd) for _ in range(number_of_clusters)]
        del filtered_reg_pd, atlas, prepared_gpu
        session.release_spectral_atlas()
        gc.collect()
        timings['clustering'] = time.perf_counter() - t0

        # Threaded / multi-GPU outlier removal & hemisphere assessment
        _report_stage(progress, 'outlier_removal')
        t0 = time.perf_counter()
        indexed_assembly = None
        indexed_holder = None
        if use_indexed:
            labeled_geometry = wma.filter._lines_offsets_connectivity(labeled_pd)
            has_existing_hemi, existing_hemi_labels = read_mask_location_from_vtk(labeled_pd)
            (kept_by_hemi, assessed_hemi, outlier_removed,
             retained_fibers, nonempty_clusters) = _outlier_and_assess_indexed(
                cluster_line_indices, queries_15, labeled_geometry,
                has_existing_hemi, existing_hemi_labels,
                atlas_cluster_paths, atlas_cluster_names, atlas_bilateral,
                location_data, args.outlier_sigma, args.outlier_std,
                backend, workers, verbose=args.verbose,
                ref_cache=session.ref_cache, ref_lock=session.ref_lock)
            del cluster_line_indices, queries_15, labeled_geometry, existing_hemi_labels
            gc.collect()
            timings['outlier_and_hemisphere'] = time.perf_counter() - t0

            # Native-space zero-copy slice setup or legacy round-trip hardening
            t0 = time.perf_counter()
            hardening_backend = 'pure_python_affine' if is_linear_inv else 'pure_python_vtk_nonrigid'
            if use_native_slice:
                _, cluster_cell_specs, _ = wma.filter._extract_polydata_schema_and_arrays(
                    labeled_pd, preserve_point_data=False, preserve_cell_data=True)
                # Keep labeled_pd alive via indexed_holder so cluster_cell_specs NumPy views stay valid
                native_geometry = wma.filter._lines_offsets_connectivity(native_pd)
                point_specs, cell_specs, tensor_names = wma.filter._extract_polydata_schema_and_arrays(
                    native_pd, preserve_point_data=True, preserve_cell_data=True)
                active_attrs = wma.filter._extract_active_attribute_names(native_pd)
                indexed_holder = (native_pd, labeled_pd)
                del labeled_pd
                indexed_assembly = (
                    kept_by_hemi, assessed_hemi, native_geometry,
                    point_specs, cell_specs, tensor_names,
                    kept_orig_indices, cluster_cell_specs, active_attrs,
                )
            else:
                hardened_pd = wma.transform.apply_transform_to_polydata(labeled_pd, total_inv_tx)
                del labeled_pd
                gc.collect()
                hardened_geometry = wma.filter._lines_offsets_connectivity(hardened_pd)
                point_specs, cell_specs, tensor_names = wma.filter._extract_polydata_schema_and_arrays(
                    hardened_pd, preserve_point_data=True, preserve_cell_data=True)
                indexed_holder = hardened_pd
                indexed_assembly = (
                    kept_by_hemi, assessed_hemi, hardened_geometry,
                    point_specs, cell_specs, tensor_names,
                    None, (), None,
                )
            timings['hardening_and_separation'] = time.perf_counter() - t0
        else:
            del queries_15
            cleaned_pds, log_rows, outlier_removed, retained_fibers, nonempty_clusters = _outlier_and_assess_clusters(
                cluster_pds, atlas_cluster_paths, atlas_bilateral,
                location_data, args.outlier_sigma, args.outlier_std,
                backend, workers, verbose=args.verbose,
                ref_cache=session.ref_cache, ref_lock=session.ref_lock)
            del cluster_pds
            gc.collect()

            orig_ids_per_cluster = None
            if use_native_slice:
                orig_ids_per_cluster = []
                for p in cleaned_pds:
                    id_arr = p.GetCellData().GetArray('__wma_orig_line__')
                    if id_arr is not None:
                        orig_ids_per_cluster.append(vtk_to_numpy(id_arr).astype(numpy.int64).copy())
                        p.GetCellData().RemoveArray('__wma_orig_line__')
                    else:
                        orig_ids_per_cluster.append(numpy.empty(0, dtype=numpy.int64))

            if keep >= 2:
                outrem_dir = work_dir / 'FiberClustering' / 'OutlierRemovedClusters' / f'{case_id}_outlier_removed'
                outrem_dir.mkdir(parents=True, exist_ok=True)
                with _default_lz4_compression():
                    wma.io.write_polydatas_parallel(
                        cleaned_pds, [str(outrem_dir / name) for name in atlas_cluster_names],
                        jobs=workers, use_threads=True)
                with (outrem_dir / 'cluster_log.txt').open('w') as lf:
                    lf.write('cluster\t input_fibers\t output_fibers\t number_removed\t percentage_removed\t '
                             'mean_distance_before\t mean_distance_after\t mean_probability_before\t mean_probability_after\n')
                    for row in log_rows:
                        lf.write(row + '\n')
                (outrem_dir / 'cluster_location_by_hemisphere.log').write_text(
                    '<wm_assess_cluster_location_by_hemisphere.py> Done!!!')
            timings['outlier_and_hemisphere'] = time.perf_counter() - t0

            # Tiered hardening / native-space slicing + hemisphere separation
            t0 = time.perf_counter()
            separated_map = {
                'tracts_left_hemisphere': {},
                'tracts_right_hemisphere': {},
                'tracts_commissural': {},
            }

            if tier1_eligible:
                hardening_backend = 'pure_python_affine' if is_linear_inv else 'pure_python_vtk_nonrigid'
                hardened_for_save = [None] * number_of_clusters if keep >= 2 else None

                if use_native_slice and wma.filter._lines_offsets_connectivity(native_pd) is not None:
                    native_geom = wma.filter._lines_offsets_connectivity(native_pd)
                    nat_pt_specs, nat_cell_specs, nat_tensors = wma.filter._extract_polydata_schema_and_arrays(
                        native_pd, preserve_point_data=True, preserve_cell_data=True)
                    nat_active = wma.filter._extract_active_attribute_names(native_pd)
                    nat_has_hemi = any(
                        nm in ('HemisphereLocation', 'HemisphereLocataion') for nm, _ in nat_pt_specs)

                    def _slice_native_subset(orig_sub, clean_cells, sub_idx, hemi_sub):
                        extra_pts = [] if nat_has_hemi else [('HemisphereLocation', hemi_sub, numpy.float32)]
                        idx_cells = [(cn, cf, sub_idx, cd) for cn, cf, cd in clean_cells]
                        sub_pd = wma.filter._build_polydata_from_indexed_lines(
                            native_geom, orig_sub,
                            point_specs=nat_pt_specs, cell_specs=nat_cell_specs,
                            tensor_names=nat_tensors, extra_per_line_point_arrays=extra_pts,
                            indexed_cell_specs=idx_cells, active_attrs=nat_active)
                        _add_ras_space_field(sub_pd)
                        return sub_pd

                    def _harden_and_split_one(c_idx):
                        name = atlas_cluster_names[c_idx]
                        pd_clean = cleaned_pds[c_idx]
                        cleaned_pds[c_idx] = None
                        orig_ids = orig_ids_per_cluster[c_idx]
                        with SmallPages():
                            found, labels = read_mask_location_from_vtk(pd_clean)
                            if not found or (labels == 0).sum() > 1:
                                raise RuntimeError(f"Hemisphere labels missing or incomplete for {name}")
                            _, clean_cells, _ = wma.filter._extract_polydata_schema_and_arrays(
                                pd_clean, preserve_point_data=False, preserve_cell_data=True)
                            if hardened_for_save is not None:
                                all_sub = numpy.arange(len(orig_ids), dtype=numpy.int64)
                                hardened_for_save[c_idx] = _slice_native_subset(
                                    orig_ids, clean_cells, all_sub, labels)
                            for loc, folder in ((1, 'tracts_left_hemisphere'),
                                                (2, 'tracts_right_hemisphere'),
                                                (3, 'tracts_commissural')):
                                loc_sub = numpy.flatnonzero(labels == loc)
                                separated_map[folder][name] = _slice_native_subset(
                                    orig_ids[loc_sub], clean_cells, loc_sub, labels[loc_sub])
                else:
                    _tx_local = threading.local()

                    def _thread_inv_tx():
                        if workers <= 1 or isinstance(total_inv_tx, numpy.ndarray):
                            return total_inv_tx
                        tx = getattr(_tx_local, 'tx', None)
                        if tx is None:
                            tx = wma.transform.clone_transform(total_inv_tx)
                            _tx_local.tx = tx
                        return tx

                    def _harden_and_split_one(c_idx):
                        name = atlas_cluster_names[c_idx]
                        pd_clean = cleaned_pds[c_idx]
                        cleaned_pds[c_idx] = None
                        with SmallPages():
                            pd_h = wma.transform.apply_transform_to_polydata(pd_clean, _thread_inv_tx())
                            _add_ras_space_field(pd_h)
                            found, labels = read_mask_location_from_vtk(pd_h)
                            if not found or (labels == 0).sum() > 1:
                                raise RuntimeError(f"Hemisphere labels missing or incomplete for {name}")
                            left_pd, right_pd, comm_pd = split_polydata_subsets(pd_h, labels)
                        separated_map['tracts_left_hemisphere'][name] = left_pd
                        separated_map['tracts_right_hemisphere'][name] = right_pd
                        separated_map['tracts_commissural'][name] = comm_pd
                        if hardened_for_save is not None:
                            hardened_for_save[c_idx] = pd_h

                if workers > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(_harden_and_split_one, range(number_of_clusters)))
                else:
                    for idx in range(number_of_clusters):
                        _harden_and_split_one(idx)

                del cleaned_pds
                gc.collect()

                if keep >= 2 and hardened_for_save is not None:
                    tfm_dir = work_dir / 'FiberClustering' / 'TransformedClusters' / case_id
                    tfm_dir.mkdir(parents=True, exist_ok=True)
                    with _default_lz4_compression():
                        wma.io.write_polydatas_parallel(
                            hardened_for_save, [str(tfm_dir / name) for name in atlas_cluster_names],
                            jobs=workers, use_threads=True)
                    (tfm_dir / 'transform_complete.log').write_text(
                        f'Transforms completed for {number_of_clusters} files.\n')
                    del hardened_for_save

                if keep >= 1:
                    sep_dir = work_dir / 'FiberClustering' / 'SeparatedClusters'
                    with _default_lz4_compression():
                        for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
                            (sep_dir / folder).mkdir(parents=True, exist_ok=True)
                            wma.io.write_polydatas_parallel(
                                [separated_map[folder][name] for name in atlas_cluster_names],
                                [str(sep_dir / folder / name) for name in atlas_cluster_names],
                                jobs=workers, use_threads=True)
                    (sep_dir / 'hemisphere_separation_complete.log').write_text(
                        f'Hemisphere separation completed for {number_of_clusters} clusters.\n')
            else:
                outrem_work = (work_dir / 'FiberClustering' / 'OutlierRemovedClusters' / f'{case_id}_outlier_removed') \
                    if keep >= 2 else (scratch_dir / 'OutlierRemovedWork')
                if keep < 2:
                    outrem_work.mkdir(parents=True, exist_ok=True)
                    with _default_lz4_compression():
                        wma.io.write_polydatas_parallel(
                            cleaned_pds, [str(outrem_work / name) for name in atlas_cluster_names],
                            jobs=workers, use_threads=True)
                del cleaned_pds
                gc.collect()

                tfm_dir = (work_dir / 'FiberClustering' / 'TransformedClusters' / case_id) \
                    if keep >= 2 else (scratch_dir / 'TransformedClusters')
                sep_final_dir = (work_dir / 'FiberClustering' / 'SeparatedClusters') \
                    if keep >= 1 else (scratch_dir / 'SeparatedClusters')
                rig_target_dir = (scratch_dir / 'TransformedClustersPre') if args.transform else tfm_dir
                rig_split_dir = None if args.transform else sep_final_dir
                tfm_dir.mkdir(parents=True, exist_ok=True)
                rig_target_dir.mkdir(parents=True, exist_ok=True)
                sep_final_dir.mkdir(parents=True, exist_ok=True)

                if args.reg_mode == 'nonrig':
                    tmp_nonrig = scratch_dir / 'tmp_nonrig'
                    tmp_nonrig.mkdir(parents=True, exist_ok=True)
                    _invoke_slicer_hardening(
                        outrem_work, tmp_nonrig, nonrig_tfm_path, slicer_path, workers,
                        inverse=True, no_xvfb=args.no_xvfb)
                    hardening_backend = _invoke_slicer_hardening(
                        tmp_nonrig, rig_target_dir, rig_tfm_path, slicer_path, workers,
                        inverse=True, split_output_dir=rig_split_dir, no_xvfb=args.no_xvfb)
                else:
                    hardening_backend = _invoke_slicer_hardening(
                        outrem_work, rig_target_dir, rig_tfm_path, slicer_path, workers,
                        inverse=True, split_output_dir=rig_split_dir, no_xvfb=args.no_xvfb)

                if args.transform:
                    hardening_backend = _invoke_slicer_hardening(
                        rig_target_dir, tfm_dir, pre_tfm_path, slicer_path, workers,
                        inverse=True, split_output_dir=sep_final_dir, no_xvfb=args.no_xvfb)

                if keep >= 1:
                    (sep_final_dir / 'hemisphere_separation_complete.log').write_text(
                        f'Hemisphere separation completed for {number_of_clusters} clusters.\n')

                for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
                    for name in atlas_cluster_names:
                        separated_map[folder][name] = wma.io.read_polydata(str(sep_final_dir / folder / name))

            timings['hardening_and_separation'] = time.perf_counter() - t0
            native_pd = None

        # Report output stage on the calling thread before optional background handoff
        _report_stage(progress, 'output')
        gpu_used_flag = bool(wma.gpu.use_gpu())
        gpu_f32_flag = bool(wma.gpu.float32_enabled())
        compute_elapsed_before_output = time.perf_counter() - t_start

        def _finalize_output(abort_only=False):
            nonlocal indexed_assembly, indexed_holder, native_pd
            try:
                if abort_only:
                    if not args.no_atomic_publish and work_dir.exists():
                        shutil.rmtree(work_dir, ignore_errors=True)
                    return None
                t_out = time.perf_counter()
                tracts_dir = work_dir / 'AnatomicalTracts'
                tracts_dir.mkdir(parents=True, exist_ok=True)

                if indexed_assembly is not None:
                    (kept_by_hemi, assessed_hemi, src_geometry,
                     point_specs, cell_specs, tensor_names,
                     orig_map, cluster_cells, active_attrs) = indexed_assembly

                    def _run_tract(task):
                        out_name, folder, members = task
                        member_lines = [kept_by_hemi[folder][m] for m in members]
                        nonempty_lines = [arr for arr in member_lines if len(arr) > 0]
                        all_lines = numpy.concatenate(nonempty_lines) if nonempty_lines else numpy.empty(0, dtype=numpy.int64)
                        cluster_idx_per_line = (
                            numpy.concatenate([
                                numpy.full(len(arr), m_idx, dtype=numpy.int32)
                                for m_idx, arr in enumerate(member_lines) if len(arr) > 0
                            ])
                            if all_lines.size else numpy.empty(0, dtype=numpy.int32)
                        )
                        extra_arrays = []
                        if assessed_hemi is not None:
                            hemi_vals = (assessed_hemi[all_lines]
                                         if all_lines.size else numpy.empty(0, dtype=numpy.float32))
                            extra_arrays.append(('HemisphereLocation', hemi_vals, numpy.float32))
                        extra_arrays.append(('cluster_idx', cluster_idx_per_line, numpy.int32))
                        slice_lines = orig_map[all_lines] if orig_map is not None else all_lines
                        idx_cells = [(cn, cf, all_lines, cd) for cn, cf, cd in cluster_cells]
                        n_lines, n_pts = _assemble_single_tract(
                            None, tracts_dir / out_name,
                            indexed_source=(
                                src_geometry, slice_lines, point_specs,
                                cell_specs, tensor_names, extra_arrays,
                                idx_cells, active_attrs,
                            ),
                        )
                        return out_name, n_lines, n_pts
                else:
                    def _run_tract(task):
                        out_name, folder, members = task
                        member_pds = [separated_map[folder][m] for m in members]
                        n_lines, n_pts = _assemble_single_tract(member_pds, tracts_dir / out_name)
                        return out_name, n_lines, n_pts

                if workers > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        tract_results = list(pool.map(_run_tract, tract_tasks))
                else:
                    tract_results = [_run_tract(t) for t in tract_tasks]

                indexed_assembly = None
                indexed_holder = None
                native_pd = None
                gc.collect()

                if any(not (tracts_dir / out_name).is_file() for out_name, _, _ in tract_results):
                    raise RuntimeError('Anatomical tract outputs are incomplete.')
                (tracts_dir / 'anatomical_tracts_complete.log').write_text(
                    f'Anatomical tract appending completed for {len(tract_results)} files.\n')
                out_elapsed = time.perf_counter() - t_out
                timings['tract_assembly'] = out_elapsed
                timings['total'] = (
                    compute_elapsed_before_output + out_elapsed
                    if preloaded is None
                    else timings.get('load_input', 0.0) + compute_elapsed_before_output + out_elapsed
                )

                qc_summary = {
                    'case_id': case_id,
                    'input_file': str(input_path),
                    'atlas_dir': str(atlas_base),
                    'atlas_family': resolved_atlas.family,
                    'reg_mode': args.reg_mode,
                    'fiber_length_mm': float(args.fiber_length),
                    'fiber_length_max_mm': float(args.fiber_length_max),
                    'hardening_backend': hardening_backend,
                    'has_tensor_arrays': bool(has_tensors),
                    'gpu_used': gpu_used_flag,
                    'gpu_float32': gpu_f32_flag,
                    'input_fibers': input_fibers,
                    'registered_fibers': registered_fibers,
                    'filtered_fibers': filtered_fibers,
                    'excluded_short_fibers': excluded_short_fibers,
                    'total_clusters': number_of_clusters,
                    'nonempty_clusters': nonempty_clusters,
                    'outlier_removed_fibers': outlier_removed,
                    'retained_clustered_fibers': retained_fibers,
                    'anatomical_tracts_expected': len(tract_tasks),
                    'anatomical_tracts_written': len(tract_results),
                    'tracts': {
                        name: {'fibers': n_lines, 'points': n_pts}
                        for name, n_lines, n_pts in tract_results
                    },
                    'stage_timings_s': {k: round(v, 6) for k, v in timings.items()},
                }
                (work_dir / 'qc_summary.json').write_text(
                    json.dumps(qc_summary, indent=2) + '\n', encoding='utf-8')

                if not args.no_atomic_publish:
                    if final_dir.exists() and not any(final_dir.iterdir()):
                        final_dir.rmdir()
                    os.replace(str(work_dir), str(final_dir))
                return final_dir, qc_summary
            except BaseException:
                if not args.no_atomic_publish and work_dir.exists():
                    shutil.rmtree(work_dir, ignore_errors=True)
                raise
            finally:
                shutil.rmtree(scratch_dir, ignore_errors=True)
                if staging_key is not None:
                    with _ACTIVE_STAGING_LOCK:
                        _ACTIVE_STAGING.discard(staging_key)

        handed_off = True
        if defer_finalize:
            return _finalize_output
        return _finalize_output()
    except BaseException:
        if not handed_off:
            shutil.rmtree(scratch_dir, ignore_errors=True)
            if not args.no_atomic_publish and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            if staging_key is not None:
                with _ACTIVE_STAGING_LOCK:
                    _ACTIVE_STAGING.discard(staging_key)
        raise


_ORIG_RUN_SUBJECT = _run_subject


def _batch_summary(atlas_dir, atlas_family, reg_mode, total, succeeded, failed, skipped,
                   batch_start, records):
    """Return the ``batch_qc_summary.json`` payload (key order is part of the file format)."""
    return {
        'atlas_dir': str(atlas_dir),
        'atlas_family': atlas_family,
        'reg_mode': reg_mode,
        'total_subjects': total,
        'succeeded_subjects': succeeded,
        'failed_subjects': failed,
        'skipped_subjects': skipped,
        'total_wall_seconds': round(time.perf_counter() - batch_start, 6),
        'subjects': records,
    }


def _run_batch_loop(input_paths, output_root, run_one, *, atlas_dir, atlas_family, reg_mode,
                    continue_on_error, skip_existing, async_run_one=None):
    """Run ``run_one(case_id, path) -> (output_dir, qc_summary, result)`` per subject.

    When ``async_run_one(case_id, path, preloaded) -> finalize_fn`` is given and
    more than one subject is queued, runs a 3-stage pipeline overlapping next-subject
    input prefetching (Stage 1), calling-thread registration/clustering/outlier compute
    (Stage 2), and previous-subject tract compression & atomic publish (Stage 3), while
    keeping all ``progress`` callbacks on the calling thread and ``records`` in input order.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    batch_start = time.perf_counter()
    records = []
    results = []
    errors = {}
    succeeded = 0
    failed = 0
    skipped = 0

    use_async = (
        async_run_one is not None
        and _async_batch_enabled()
        and len(input_paths) > 1
    )

    if not use_async:
        for idx, (case_id, subj_path) in enumerate(input_paths, start=1):
            subj_start = time.perf_counter()
            try:
                if skip_existing:
                    qc = _completed_subject_qc(output_root, case_id, atlas_family, reg_mode)
                    if qc is not None:
                        skipped += 1
                        records.append(_skipped_record(idx, case_id, subj_path, output_root, qc))
                        continue
                out_dir, qc, res = run_one(case_id, subj_path)
                succeeded += 1
                results.append(res)
                records.append({
                    'index': idx,
                    'case_id': case_id,
                    'input_file': str(subj_path),
                    'output_dir': str(out_dir),
                    'status': 'ok',
                    'total_seconds': round(time.perf_counter() - subj_start, 6),
                    'retained_clustered_fibers': qc['retained_clustered_fibers'],
                    'stage_timings_s': qc['stage_timings_s'],
                })
            except Exception as exc:
                failed += 1
                err_msg = f'{type(exc).__name__}: {exc}'
                errors[case_id] = err_msg
                records.append({
                    'index': idx,
                    'case_id': case_id,
                    'input_file': str(subj_path),
                    'status': 'failed',
                    'total_seconds': round(time.perf_counter() - subj_start, 6),
                    'error': err_msg,
                })
                if not continue_on_error:
                    _write_batch_summary(output_root, _batch_summary(
                        atlas_dir, atlas_family, reg_mode,
                        len(input_paths), succeeded, failed, skipped, batch_start, records))
                    raise
            except BaseException as exc:
                records.append({
                    'index': idx,
                    'case_id': case_id,
                    'input_file': str(subj_path),
                    'status': 'interrupted',
                    'total_seconds': round(time.perf_counter() - subj_start, 6),
                    'error': f'{type(exc).__name__}: {exc}',
                })
                try:
                    _write_batch_summary(output_root, _batch_summary(
                        atlas_dir, atlas_family, reg_mode,
                        len(input_paths), succeeded, failed, skipped, batch_start, records))
                except Exception as write_exc:  # the stop request must go on, not this error
                    print(f'[wma] could not write batch_qc_summary.json: {write_exc}',
                          file=sys.stderr)
                raise
            finally:
                gc.collect()
    else:
        reader_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wma-org-prefetch')
        writer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wma-org-publish')
        prefetched_pos = None
        prefetch_future = None
        pending_write = None

        def _needs_read(pos):
            if not skip_existing:
                return True
            cid_cand, _ = input_paths[pos]
            try:
                return _completed_subject_qc(output_root, cid_cand, atlas_family, reg_mode) is None
            except Exception:
                return False

        def _schedule_next_prefetch(start_pos):
            nonlocal prefetched_pos, prefetch_future
            if prefetch_future is not None:
                return
            for cand_pos in range(start_pos, len(input_paths)):
                if _needs_read(cand_pos):
                    prefetched_pos = cand_pos
                    prefetch_future = reader_pool.submit(
                        _prefetch_input_polydata, input_paths[cand_pos][1])
                    return

        def _drain_pending_write():
            nonlocal pending_write, succeeded, failed
            if pending_write is None:
                return
            p_idx, p_cid, p_path, p_start, w_fut = pending_write
            pending_write = None
            try:
                out_dir, qc, res = w_fut.result()
                succeeded += 1
                results.append(res)
                records.append({
                    'index': p_idx,
                    'case_id': p_cid,
                    'input_file': str(p_path),
                    'output_dir': str(out_dir),
                    'status': 'ok',
                    'total_seconds': round(time.perf_counter() - p_start, 6),
                    'retained_clustered_fibers': qc['retained_clustered_fibers'],
                    'stage_timings_s': qc['stage_timings_s'],
                })
            except Exception as w_exc:
                failed += 1
                err_msg = f'{type(w_exc).__name__}: {w_exc}'
                errors[p_cid] = err_msg
                records.append({
                    'index': p_idx,
                    'case_id': p_cid,
                    'input_file': str(p_path),
                    'status': 'failed',
                    'total_seconds': round(time.perf_counter() - p_start, 6),
                    'error': err_msg,
                })
                if not continue_on_error:
                    _write_batch_summary(output_root, _batch_summary(
                        atlas_dir, atlas_family, reg_mode,
                        len(input_paths), succeeded, failed, skipped, batch_start, records))
                    raise

        try:
            _schedule_next_prefetch(0)
            for pos, (case_id, subj_path) in enumerate(input_paths):
                idx = pos + 1
                subj_start = time.perf_counter()
                try:
                    if skip_existing:
                        qc = _completed_subject_qc(output_root, case_id, atlas_family, reg_mode)
                        if qc is not None:
                            _drain_pending_write()
                            skipped += 1
                            records.append(_skipped_record(idx, case_id, subj_path, output_root, qc))
                            continue

                    preloaded = None
                    if prefetched_pos == pos and prefetch_future is not None:
                        preloaded = prefetch_future.result()
                        prefetched_pos = None
                        prefetch_future = None
                    _schedule_next_prefetch(pos + 1)

                    finalize_fn = async_run_one(case_id, subj_path, preloaded)
                    preloaded = None
                except Exception as exc:
                    _drain_pending_write()
                    failed += 1
                    err_msg = f'{type(exc).__name__}: {exc}'
                    errors[case_id] = err_msg
                    records.append({
                        'index': idx,
                        'case_id': case_id,
                        'input_file': str(subj_path),
                        'status': 'failed',
                        'total_seconds': round(time.perf_counter() - subj_start, 6),
                        'error': err_msg,
                    })
                    if not continue_on_error:
                        _write_batch_summary(output_root, _batch_summary(
                            atlas_dir, atlas_family, reg_mode,
                            len(input_paths), succeeded, failed, skipped, batch_start, records))
                        raise
                    continue
                except BaseException as exc:
                    try:
                        _drain_pending_write()
                    except Exception:
                        pass
                    records.append({
                        'index': idx,
                        'case_id': case_id,
                        'input_file': str(subj_path),
                        'status': 'interrupted',
                        'total_seconds': round(time.perf_counter() - subj_start, 6),
                        'error': f'{type(exc).__name__}: {exc}',
                    })
                    try:
                        _write_batch_summary(output_root, _batch_summary(
                            atlas_dir, atlas_family, reg_mode,
                            len(input_paths), succeeded, failed, skipped, batch_start, records))
                    except Exception as write_exc:
                        print(f'[wma] could not write batch_qc_summary.json: {write_exc}',
                              file=sys.stderr)
                    raise

                # Drain previous subject's Stage-3 write before submitting this subject's Stage-3 write
                try:
                    _drain_pending_write()
                except BaseException:
                    finalize_fn(abort_only=True)
                    raise
                pending_write = (idx, case_id, subj_path, subj_start, writer_pool.submit(finalize_fn))

            _drain_pending_write()
        finally:
            if pending_write is not None:
                try:
                    pending_write[4].result()
                except BaseException:
                    pass
            reader_pool.shutdown(wait=True)
            writer_pool.shutdown(wait=True)
            gc.collect()

    batch_summary = _batch_summary(atlas_dir, atlas_family, reg_mode,
                                   len(input_paths), succeeded, failed, skipped, batch_start, records)
    summary_path = _write_batch_summary(output_root, batch_summary)
    return batch_summary, summary_path, results, errors, failed


def _write_batch_summary(output_root, batch_summary):
    summary_path = Path(output_root) / 'batch_qc_summary.json'
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                'w', dir=str(output_root), suffix='.json',
                delete=False, encoding='utf-8') as fh:
            tmp_path = fh.name
            fh.write(json.dumps(batch_summary, indent=2) + '\n')
        os.replace(tmp_path, str(summary_path))
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return summary_path


@contextlib.contextmanager
def _scoped_sdk_gpu_config(cfg):
    """Temporarily apply ``ORGConfig`` GPU overrides and restore global state."""
    gpu_cfg = wma.gpu.config
    prev_requested = gpu_cfg.requested
    prev_float32 = gpu_cfg.float32
    prev_strict = gpu_cfg.strict
    prev_devices = list(gpu_cfg.devices) if gpu_cfg.devices is not None else None
    prev_device_index = gpu_cfg.device_index
    try:
        if cfg.gpu is not None:
            wma.gpu.set_gpu(cfg.gpu)
        if cfg.gpu_float32 is not None:
            wma.gpu.set_float32(bool(cfg.gpu_float32))
        if cfg.gpu_strict is not None:
            wma.gpu.set_strict(bool(cfg.gpu_strict))
        if cfg.gpu_devices is not None:
            if isinstance(cfg.gpu_devices, (list, tuple)):
                devices_arg = ','.join(str(int(d)) for d in cfg.gpu_devices)
            else:
                devices_arg = str(cfg.gpu_devices)
            wma.gpu.set_devices(devices_arg)
        yield
    finally:
        gpu_cfg.requested = prev_requested
        gpu_cfg.float32 = prev_float32
        gpu_cfg.strict = prev_strict
        gpu_cfg.devices = prev_devices
        gpu_cfg.device_index = prev_device_index


@dataclass
class ORGConfig:
    """Configuration for ``ORGParcellationPipeline``."""

    atlas_dir: PathLikeStr
    atlas_family: AtlasFamily = 'auto'
    reg_mode: RegMode = 'rig'
    fiber_length: float = 40.0
    fiber_length_max: float = 260.0
    jobs: int = 1
    keep_intermediates: KeepIntermediates = 0
    atomic_publish: bool = True
    slicer: Optional[PathLikeStr] = None
    no_xvfb: bool = False
    outlier_std: float = 2.0
    outlier_sigma: float = 20.0
    gpu: Optional[Union[bool, str]] = None
    gpu_float32: Optional[bool] = None
    gpu_devices: Optional[Union[str, Sequence[int]]] = None
    gpu_strict: Optional[bool] = None
    nonrigid_analytic_grad: Optional[bool] = None
    verbose: bool = False

    def __post_init__(self):
        if self.atlas_dir is None:
            raise ValueError('atlas_dir is required')
        self.atlas_dir = Path(self.atlas_dir)
        if self.atlas_family not in ('auto', 'org', 'east-west', 'naba'):
            raise ValueError(f'Unsupported atlas_family: {self.atlas_family!r}')
        if self.reg_mode not in ('rig', 'nonrig'):
            raise ValueError(f'Unsupported reg_mode: {self.reg_mode!r}')
        if int(self.keep_intermediates) not in (0, 1, 2):
            raise ValueError(f'keep_intermediates must be 0, 1, or 2 (got {self.keep_intermediates!r})')
        self.keep_intermediates = int(self.keep_intermediates)
        self.fiber_length = float(self.fiber_length)
        self.fiber_length_max = float(self.fiber_length_max)
        self.outlier_std = float(self.outlier_std)
        self.outlier_sigma = float(self.outlier_sigma)
        if self.nonrigid_analytic_grad is not None:
            self.nonrigid_analytic_grad = bool(self.nonrigid_analytic_grad)

    def _to_namespace(self, output_dir=None, transform=None, continue_on_error=False):
        return types.SimpleNamespace(
            atlas=str(self.atlas_dir),
            atlas_family=self.atlas_family,
            reg_mode=self.reg_mode,
            fiber_length=self.fiber_length,
            fiber_length_max=self.fiber_length_max,
            jobs=self.jobs,
            keep_intermediates=self.keep_intermediates,
            no_atomic_publish=not self.atomic_publish,
            slicer=str(self.slicer) if self.slicer is not None else None,
            no_xvfb=bool(self.no_xvfb),
            outlier_std=self.outlier_std,
            outlier_sigma=self.outlier_sigma,
            nonrigid_analytic_grad=self.nonrigid_analytic_grad,
            verbose=bool(self.verbose),
            output=str(output_dir) if output_dir is not None else None,
            transform=str(transform) if transform is not None else None,
            continue_on_error=bool(continue_on_error),
        )


@dataclass
class SubjectResult:
    """Outputs and QC metrics for a single parcellated subject."""

    case_id: str
    input_path: Path
    output_dir: Path
    qc_summary: QCSummary
    tracts_dir: Path
    tract_paths: Dict[str, Path]

    def load_tract(self, name: str) -> Any:
        """Load an anatomical tract ``vtkPolyData`` by name (with or without ``.vtp``)."""
        key = name if name in self.tract_paths else f'{name}.vtp'
        if key not in self.tract_paths:
            raise KeyError(f'Tract {name!r} not found in {self.tracts_dir}')
        return wma.io.read_polydata(str(self.tract_paths[key]))

    def load_all_tracts(self, nonempty_only: bool = False) -> Dict[str, Any]:
        """Load all output anatomical tracts as a ``{filename: vtkPolyData}`` dict."""
        loaded = {}
        tract_stats = self.qc_summary.get('tracts', {})
        for fname, path in self.tract_paths.items():
            if nonempty_only and tract_stats.get(fname, {}).get('fibers', 0) <= 0:
                continue
            loaded[fname] = wma.io.read_polydata(str(path))
        return loaded


@dataclass
class BatchResult:
    """Aggregated outputs and status for a multi-subject batch parcellation run."""

    output_root: Path
    summary: BatchQCSummary
    results: List[SubjectResult]
    errors: Dict[str, str]
    summary_path: Path

    @property
    def total(self) -> int:
        return int(self.summary.get('total_subjects', len(self.results) + len(self.errors)))

    @property
    def succeeded(self) -> int:
        return int(self.summary.get('succeeded_subjects', len(self.results)))

    @property
    def failed(self) -> int:
        return int(self.summary.get('failed_subjects', len(self.errors)))


def _normalize_batch_inputs(inputs):
    if isinstance(inputs, (str, os.PathLike)):
        raw = Path(inputs)
        if raw.is_dir():
            ns = types.SimpleNamespace(input=None, input_dir=str(raw), input_list=None)
            _, pairs = _discover_inputs(ns)
            return pairs
        if raw.is_file():
            if raw.suffix.lower() in ('.vtp', '.vtk'):
                return [(os.path.splitext(raw.name)[0], raw.resolve())]
            ns = types.SimpleNamespace(input=None, input_dir=None, input_list=str(raw))
            _, pairs = _discover_inputs(ns)
            return pairs
        raise FileNotFoundError(f'Batch input path does not exist: {raw.resolve()}')

    pairs = []
    for item in inputs:
        if isinstance(item, tuple) and len(item) == 2:
            cid, path_obj = item
            p = Path(path_obj).resolve()
            if not p.is_file():
                raise FileNotFoundError(f'Input tractography file does not exist: {p}')
            pairs.append((str(cid), p))
        else:
            p = Path(item).resolve()
            if not p.is_file():
                raise FileNotFoundError(f'Input tractography file does not exist: {p}')
            pairs.append((os.path.splitext(p.name)[0], p))
    if not pairs:
        raise ValueError('inputs must contain at least one tractography file')

    seen = {}
    for cid, p in pairs:
        _validate_case_id(cid)
        if cid in seen:
            raise ValueError(f'Duplicate case_id {cid!r} in batch inputs: {seen[cid]} and {p}')
        seen[cid] = p
    return pairs


class ORGParcellationPipeline:
    """Reusable ORG / multi-atlas parcellation pipeline with persistent atlas state.

    Keeping a pipeline instance open (ideally with a ``with`` block) reuses the
    loaded registration atlas, spectral atlas, GPU-resident atlas tensors, and
    per-cluster outlier caches across repeated ``run()`` and ``run_batch()`` calls.
    """

    def __init__(
        self,
        atlas_dir: Optional[PathLikeStr] = None,
        *,
        config: Optional[ORGConfig] = None,
        keep_resident: bool = True,
        atlas_family: AtlasFamily = 'auto',
        reg_mode: RegMode = 'rig',
        fiber_length: float = 40.0,
        fiber_length_max: float = 260.0,
        jobs: int = 1,
        keep_intermediates: KeepIntermediates = 0,
        atomic_publish: bool = True,
        slicer: Optional[PathLikeStr] = None,
        no_xvfb: bool = False,
        outlier_std: float = 2.0,
        outlier_sigma: float = 20.0,
        gpu: Optional[Union[bool, str]] = None,
        gpu_float32: Optional[bool] = None,
        gpu_devices: Optional[Union[str, Sequence[int]]] = None,
        gpu_strict: Optional[bool] = None,
        nonrigid_analytic_grad: Optional[bool] = None,
        verbose: bool = False,
    ) -> None:
        if config is not None:
            if atlas_dir is not None:
                raise ValueError('Specify either atlas_dir or config, not both')
            self.config = config
        else:
            self.config = ORGConfig(
                atlas_dir=atlas_dir,
                atlas_family=atlas_family,
                reg_mode=reg_mode,
                fiber_length=fiber_length,
                fiber_length_max=fiber_length_max,
                jobs=jobs,
                keep_intermediates=keep_intermediates,
                atomic_publish=atomic_publish,
                slicer=slicer,
                no_xvfb=no_xvfb,
                outlier_std=outlier_std,
                outlier_sigma=outlier_sigma,
                gpu=gpu,
                gpu_float32=gpu_float32,
                gpu_devices=gpu_devices,
                gpu_strict=gpu_strict,
                nonrigid_analytic_grad=nonrigid_analytic_grad,
                verbose=verbose,
            )
        self._workers = _effective_workers(self.config.jobs)
        self._slicer_path = resolve_slicer_executable(
            str(self.config.slicer) if self.config.slicer is not None else None
        )
        self._session = _AtlasSession(
            self.config._to_namespace(), keep_resident=bool(keep_resident)
        )
        self._closed = False

    @property
    def atlas_family(self):
        return self._session.resolved_atlas.family

    @property
    def atlas_dir(self):
        return self._session.atlas_base

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError('ORGParcellationPipeline is closed')

    def _run_config(self, overrides):
        """Return ``(config, workers)`` for one run: ``self.config`` with the
        non-None ``overrides`` replaced. ``self.config`` itself is not changed."""
        changes = {name: value for name, value in overrides.items() if value is not None}
        if not changes:
            return self.config, self._workers
        cfg = _dc_replace(self.config, **changes)  # runs ORGConfig's checks again
        workers = _effective_workers(cfg.jobs) if 'jobs' in changes else self._workers
        return cfg, workers

    def run(
        self,
        input_file: PathLikeStr,
        output_dir: PathLikeStr,
        *,
        case_id: Optional[str] = None,
        transform: Optional[PathLikeStr] = None,
        progress: Optional[Callable[[str], None]] = None,
        jobs: Optional[int] = None,
        verbose: Optional[bool] = None,
        keep_intermediates: Optional[KeepIntermediates] = None,
        reg_mode: Optional[RegMode] = None,
        fiber_length: Optional[float] = None,
        fiber_length_max: Optional[float] = None,
        outlier_std: Optional[float] = None,
        outlier_sigma: Optional[float] = None,
        nonrigid_analytic_grad: Optional[bool] = None,
    ) -> SubjectResult:
        """Run parcellation on a single subject tractogram (``.vtp`` or ``.vtk``).

        ``progress``, if given, is called with each name in ``PIPELINE_STAGES``
        as that stage starts, on the calling thread. An ``Exception`` it raises is
        printed and ignored. A ``BaseException`` that is not an ``Exception`` (a
        caller's stop request) stops the run at that stage: the staging directory
        is removed, nothing is published, and the exception goes on.

        ``jobs``, ``verbose``, ``keep_intermediates``, ``reg_mode``,
        ``fiber_length``, ``fiber_length_max``, ``outlier_std`` and
        ``outlier_sigma`` override the pipeline's setting for this run only
        (``None`` keeps it). The resident atlas is reused either way; a run
        with another ``outlier_sigma`` than the last reloads the outlier references.
        GPU settings are fixed per pipeline.
        """
        self._ensure_open()
        cfg, workers = self._run_config(dict(
            jobs=jobs, verbose=verbose, keep_intermediates=keep_intermediates,
            reg_mode=reg_mode, fiber_length=fiber_length, fiber_length_max=fiber_length_max,
            outlier_std=outlier_std, outlier_sigma=outlier_sigma,
            nonrigid_analytic_grad=nonrigid_analytic_grad))
        input_path = Path(input_file).resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f'Input tractography file does not exist: {input_path}')
        resolved_case_id = _validate_case_id(
            str(case_id) if case_id is not None else os.path.splitext(input_path.name)[0],
            output_dir,
        )
        ns = cfg._to_namespace(output_dir=output_dir, transform=transform)
        with _scoped_sdk_gpu_config(cfg):
            final_dir, qc = _run_subject(
                resolved_case_id, input_path, ns, self._session, workers, self._slicer_path,
                progress=progress,
            )
        tracts_dir = final_dir / 'AnatomicalTracts'
        tract_paths = {name: tracts_dir / name for name in qc.get('tracts', {})}
        return SubjectResult(
            case_id=resolved_case_id,
            input_path=input_path,
            output_dir=final_dir,
            qc_summary=qc,
            tracts_dir=tracts_dir,
            tract_paths=tract_paths,
        )

    def run_batch(
        self,
        inputs: Union[PathLikeStr, Iterable[Union[PathLikeStr, Tuple[str, PathLikeStr]]]],
        output_dir: PathLikeStr,
        *,
        transform: Optional[PathLikeStr] = None,
        continue_on_error: bool = False,
        skip_existing: bool = False,
        progress: Optional[Callable[[str, str], None]] = None,
        jobs: Optional[int] = None,
        verbose: Optional[bool] = None,
        keep_intermediates: Optional[KeepIntermediates] = None,
        reg_mode: Optional[RegMode] = None,
        fiber_length: Optional[float] = None,
        fiber_length_max: Optional[float] = None,
        outlier_std: Optional[float] = None,
        outlier_sigma: Optional[float] = None,
        nonrigid_analytic_grad: Optional[bool] = None,
    ) -> BatchResult:
        """Run parcellation across multiple subjects while reusing resident atlas state.

        With ``skip_existing=True``, a subject whose output is already complete
        (``qc_summary.json`` and ``anatomical_tracts_complete.log``) is not rerun;
        it is recorded with ``status: 'skipped'``. A complete output made with a
        different atlas family or registration mode counts as a failure.

        ``progress``, if given, is called as ``progress(case_id, stage)`` at the
        start of each stage of each subject that runs (see ``run()``). The
        setting overrides apply to every subject of this batch (see ``run()``).
        """
        self._ensure_open()
        overrides = dict(
            jobs=jobs, verbose=verbose, keep_intermediates=keep_intermediates,
            reg_mode=reg_mode, fiber_length=fiber_length, fiber_length_max=fiber_length_max,
            outlier_std=outlier_std, outlier_sigma=outlier_sigma,
            nonrigid_analytic_grad=nonrigid_analytic_grad)
        cfg, workers = self._run_config(overrides)  # checks the overrides before any subject runs
        input_paths = _normalize_batch_inputs(inputs)
        output_root = Path(output_dir).resolve()

        def run_one(case_id, subj_path):
            subject_progress = None
            if progress is not None:
                def subject_progress(stage):
                    progress(case_id, stage)
            res = self.run(subj_path, output_root, case_id=case_id, transform=transform,
                           progress=subject_progress, **overrides)
            return res.output_dir, res.qc_summary, res

        def async_run_one(case_id, subj_path, preloaded):
            self._ensure_open()
            in_path = Path(subj_path).resolve()
            if not in_path.is_file():
                raise FileNotFoundError(f'Input tractography file does not exist: {in_path}')
            resolved_cid = _validate_case_id(str(case_id), output_root)
            subject_progress = None
            if progress is not None:
                def subject_progress(stage):
                    progress(resolved_cid, stage)
            ns = cfg._to_namespace(output_dir=output_root, transform=transform)
            with _scoped_sdk_gpu_config(cfg):
                finalize_subject = _run_subject(
                    resolved_cid, in_path, ns, self._session, workers, self._slicer_path,
                    progress=subject_progress, preloaded=preloaded, defer_finalize=True,
                )

            def _complete(abort_only=False):
                if abort_only:
                    return finalize_subject(abort_only=True)
                final_dir, qc = finalize_subject()
                tracts_dir = final_dir / 'AnatomicalTracts'
                tract_paths = {name: tracts_dir / name for name in qc.get('tracts', {})}
                res = SubjectResult(
                    case_id=resolved_cid,
                    input_path=in_path,
                    output_dir=final_dir,
                    qc_summary=qc,
                    tracts_dir=tracts_dir,
                    tract_paths=tract_paths,
                )
                return final_dir, qc, res

            return _complete

        batch_summary, summary_path, results, errors, _ = _run_batch_loop(
            input_paths, output_root, run_one,
            atlas_dir=self._session.atlas_base, atlas_family=self._session.resolved_atlas.family,
            reg_mode=cfg.reg_mode, continue_on_error=continue_on_error,
            skip_existing=skip_existing,
            async_run_one=(async_run_one if _run_subject is _ORIG_RUN_SUBJECT else None))
        return BatchResult(
            output_root=output_root,
            summary=batch_summary,
            results=results,
            errors=errors,
            summary_path=summary_path,
        )

    def close(self):
        if not self._closed:
            self._session.close()
            self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def parcellate_subject(
    input_file: PathLikeStr,
    output_dir: PathLikeStr,
    atlas_dir: PathLikeStr,
    *,
    case_id: Optional[str] = None,
    transform: Optional[PathLikeStr] = None,
    **kwargs: Any,
) -> SubjectResult:
    """Convenience wrapper to parcellate a single subject and release resources."""
    with ORGParcellationPipeline(atlas_dir, keep_resident=False, **kwargs) as pipe:
        return pipe.run(input_file, output_dir, case_id=case_id, transform=transform)


def parcellate_batch(
    inputs: Union[PathLikeStr, Iterable[Union[PathLikeStr, Tuple[str, PathLikeStr]]]],
    output_dir: PathLikeStr,
    atlas_dir: PathLikeStr,
    *,
    transform: Optional[PathLikeStr] = None,
    continue_on_error: bool = False,
    skip_existing: bool = False,
    **kwargs: Any,
) -> BatchResult:
    """Convenience wrapper to parcellate a batch of subjects with resident atlas reuse."""
    with ORGParcellationPipeline(atlas_dir, keep_resident=True, **kwargs) as pipe:
        return pipe.run_batch(
            inputs, output_dir, transform=transform, continue_on_error=continue_on_error,
            skip_existing=skip_existing,
        )


def _run_pipeline_with_status(args):
    is_batch, input_paths = _discover_inputs(args)
    wma.gpu.apply_gpu_arguments(args)
    workers = _effective_workers(args.jobs)
    slicer_path = resolve_slicer_executable(args.slicer)
    output_root = Path(args.output).resolve()

    with _AtlasSession(args, keep_resident=is_batch) as session:
        if not is_batch:
            case_id, subj_path = input_paths[0]
            final_dir, _ = _run_subject(case_id, subj_path, args, session, workers, slicer_path)
            return final_dir, 0

        def run_one(case_id, subj_path):
            final_dir, qc = _run_subject(case_id, subj_path, args, session, workers, slicer_path)
            return final_dir, qc, None

        def async_run_one(case_id, subj_path, preloaded):
            finalize_subject = _run_subject(
                case_id, subj_path, args, session, workers, slicer_path,
                preloaded=preloaded, defer_finalize=True,
            )

            def _complete(abort_only=False):
                if abort_only:
                    return finalize_subject(abort_only=True)
                final_dir, qc = finalize_subject()
                return final_dir, qc, None

            return _complete

        _, _, _, _, failed = _run_batch_loop(
            input_paths, output_root, run_one,
            atlas_dir=session.atlas_base, atlas_family=session.resolved_atlas.family,
            reg_mode=args.reg_mode, continue_on_error=args.continue_on_error,
            skip_existing=getattr(args, 'skip_existing', False),
            async_run_one=(async_run_one if _run_subject is _ORIG_RUN_SUBJECT else None))
        return output_root, failed


def run_pipeline(args):
    result_path, _ = _run_pipeline_with_status(args)
    return result_path


def main(argv=None):
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _, failed = _run_pipeline_with_status(args)
    if failed:
        sys.exit(1)
