#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import contextlib
import threading
import time

_ENTRY_TIME = time.perf_counter()
_ENTRY_MONOTONIC = time.monotonic()

import slicer
import vtk
import os
import glob
import json
import shutil
import sys
from pathlib import Path

_WMA = None
_HEMISPHERE = None
_TIMINGS = {}
_PROFILE_OUTPUT = None
_FILE_COUNT = 0
_HARDENING_BACKEND = 'slicer_fiber_bundle'


def _timed(name, function, *args):
    started = time.perf_counter()
    try:
        return function(*args)
    finally:
        item = _TIMINGS.setdefault(name, {'seconds': 0., 'calls': 0})
        item['seconds'] += time.perf_counter() - started
        item['calls'] += 1


def _prepare_split_modules():
    # Slicer's own Python has numpy and vtk but often not joblib: import only
    # modules that need no more (not the wm_separate_clusters_by_hemisphere script).
    global _WMA, _HEMISPHERE
    if _WMA is None:
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        import whitematteranalysis as wma
        from whitematteranalysis import _hemisphere
        _WMA, _HEMISPHERE = wma, _hemisphere
    return _WMA, _HEMISPHERE


def _prepare_native_modules():
    # The launcher skips GUI module discovery. Use the paths supplied by Slicer
    # and its installed extensions rather than version/platform-specific paths.
    for path in slicer.app.moduleManager().factoryManager().searchPaths:
        if path not in sys.path:
            sys.path.append(path)
    from vtkSlicerTransformsModuleLogicPython import vtkSlicerTransformLogic
    try:
        from vtkSlicerTractographyDisplayModuleLogicPython import vtkSlicerFiberBundleLogic
    except ImportError:
        return None, vtkSlicerTransformLogic()
    fiber_logic = vtkSlicerFiberBundleLogic()
    fiber_logic.SetMRMLScene(slicer.mrmlScene)
    return fiber_logic, vtkSlicerTransformLogic()


def _tensor_data_arrays(polydata):
    # Same rule and message as whitematteranalysis.transform.tensor_data_arrays,
    # kept here so a run without split does not import whitematteranalysis.
    names = []
    for data in (polydata.GetPointData(), polydata.GetCellData()):
        if data is None:
            continue
        tensors = data.GetTensors()
        if tensors is not None:
            names.append(tensors.GetName() or '(active tensors)')
        for idx in range(data.GetNumberOfArrays()):
            arr = data.GetAbstractArray(idx)
            if (arr is not None and isinstance(arr, vtk.vtkDataArray)
                    and arr.GetNumberOfComponents() == 9 and arr is not tensors):
                names.append(arr.GetName() or '(unnamed)')
    return names


_TENSOR_DATA_MESSAGE = ('{path} has tensor data ({names}). ' + '3D Slicer hardening moves the points but keeps tensor values as they are (measured with Slicer 5.10 and SlicerDMRI), so the hardened file would have wrong tensors. Pure-Python hardening rotates them (--pure-python, or auto when it reads the transform); or pass --drop-tensors to leave them out of the outputs.')


def _drop_tensor_data(polydata):
    # Same as whitematteranalysis.transform.drop_tensor_data.
    names = []
    for data in (polydata.GetPointData(), polydata.GetCellData()):
        if data is None:
            continue
        tensors = data.GetTensors()
        removed = []
        for idx in reversed(range(data.GetNumberOfArrays())):
            arr = data.GetAbstractArray(idx)
            if arr is not None and (arr is tensors or (
                    isinstance(arr, vtk.vtkDataArray) and arr.GetNumberOfComponents() == 9)):
                removed.insert(0, arr.GetName() or '(unnamed)')
                data.RemoveArray(idx)
        names.extend(removed)
    if names:
        polydata.Modified()
    return names


def _has_tensor_arrays(polydata):
    if polydata is None:
        return False
    for data in (polydata.GetPointData(), polydata.GetCellData()):
        if data is None:
            continue
        if (data.GetTensors() is not None
                or data.GetVectors() is not None
                or data.GetNormals() is not None):
            return True
        for idx in range(data.GetNumberOfArrays()):
            arr = data.GetAbstractArray(idx)
            if (arr is not None
                    and isinstance(arr, vtk.vtkDataArray)
                    and arr.GetNumberOfComponents() == 9):
                return True
    return False


def _load_transform(filename):
    # Use the same MRML storage reader without constructing the GUI I/O module.
    node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTransformNode')
    storage = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTransformStorageNode')
    node.SetAndObserveStorageNodeID(storage.GetID())
    storage.SetFileName(filename)
    if not storage.ReadData(node):
        slicer.mrmlScene.RemoveNode(node)
        slicer.mrmlScene.RemoveNode(storage)
        raise RuntimeError('Could not load transform file: ' + filename)
    return node


def _wait_for_input(status):
    # The producer publishes atomically after it has closed every input file.
    while not os.path.isfile(status):
        time.sleep(.05)
    if Path(status).read_text() != 'ready':
        raise RuntimeError('Input preparation failed; no files were processed.')


@contextlib.contextmanager
def _atomic_output(filename):
    """Same as ``whitematteranalysis.io.atomic_output`` (same temporary names);
    kept here so a run without split does not import whitematteranalysis."""
    head, name = os.path.split(filename)
    stem, ext = os.path.splitext(name)
    tmp = os.path.join(head, '.%s.partial-%d-%d%s' % (stem, os.getpid(), threading.get_ident(), ext))
    try:
        yield tmp
        os.replace(tmp, filename)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def split_polydata(polydata, polydata_path, split_output_dir):
    _, hemisphere = _prepare_split_modules()
    found, labels = hemisphere.read_mask_location_from_vtk(polydata)
    # An empty .vtk file has no point arrays at all (the legacy writer drops empty
    # ones): it splits into three empty files.
    if not found and polydata.GetNumberOfLines() > 0:
        raise RuntimeError('HemisphereLocation is missing from transformed file: ' + str(polydata_path))
    if (labels == 0).sum() > 1:
        raise RuntimeError('Hemisphere labels are incomplete: ' + str(polydata_path))
    hemisphere.split_polydata(polydata, labels, os.path.basename(polydata_path), split_output_dir)


def harden_transform(polydata, transform_node, logic, fiber_node, storage_node,
                     outdir, split_output_dir=None, require_tensor_free=False,
                     keep_tensors_unrotated=False, drop_tensors=False):
    
    output_name = os.path.join(outdir, os.path.basename(polydata))
    
    if os.path.exists(output_name):
        if split_output_dir is None:
            return
        split_files = [os.path.join(split_output_dir, folder, os.path.basename(polydata))
                       for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere',
                                      'tracts_commissural')]
        if all(os.path.isfile(path) for path in split_files):
            return
        wma, _ = _prepare_split_modules()
        _timed('split', split_polydata, wma.io.read_polydata(output_name),
               output_name, split_output_dir)
        return
    
    # Storage reads reuse the fiber/display nodes rather than recreating them
    # through the GUI I/O manager for every cluster. Clear the previous input.
    fiber_node.SetAndObservePolyData(None)
    if hasattr(storage_node, 'SetCoordinateSystem') and hasattr(storage_node, 'CoordinateSystemRAS'):
        storage_node.SetCoordinateSystem(storage_node.CoordinateSystemRAS)
    storage_node.SetFileName(str(polydata))
    if not _timed('read', storage_node.ReadData, fiber_node):
        raise RuntimeError('Could not load polydata file: ' + polydata)
    data = fiber_node.GetPolyData()
    if drop_tensors:
        _drop_tensor_data(data)
    if not keep_tensors_unrotated:
        names = _tensor_data_arrays(data)
        if names:
            raise RuntimeError(_TENSOR_DATA_MESSAGE.format(path=polydata, names=', '.join(names)))
    if require_tensor_free and _has_tensor_arrays(data):
        raise RuntimeError(
            'Cannot harden polydata containing 9-component tensor/vector/normal arrays '
            'without SlicerDMRI (vtkSlicerTractographyDisplayModuleLogicPython): ' + str(polydata))
    # With --drop-tensors an empty file is rewritten, never copied: its tensor
    # arrays must go even if the reader did not report them.
    if data.GetNumberOfCells() == 0 and drop_tensors:
        wma, _ = _prepare_split_modules()
        with _atomic_output(output_name) as tmp:
            _timed('write', wma.io.write_polydata, data, tmp)
    elif data.GetNumberOfCells() == 0:
        with _atomic_output(output_name) as tmp:
            _timed('write', shutil.copyfile, polydata, tmp)
    else:
        fiber_node.SetAndObserveTransformNodeID(transform_node.GetID())
        if not _timed('harden', logic.hardenTransform, fiber_node):
            raise RuntimeError('Could not harden transform: ' + polydata)
        data = fiber_node.GetPolyData()
        if split_output_dir is None or os.path.splitext(output_name)[1] != '.vtp':
            with _atomic_output(output_name) as tmp:
                storage_node.SetFileName(tmp)
                # The GUI file writer selects RAS even if the input was LPS.
                if hasattr(storage_node, 'SetCoordinateSystem') and hasattr(storage_node, 'CoordinateSystemRAS'):
                    storage_node.SetCoordinateSystem(storage_node.CoordinateSystemRAS)
                saved = _timed('write', storage_node.WriteData, fiber_node)
                if not saved:
                    raise RuntimeError('Could not save transformed polydata: ' + output_name)
        else:
            # Match Slicer's RAS output metadata while using the same fast,
            # lossless writer as the split files.
            space = vtk.vtkStringArray()
            space.SetName('SPACE')
            space.InsertNextValue('RAS')
            data.GetFieldData().AddArray(space)
            wma, _ = _prepare_split_modules()
            with _atomic_output(output_name) as tmp:
                _timed('write', wma.io.write_polydata, data, tmp)
    if split_output_dir is not None:
        _timed('split', split_polydata, data, output_name, split_output_dir)


def _remove_fiber_node(fiber_node):
    # Storage reads create display/properties nodes once. Release all of them.
    owned = [fiber_node.GetNthDisplayNode(i)
             for i in range(fiber_node.GetNumberOfDisplayNodes())]
    for display in list(owned):
        if display is not None and hasattr(display, 'GetDiffusionTensorDisplayPropertiesNode'):
            owned.append(display.GetDiffusionTensorDisplayPropertiesNode())
    owned.append(fiber_node.GetStorageNode())
    slicer.mrmlScene.RemoveNode(fiber_node)
    for node in owned:
        if node is not None and node.GetScene() == slicer.mrmlScene:
            slicer.mrmlScene.RemoveNode(node)


def _build_arg_parser():

    parser = argparse.ArgumentParser(
        description="Harden transform with Slicer.",
        epilog="Written by Fan Zhang, fzhang@bwh.harvard.edu")
    parser.add_argument("-v", "--version",
        action="version", default=argparse.SUPPRESS,
        version='1.0',
        help="Show program's version number and exit")
    parser.add_argument(
        'polydata',
        help='')
    parser.add_argument(
        'transform',
        help='')
    parser.add_argument(
        'inverse',
        help='')
    parser.add_argument(
        'outdir',
        help='')
    parser.add_argument('partition_index', type=int, nargs='?', default=0)
    parser.add_argument('partition_count', type=int, nargs='?', default=1)
    parser.add_argument('--split-output-directory', default=None)
    parser.add_argument('--profile-output', default=None)
    parser.add_argument('--input-status', default=None)
    tensors = parser.add_mutually_exclusive_group()
    tensors.add_argument('--keep-tensors-unrotated', action='store_true')
    tensors.add_argument('--drop-tensors', action='store_true')

    return parser


def _parse_args(parser):

    return parser.parse_args()


def main():
    global _PROFILE_OUTPUT, _FILE_COUNT, _HARDENING_BACKEND
    parser = _build_arg_parser()
    args = _parse_args(parser)
    _PROFILE_OUTPUT = args.profile_output
    # Each process handles independent files; avoid nested native thread pools.
    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    vtk.vtkMultiThreader.SetGlobalDefaultNumberOfThreads(1)
    fiber_logic, logic = _timed('native_modules', _prepare_native_modules)
    use_fiber_bundle = fiber_logic is not None
    _HARDENING_BACKEND = 'slicer_fiber_bundle' if use_fiber_bundle else 'slicer_model_node'
    if args.split_output_directory is not None:
        _timed('imports', _prepare_split_modules)
    if args.input_status is not None:
        _timed('input_wait', _wait_for_input, args.input_status)

    if os.path.isfile(args.polydata):
        input_polydatas = [args.polydata]
    elif os.path.isdir(args.polydata):
        input_mask = os.path.join(args.polydata, "*.vtk")
        input_mask2 = os.path.join(args.polydata, "*.vtp")
        input_pd_fnames = glob.glob(input_mask) + glob.glob(input_mask2)
        input_polydatas = sorted(input_pd_fnames)
    
    else:
        raise ValueError('Input is not a file or directory: ' + args.polydata)

    input_polydatas = input_polydatas[args.partition_index::args.partition_count]
    _FILE_COUNT = len(input_polydatas)

    transform_node = _timed('transform_load', _load_transform, str(args.transform))
    slicer.mrmlScene.StartState(slicer.mrmlScene.BatchProcessState)
    node_class = 'vtkMRMLFiberBundleNode' if use_fiber_bundle else 'vtkMRMLModelNode'
    fiber_node = slicer.mrmlScene.AddNewNodeByClass(node_class)
    storage_node = fiber_node.CreateDefaultStorageNode()
    slicer.mrmlScene.AddNode(storage_node)
    fiber_node.SetAndObserveStorageNodeID(storage_node.GetID())
    try:
        if args.inverse == '1':
            transform_node.Inverse()
        for polydata in input_polydatas:
            harden_transform(polydata, transform_node, logic, fiber_node, storage_node,
                             args.outdir, args.split_output_directory,
                             require_tensor_free=not use_fiber_bundle,
                             keep_tensors_unrotated=args.keep_tensors_unrotated,
                             drop_tensors=args.drop_tensors)
    finally:
        _remove_fiber_node(fiber_node)
        storage = transform_node.GetStorageNode()
        slicer.mrmlScene.RemoveNode(transform_node)
        if storage is not None and storage.GetScene() == slicer.mrmlScene:
            slicer.mrmlScene.RemoveNode(storage)
        slicer.mrmlScene.EndState(slicer.mrmlScene.BatchProcessState)

if __name__ == '__main__':
    success = False
    try:
        main()
        success = True
    except Exception:
        import sys
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if _PROFILE_OUTPUT is not None:
            launched = float(os.environ.get('WMA_HARDEN_LAUNCH_TIME', _ENTRY_MONOTONIC))
            with open(_PROFILE_OUTPUT, 'w') as stream:
                json.dump({'success': success, 'files': _FILE_COUNT,
                           'backend': _HARDENING_BACKEND,
                           'startup_s': _ENTRY_MONOTONIC - launched,
                           'work_s': time.perf_counter() - _ENTRY_TIME,
                           'phases': _TIMINGS}, stream, indent=2)
