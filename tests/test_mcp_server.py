"""Tests for the MCP server support.

The tests in this module need neither the ``mcp`` SDK nor ``torch``.
"""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

import whitematteranalysis as wma
from whitematteranalysis.mcp import core, jobs
from whitematteranalysis.pipelines.org import PIPELINE_STAGES

from test_org_pipeline_cli import _build_synthetic_org_atlas
from test_pipelines_sdk import _write_synthetic_subject

REPO_ROOT = Path(__file__).resolve().parents[1]


def _polydata(n_fibers=3, n_pts=5, tensor=False, active_vectors=False, active_tensor=False):
    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    fa = vtk.vtkFloatArray()
    fa.SetName('FA1')
    tens = vtk.vtkFloatArray()
    tens.SetName('tensor1')
    tens.SetNumberOfComponents(9)
    for f in range(n_fibers):
        lines.InsertNextCell(n_pts)
        for p in range(n_pts):
            pid = points.InsertNextPoint(float(p), float(f), -float(f + p))
            lines.InsertCellPoint(pid)
            fa.InsertNextValue(0.5)
            tens.InsertNextTuple([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])
    pd = vtk.vtkPolyData()
    pd.SetPoints(points)
    pd.SetLines(lines)
    pd.GetPointData().AddArray(fa)
    if tensor:
        pd.GetPointData().AddArray(tens)
    if active_tensor:
        pd.GetPointData().SetTensors(tens)
    if active_vectors:
        vec = vtk.vtkDoubleArray()
        vec.SetName('dir')
        vec.SetNumberOfComponents(3)
        for _ in range(points.GetNumberOfPoints()):
            vec.InsertNextTuple([1.0, 0.0, 0.0])
        pd.GetPointData().SetVectors(vec)
    cell = vtk.vtkIntArray()
    cell.SetName('cluster')
    for f in range(n_fibers):
        cell.InsertNextValue(f)
    pd.GetCellData().AddArray(cell)
    space = vtk.vtkStringArray()
    space.SetName('SPACE')
    space.InsertNextValue('RAS')
    pd.GetFieldData().AddArray(space)
    return pd


def _write_vtp(pd, path, mode='appended'):
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(pd)
    if mode == 'ascii':
        writer.SetDataModeToAscii()
    elif mode == 'binary':
        writer.SetDataModeToBinary()
    else:
        writer.SetDataModeToAppended()
    if not writer.Write():
        raise RuntimeError(f'could not write {path}')
    return path


def _write_legacy_vtk(pd, path, binary=True, version=51):
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(pd)
    writer.SetFileVersion(version)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()
    if not writer.Write():
        raise RuntimeError(f'could not write {path}')
    return path


class _TmpDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()


class PathPolicyTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.root = self.tmp / 'root'
        self.outside = self.tmp / 'outside'
        self.root.mkdir()
        self.outside.mkdir()
        self.policy = core.PathPolicy([str(self.root)])

    def test_inside_paths_are_normalized_and_allowed(self):
        self.assertEqual(self.policy.resolve(self.root / 'a' / '..' / 'b.vtp'), self.root / 'b.vtp')
        # Not-yet-created output targets are allowed too.
        self.assertEqual(self.policy.resolve(self.root / 'new' / 'sub-01'),
                         self.root / 'new' / 'sub-01')
        self.assertTrue(self.policy.restricted)

    def test_dotdot_traversal_is_blocked(self):
        with self.assertRaises(core.PathPolicyError):
            self.policy.resolve(str(self.root) + '/../outside/x.vtp')

    def test_symlink_escape_is_blocked(self):
        link = self.root / 'escape'
        link.symlink_to(self.outside, target_is_directory=True)
        with self.assertRaises(core.PathPolicyError):
            self.policy.resolve(link / 'x.vtp')

    def test_relative_path_resolves_against_cwd(self):
        old = os.getcwd()
        os.chdir(str(self.root))
        try:
            self.assertEqual(self.policy.resolve('sub/x.vtp'), self.root / 'sub' / 'x.vtp')
            with self.assertRaises(core.PathPolicyError):
                self.policy.resolve('../outside')
        finally:
            os.chdir(old)

    def test_root_prefix_is_not_enough(self):
        sibling = self.tmp / 'root2'
        sibling.mkdir()
        with self.assertRaises(core.PathPolicyError):
            self.policy.resolve(sibling / 'x.vtp')

    def test_unrestricted_policy_and_empty_path(self):
        free = core.PathPolicy()
        self.assertFalse(free.restricted)
        self.assertEqual(free.resolve(self.outside), self.outside)
        with self.assertRaises(ValueError):
            free.resolve('  ')


class ListTractogramsTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.root = self.tmp / 'data'
        (self.root / 'nested').mkdir(parents=True)
        (self.root / '.hidden').mkdir()
        (self.root / '.staging_sub-09_123').mkdir()
        for rel in ('sub-02.vtp', 'sub-01.VTK', 'notes.txt', '.sub-x.vtp',
                    'nested/sub-03.vtp', '.hidden/sub-04.vtp', '.staging_sub-09_123/sub-09.vtp'):
            (self.root / rel).write_bytes(b'x' * 10)
        outside = self.tmp / 'outside'
        outside.mkdir()
        (outside / 'sub-99.vtp').write_bytes(b'y')
        (self.root / 'sub-link.vtp').symlink_to(outside / 'sub-99.vtp')
        (self.root / 'linkdir').symlink_to(outside, target_is_directory=True)
        self.policy = core.PathPolicy([str(self.root)])

    def _names(self, res):
        return [Path(f['path']).relative_to(self.root).as_posix() for f in res['files']]

    def test_non_recursive_listing(self):
        res = core.list_tractograms(self.policy, self.root)
        self.assertEqual(self._names(res), ['sub-01.VTK', 'sub-02.vtp'])
        first = res['files'][0]
        self.assertEqual(first['format'], '.vtk')
        self.assertEqual(first['inferred_case_id'], 'sub-01')
        self.assertEqual(first['file_size_bytes'], 10)
        self.assertEqual(res['total_matched'], 2)
        self.assertFalse(res['truncated'])
        self.assertFalse(res['recursive'])

    def test_recursive_skips_hidden_staging_and_linked_dirs(self):
        res = core.list_tractograms(self.policy, self.root, recursive=True)
        self.assertEqual(self._names(res), ['nested/sub-03.vtp', 'sub-01.VTK', 'sub-02.vtp'])

    def test_link_inside_roots_is_listed(self):
        free = core.PathPolicy()
        res = core.list_tractograms(free, self.root)
        self.assertIn('sub-link.vtp', self._names(res))

    def test_pattern_and_limit(self):
        res = core.list_tractograms(self.policy, self.root, recursive=True, pattern='sub-0[23]*')
        self.assertEqual(self._names(res), ['nested/sub-03.vtp', 'sub-02.vtp'])
        res = core.list_tractograms(self.policy, self.root, recursive=True, limit=1)
        self.assertEqual(len(res['files']), 1)
        self.assertEqual(res['total_matched'], 3)
        self.assertTrue(res['truncated'])
        for bad in (0, core.LIST_LIMIT_MAX + 1):
            with self.assertRaises(ValueError):
                core.list_tractograms(self.policy, self.root, limit=bad)

    def test_directory_checks(self):
        with self.assertRaises(core.PathPolicyError):
            core.list_tractograms(self.policy, self.tmp / 'outside')
        with self.assertRaises(NotADirectoryError):
            core.list_tractograms(self.policy, self.root / 'sub-02.vtp')


class InspectTractogramTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.policy = core.PathPolicy([str(self.tmp)])

    def test_header_mode_scalar_file(self):
        path = _write_vtp(_polydata(n_fibers=3, n_pts=5), self.tmp / 'sub.vtp')
        res = core.inspect_tractogram(self.policy, path)
        self.assertEqual(res['inspection_mode'], 'header')
        self.assertEqual((res['num_fibers'], res['num_points']), (3, 15))
        self.assertIsNone(res['bounds_ras'])
        self.assertEqual(res['point_arrays'], [{'name': 'FA1', 'components': 1, 'dtype': 'Float32'}])
        self.assertEqual(res['cell_arrays'], [{'name': 'cluster', 'components': 1, 'dtype': 'Int32'}])
        self.assertEqual(res['field_arrays'], ['SPACE'])
        self.assertFalse(res['has_tensor_arrays'])
        self.assertFalse(res['has_tensor_data'])
        self.assertFalse(res['slicer_required_for_arrays'])
        self.assertEqual(res['file_size_bytes'], path.stat().st_size)

    def test_header_and_full_modes_agree(self):
        cases = {'scalar': _polydata(), 'tensor': _polydata(tensor=True),
                 'active_tensor': _polydata(active_tensor=True),
                 'vectors': _polydata(active_vectors=True)}
        for name, pd in cases.items():
            with self.subTest(name):
                path = _write_vtp(pd, self.tmp / f'{name}.vtp')
                head = core.inspect_tractogram(self.policy, path)
                full = core.inspect_tractogram(self.policy, path, full_read=True)
                self.assertEqual(head['inspection_mode'], 'header')
                self.assertEqual(full['inspection_mode'], 'full')
                self.assertEqual(head['has_tensor_arrays'], name != 'scalar')
                self.assertEqual(head['has_tensor_data'], 'tensor' in name)
                self.assertEqual(head['slicer_required_for_arrays'], name != 'scalar')
                for key in ('has_tensor_arrays', 'has_tensor_data', 'slicer_required_for_arrays'):
                    self.assertEqual(full[key], head[key], key)
                for key in ('num_fibers', 'num_points', 'point_arrays', 'cell_arrays',
                            'field_arrays'):
                    self.assertEqual(full[key], head[key], key)
                self.assertEqual(full['bounds_ras'], [0.0, 4.0, 0.0, 2.0, -6.0, 0.0])

    def test_inline_vtp_uses_a_full_read(self):
        pd = _polydata(tensor=True)
        for mode in ('ascii', 'binary'):
            with self.subTest(mode):
                path = _write_vtp(pd, self.tmp / f'{mode}.vtp', mode=mode)
                res = core.inspect_tractogram(self.policy, path)
                self.assertEqual(res['inspection_mode'], 'full')
                self.assertTrue(res['has_tensor_arrays'])
                self.assertEqual(res['num_fibers'], 3)

    def test_binary_legacy_vtk_header_mode_matches_full_read(self):
        def rich(**kw):
            pd = _polydata(**kw)
            info = vtk.vtkStringArray()
            info.SetName('UKF info')  # a space is written as %20
            info.InsertNextValue('abc')
            info.InsertNextValue('x' * 300)  # needs a 2-byte length prefix
            pd.GetFieldData().AddArray(info)
            ids = vtk.vtkIdTypeArray()  # written as 32-bit values
            ids.SetName('ids')
            for i in range(pd.GetNumberOfLines()):
                ids.InsertNextValue(i)
            pd.GetCellData().AddArray(ids)
            rgb = vtk.vtkUnsignedCharArray()
            rgb.SetName('rgb')
            rgb.SetNumberOfComponents(3)
            for _ in range(pd.GetNumberOfPoints()):
                rgb.InsertNextTuple([1, 2, 3])
            pd.GetPointData().AddArray(rgb)
            return pd

        cases = {'scalar': rich(), 'tensor': rich(tensor=True),
                 'active_tensor': rich(active_tensor=True),
                 'vectors': rich(active_vectors=True)}
        for name, pd in cases.items():
            for version in (42, 51):
                with self.subTest(name=name, version=version):
                    path = _write_legacy_vtk(pd, self.tmp / f'{name}{version}.vtk', version=version)
                    head = core.inspect_tractogram(self.policy, path)
                    full = core.inspect_tractogram(self.policy, path, full_read=True)
                    self.assertEqual((head['inspection_mode'], full['inspection_mode']),
                                     ('header', 'full'))
                    self.assertIsNone(head['bounds_ras'])
                    self.assertEqual(head['has_tensor_arrays'], name != 'scalar')
                    self.assertEqual(head['has_tensor_data'], 'tensor' in name)
                    self.assertEqual(head['slicer_required_for_arrays'], name != 'scalar')
                    for key in ('has_tensor_arrays', 'has_tensor_data', 'slicer_required_for_arrays'):
                        self.assertEqual(full[key], head[key], key)
                    self.assertEqual((head['num_fibers'], head['num_points']), (3, 15))
                    for key in ('num_fibers', 'num_points', 'field_arrays'):
                        self.assertEqual(full[key], head[key], key)
                    for key in ('point_arrays', 'cell_arrays'):
                        by_name = lambda arrays: sorted(arrays, key=lambda a: a['name'])
                        self.assertEqual(by_name(full[key]), by_name(head[key]), key)
                    self.assertIn('UKF info', head['field_arrays'])

        # wma's own legacy writer (binary) takes the header path too.
        legacy = self.tmp / 'wma.vtk'
        wma.io.write_polydata(_polydata(), str(legacy))
        res = core.inspect_tractogram(self.policy, legacy)
        self.assertEqual((res['inspection_mode'], res['format'], res['num_fibers']),
                         ('header', '.vtk', 3))

    def test_legacy_vtk_fallbacks(self):
        ascii_path = _write_legacy_vtk(_polydata(tensor=True), self.tmp / 'ascii.vtk', binary=False)
        res = core.inspect_tractogram(self.policy, ascii_path)
        self.assertEqual(res['inspection_mode'], 'full')
        self.assertTrue(res['has_tensor_arrays'])
        self.assertIsNotNone(res['bounds_ras'])
        # A truncated binary file must not be reported from its header alone.
        good = _write_legacy_vtk(_polydata(), self.tmp / 'good.vtk')
        data = good.read_bytes()
        cut = self.tmp / 'cut.vtk'
        cut.write_bytes(data[:data.index(b'LINES') - 20])
        with self.assertRaises(ValueError):
            core._parse_legacy_vtk_header(cut, cut.stat().st_size)

    def test_rejects_bad_paths(self):
        (self.tmp / 'x.txt').write_text('x')
        with self.assertRaises(ValueError):
            core.inspect_tractogram(self.policy, self.tmp / 'x.txt')
        with self.assertRaises(FileNotFoundError):
            core.inspect_tractogram(self.policy, self.tmp / 'missing.vtp')
        with self.assertRaises(core.PathPolicyError):
            core.inspect_tractogram(core.PathPolicy([str(self.tmp / 'other')]), self.tmp / 'x.vtp')


class DetectAtlasTests(_TmpDirCase):
    @classmethod
    def setUpClass(cls):
        cls._atlas_tmp = tempfile.TemporaryDirectory()
        cls.atlas = Path(cls._atlas_tmp.name).resolve() / 'atlas'
        _build_synthetic_org_atlas(cls.atlas)

    @classmethod
    def tearDownClass(cls):
        cls._atlas_tmp.cleanup()

    def test_synthetic_org_atlas(self):
        policy = core.PathPolicy([str(self.atlas)])
        res = core.detect_atlas(policy, self.atlas)
        self.assertTrue(res['valid'])
        self.assertEqual(res['atlas_family'], 'org')
        self.assertEqual(res['base_dir'], str(self.atlas))
        self.assertEqual(res['fc_dir'], str(self.atlas / 'ORG-800FC-100HCP'))
        self.assertEqual(res['cluster_count'], 3)
        self.assertEqual((res['hemispheric_tract_groups'], res['commissural_tracts']), (33, 8))
        self.assertEqual(res['expected_anatomical_tracts'], 74)
        # Synthetic atlas defines only T_AF (left + right) and T_CC1; the ORG
        # pipeline writes 3 tract files for it (test_org_pipeline_cli).
        self.assertEqual(res['expected_tract_files'], 3)

    def test_errors(self):
        with self.assertRaises(core.PathPolicyError):
            core.detect_atlas(core.PathPolicy([str(self.tmp)]), self.atlas)
        broken = self.tmp / 'broken'
        broken.mkdir()
        (broken / 'ORG-RegAtlas-100HCP').mkdir()
        (broken / 'ORG-800FC-100HCP').mkdir()
        with self.assertRaises(FileNotFoundError):
            core.detect_atlas(core.PathPolicy(), broken)
        with self.assertRaises(ValueError):
            core.detect_atlas(core.PathPolicy(), self.atlas, atlas_family='nope')


class ReadQcTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.subject = self.tmp / 'sub-01'
        self.subject.mkdir()
        self.qc = {
            'case_id': 'sub-01', 'retained_clustered_fibers': 10,
            'stage_timings_s': {'registration': 1.5},
            'tracts': {'T_AF_left': {'fibers': 4, 'points': 40},
                       'T_AF_right': {'fibers': 0, 'points': 0},
                       'T_CC1': {'fibers': 6, 'points': 60}},
        }
        (self.subject / 'qc_summary.json').write_text(json.dumps(self.qc))
        self.policy = core.PathPolicy([str(self.tmp)])

    def test_directory_and_file_paths(self):
        for target in (self.subject, self.subject / 'qc_summary.json'):
            res = core.read_qc(self.policy, target)
            self.assertEqual(res['qc_summary_path'], str(self.subject / 'qc_summary.json'))
            self.assertEqual(res['kind'], 'subject')
            self.assertEqual(res['retained_clustered_fibers'], 10)
            self.assertEqual(res['stage_timings_s'], {'registration': 1.5})
            self.assertEqual(res['tracts'], self.qc['tracts'])
            self.assertEqual(res['matched_tracts_count'], 3)

    def test_directory_mode_rejects_symlink_out_of_roots(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        secret = Path(outside.name) / 'qc_summary.json'
        secret.write_text(json.dumps({'secret': 'outside'}))
        linked = self.tmp / 'sub-02'
        linked.mkdir()
        (linked / 'qc_summary.json').symlink_to(secret)
        with self.assertRaises(core.PathPolicyError):
            core.read_qc(self.policy, linked)

    def test_filters(self):
        res = core.read_qc(self.policy, self.subject, tract_filter='af_')
        self.assertEqual(sorted(res['tracts']), ['T_AF_left', 'T_AF_right'])
        res = core.read_qc(self.policy, self.subject, tract_filter='AF', nonempty_only=True)
        self.assertEqual(list(res['tracts']), ['T_AF_left'])
        res = core.read_qc(self.policy, self.subject, nonempty_only=True, include_tracts=False)
        self.assertNotIn('tracts', res)
        self.assertEqual(res['matched_tracts_count'], 2)

    def test_batch_summary(self):
        batch = {'total_subjects': 1, 'subjects': [{'case_id': 'sub-01', 'status': 'ok'}]}
        (self.tmp / 'batch_qc_summary.json').write_text(json.dumps(batch))
        res = core.read_qc(self.policy, self.tmp)
        self.assertEqual(res['kind'], 'batch')
        self.assertEqual(res['subjects'], batch['subjects'])
        self.assertIsNone(res['matched_tracts_count'])

    def test_errors(self):
        (self.tmp / 'other.json').write_text('{}')
        with self.assertRaises(ValueError):
            core.read_qc(self.policy, self.tmp / 'other.json')
        empty = self.tmp / 'empty'
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            core.read_qc(self.policy, empty)
        with self.assertRaises(core.PathPolicyError):
            core.read_qc(core.PathPolicy([str(empty)]), self.subject)


class ListAtlasTractsTests(_TmpDirCase):
    @classmethod
    def setUpClass(cls):
        cls._atlas_tmp = tempfile.TemporaryDirectory()
        cls.atlas = Path(cls._atlas_tmp.name).resolve() / 'atlas'
        _build_synthetic_org_atlas(cls.atlas)

    @classmethod
    def tearDownClass(cls):
        cls._atlas_tmp.cleanup()

    def test_registry(self):
        res = core.list_atlas_tracts(core.PathPolicy(), 'org')
        self.assertEqual((res['source'], res['base_dir'], res['tract_files']), ('registry', None, 74))
        self.assertEqual(res['files_per_folder'], {'tracts_commissural': 8,
                                                   'tracts_left_hemisphere': 33,
                                                   'tracts_right_hemisphere': 33})
        files = {t['file']: t for t in res['tracts']}
        self.assertEqual(files['T_AF_left.vtp'],
                         {'file': 'T_AF_left.vtp', 'tract': 'T_AF_left',
                          'folder': 'tracts_left_hemisphere'})
        self.assertIn('T_CC1.vtp', files)
        self.assertIn('T_CB_D_left.vtp', {t['file'] for t in core.list_atlas_tracts(
            core.PathPolicy(), 'naba')['tracts']})

    def test_atlas_dir_uses_pipeline_rule(self):
        res = core.list_atlas_tracts(core.PathPolicy([str(self.atlas)]), 'auto', self.atlas)
        self.assertEqual((res['source'], res['atlas_family'], res['base_dir']),
                         ('atlas_dir', 'org', str(self.atlas)))
        # The same three files the ORG pipeline writes (test_org_pipeline_cli).
        self.assertEqual([t['file'] for t in res['tracts']],
                         ['T_CC1.vtp', 'T_AF_left.vtp', 'T_AF_right.vtp'])
        self.assertTrue(all(isinstance(t['clusters'], int) for t in res['tracts']))

    def test_errors(self):
        with self.assertRaises(ValueError):
            core.list_atlas_tracts(core.PathPolicy(), 'auto')
        with self.assertRaises(ValueError):
            core.list_atlas_tracts(core.PathPolicy(), 'nope')
        with self.assertRaises(core.PathPolicyError):
            core.list_atlas_tracts(core.PathPolicy([str(self.tmp)]), 'org', self.atlas)


_TFM_HEAD = '#Insight Transform File V1.0\n'
_IDENTITY_AFFINE = ('Transform: AffineTransform_double_3_3\n'
                    'Parameters: 1 0 0 0 1 0 0 0 1 2 3 4\nFixedParameters: 0 0 0\n')


def _bspline_block(direction='1 0 0 0 1 0 0 0 1'):
    params = ' '.join(['0.5'] * 192)  # 3 components x 4x4x4 grid
    return ('Transform: BSplineTransform_double_3_3\n'
            f'Parameters: {params}\n'
            f'FixedParameters: 4 4 4 -100 -100 -100 50 50 50 {direction}\n')


class InspectTransformTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.policy = core.PathPolicy([str(self.tmp)])

    def _tfm(self, name, body):
        path = self.tmp / name
        path.write_text(_TFM_HEAD + body)
        return path

    def test_affine_supported(self):
        res = core.inspect_transform(self.policy, self._tfm('a.tfm', '# Transform 0\n' + _IDENTITY_AFFINE))
        self.assertEqual((res['format'], res['overall_kind']), ('text', 'linear'))
        self.assertTrue(res['pure_python_supported'])
        self.assertFalse(res['needs_slicer'])
        self.assertIsNone(res['unsupported_reason'])
        self.assertEqual(res['blocks'], [{'index': 0, 'transform_type': 'AffineTransform_double_3_3',
                                          'kind': 'linear', 'parameters': 12,
                                          'fixed_parameters': 3}])

    def test_composite_with_bspline_supported(self):
        body = ('Transform: CompositeTransform_double_3\n' + _IDENTITY_AFFINE + _bspline_block())
        res = core.inspect_transform(self.policy, self._tfm('c.tfm', body))
        self.assertTrue(res['pure_python_supported'], res['unsupported_reason'])
        self.assertEqual([b['kind'] for b in res['blocks']], ['composite', 'linear', 'bspline'])
        self.assertEqual(res['overall_kind'], 'nonlinear')
        self.assertEqual(res['blocks'][2]['parameters'], 192)
        self.assertNotIn('Parameters', json.dumps(res))  # counts only, no values

    def test_unsupported_files(self):
        cases = {
            'rotated.tfm': (_bspline_block('0 1 0 1 0 0 0 0 1'), 'direction is not the identity'),
            'euler.tfm': ('Transform: Euler3DTransform_double_3_3\nParameters: 0 0 0 1 2 3\n'
                          'FixedParameters: 0 0 0\n', 'Euler3DTransform_double_3_3 is not supported'),
            'singular.tfm': ('Transform: AffineTransform_double_3_3\n'
                             'Parameters: 0 0 0 0 0 0 0 0 0 0 0 0\nFixedParameters: 0 0 0\n',
                             'Singular linear transform matrix'),
            'short.tfm': ('Transform: BSplineTransform_double_3_3\nParameters: 0 0 0\n'
                          'FixedParameters: 4 4 4 -100 -100 -100 50 50 50 1 0 0 0 1 0 0 0 1\n',
                          'matching parameter count'),
        }
        for name, (body, reason) in cases.items():
            with self.subTest(name):
                res = core.inspect_transform(self.policy, self._tfm(name, body))
                self.assertFalse(res['pure_python_supported'])
                self.assertTrue(res['needs_slicer'])
                self.assertIn(reason, res['unsupported_reason'])
                self.assertIn('fails', res['job_outcome'])
        mat = self.tmp / 'ants.mat'
        mat.write_bytes(b'\x00\x01binary\xff')
        res = core.inspect_transform(self.policy, mat, slicer_configured=True)
        self.assertEqual((res['format'], res['pure_python_supported']), ('binary', False))
        self.assertIn('Slicer', res['job_outcome'])
        self.assertTrue(res['server_has_slicer'])

    def test_hdf5(self):
        try:
            import h5py
        except ImportError:
            self.skipTest('h5py not installed')
        path = self.tmp / 'affine.h5'
        with h5py.File(str(path), 'w') as h5f:
            sub = h5f.create_group('TransformGroup').create_group('0')
            sub.create_dataset('TransformType', data=[b'AffineTransform_double_3_3'])
            sub.create_dataset('TransformParameters', data=[1., 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
            sub.create_dataset('TransformFixedParameters', data=[0., 0, 0])
        res = core.inspect_transform(self.policy, path)
        self.assertEqual((res['format'], res['pure_python_supported']), ('hdf5', True))
        with mock.patch.dict(sys.modules, {'h5py': None}):
            res = core.inspect_transform(self.policy, path)
        self.assertFalse(res['pure_python_supported'])
        self.assertIn('needs h5py', res['unsupported_reason'])

    def test_directory_and_policy(self):
        tdir = self.tmp / 'tfms'
        tdir.mkdir()
        (tdir / 'itk_txform_sub-01.tfm').write_text(_TFM_HEAD + _IDENTITY_AFFINE)
        res = core.inspect_transform(self.policy, tdir, case_id='sub-01')
        self.assertEqual(res['path'], str(tdir / 'itk_txform_sub-01.tfm'))
        with self.assertRaises(ValueError):
            core.inspect_transform(self.policy, tdir)
        with self.assertRaises(FileNotFoundError):
            core.inspect_transform(self.policy, tdir, case_id='sub-02')
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        secret = Path(outside.name) / 'x.tfm'
        secret.write_text(_TFM_HEAD + _IDENTITY_AFFINE)
        (tdir / 'sub-03.tfm').symlink_to(secret)
        with self.assertRaises(core.PathPolicyError):
            core.inspect_transform(self.policy, tdir, case_id='sub-03')
        with self.assertRaises(core.PathPolicyError):
            core.inspect_transform(self.policy, secret)
        (self.tmp / 'x.vtp').write_text('x')
        with self.assertRaises(ValueError):
            core.inspect_transform(self.policy, self.tmp / 'x.vtp')


class CompareQcTests(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.policy = core.PathPolicy([str(self.tmp)])

    def _subject(self, case_id, input_fibers=1000, retained=500, total=10.0,
                 af_right=5, written=3, root=None, **extra):
        d = (root or self.tmp) / case_id
        d.mkdir(parents=True)
        qc = {'case_id': case_id, 'atlas_family': 'org', 'reg_mode': 'rig',
              'input_fibers': input_fibers, 'filtered_fibers': input_fibers - 100,
              'retained_clustered_fibers': retained, 'anatomical_tracts_expected': 3,
              'anatomical_tracts_written': written, 'stage_timings_s': {'total': total},
              'tracts': {'T_AF_left.vtp': {'fibers': 4, 'points': 40},
                         'T_AF_right.vtp': {'fibers': af_right, 'points': 10 * af_right},
                         'T_CC1.vtp': {'fibers': 0, 'points': 0}}}
        qc.update(extra)
        (d / 'qc_summary.json').write_text(json.dumps(qc))
        return d

    def test_flags(self):
        dirs = [self._subject('sub-01'), self._subject('sub-02'),
                self._subject('sub-03', retained=200),        # 0.2 < 0.5 x median 0.5
                self._subject('sub-04', total=25.0),          # 25 > 2 x median 10
                self._subject('sub-05', af_right=0, written=2)]
        res = core.compare_qc(self.policy, dirs, tract_filter='af_')
        flags = {r['case_id']: r['flags'] for r in res['rows']}
        self.assertEqual(flags, {'sub-01': [], 'sub-02': [], 'sub-03': ['low_retention'],
                                 'sub-04': ['slow'],
                                 'sub-05': ['empty_tracts_nonempty_elsewhere', 'tracts_incomplete']})
        sub5 = res['rows'][4]
        # T_CC1 is empty everywhere, so only T_AF_right counts as missing.
        self.assertEqual(sub5['empty_tracts'], ['T_AF_right.vtp', 'T_CC1.vtp'])
        self.assertEqual(sub5['empty_tracts_nonempty_elsewhere'], ['T_AF_right.vtp'])
        self.assertEqual((res['subjects'], res['ok_subjects'], res['flagged_subjects']), (5, 5, 3))
        self.assertEqual(res['cohort']['median_retained_fraction_of_input'], 0.5)
        self.assertEqual(res['cohort']['median_total_seconds'], 10.0)
        self.assertEqual(res['thresholds']['low_retention_fraction'], 0.5)
        self.assertEqual(res['tract_fibers'], {'T_AF_left.vtp': [4] * 5,
                                               'T_AF_right.vtp': [5, 5, 5, 5, 0]})

    def test_small_cohort_has_no_relative_flags(self):
        dirs = [self._subject('sub-01'), self._subject('sub-02', retained=10, total=99.0, af_right=0)]
        res = core.compare_qc(self.policy, dirs)
        self.assertEqual([r['flags'] for r in res['rows']], [[], []])

    def test_missing_keys_and_zero_input(self):
        bare = self.tmp / 'bare'
        bare.mkdir()
        (bare / 'qc_summary.json').write_text(json.dumps({'case_id': 'bare'}))
        zero = self._subject('zero', input_fibers=0, retained=0)
        res = core.compare_qc(self.policy, [bare, zero / 'qc_summary.json'])
        for row in res['rows']:
            self.assertIsNone(row['retained_fraction_of_input'])
        self.assertIsNone(res['rows'][0]['empty_tracts'])

    def test_batch_expands_and_checks_policy(self):
        out = self.tmp / 'batch'
        self._subject('sub-01', root=out)
        batch = {'total_subjects': 3, 'subjects': [
            {'case_id': 'sub-01', 'status': 'ok', 'output_dir': str(out / 'sub-01')},
            {'case_id': 'sub-02', 'status': 'failed', 'output_dir': str(out / 'sub-02'),
             'error': 'boom', 'total_seconds': 1.0},
            {'case_id': 'sub-03', 'status': 'skipped', 'retained_clustered_fibers': None}]}
        (out / 'batch_qc_summary.json').write_text(json.dumps(batch))
        res = core.compare_qc(self.policy, [out])
        self.assertEqual([(r['case_id'], r['status'], r['flags']) for r in res['rows']],
                         [('sub-01', 'ok', []), ('sub-02', 'failed', ['failed']),
                          ('sub-03', 'skipped', ['skipped'])])
        self.assertEqual(res['rows'][1]['error'], 'boom')
        self.assertIsNone(res['rows'][1]['qc_summary_path'])
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        batch['subjects'][0]['output_dir'] = outside.name
        (out / 'batch_qc_summary.json').write_text(json.dumps(batch))
        with self.assertRaises(core.PathPolicyError):
            core.compare_qc(self.policy, [out / 'batch_qc_summary.json'])

    def test_errors(self):
        dirs = [self._subject('sub-01'), self._subject('sub-02')]
        with self.assertRaises(ValueError):
            core.compare_qc(self.policy, [])
        with self.assertRaises(ValueError):
            core.compare_qc(self.policy, dirs, max_subjects=1)
        with self.assertRaises(ValueError):
            core.compare_qc(self.policy, dirs, low_retention_fraction=0)
        with self.assertRaises(ValueError):
            core.compare_qc(self.policy, dirs, slow_factor=0.5)
        with self.assertRaises(core.PathPolicyError):
            core.compare_qc(core.PathPolicy([str(dirs[0])]), dirs)


class _FakePipeline(object):
    """Stands in for ORGParcellationPipeline; behaviour is chosen per case_id."""

    def __init__(self, registry, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        self.registry = registry
        registry.built.append(self)

    def run(self, input_file, output_dir, case_id=None, transform=None, progress=None,
            **settings):
        self.registry.run_settings.append((case_id, settings))
        action = self.registry.actions.get(case_id)
        if action is not None:
            action()
        hooks = self.registry.stage_hooks.get(case_id, {})
        for stage in PIPELINE_STAGES:
            if progress is not None:
                progress(stage)
            if stage in hooks:
                hooks[stage]()
        out = Path(output_dir) / case_id
        return types.SimpleNamespace(
            output_dir=out, tracts_dir=out / 'AnatomicalTracts',
            qc_summary={'case_id': case_id, 'retained_clustered_fibers': 7,
                        'tracts': {'T_AF_left': {'fibers': 7, 'points': 70}}})

    def run_batch(self, inputs, output_dir, transform=None, continue_on_error=False,
                  skip_existing=False, progress=None, **settings):
        """Mimics run_batch: per-subject run(), errors absorbed with continue_on_error."""
        inputs = list(inputs)
        self.registry.batch_calls.append((inputs, transform, continue_on_error, skip_existing))
        records, errors = [], {}
        for cid, path in inputs:
            subject_progress = None
            if progress is not None:
                def subject_progress(stage, cid=cid):
                    progress(cid, stage)
            try:
                self.run(path, output_dir, case_id=cid, transform=transform,
                         progress=subject_progress, **settings)
                records.append({'case_id': cid, 'status': 'ok'})
            except Exception as exc:
                errors[cid] = f'{type(exc).__name__}: {exc}'
                records.append({'case_id': cid, 'status': 'failed'})
                if not continue_on_error:
                    raise
        failed = len(errors)
        summary = {'total_subjects': len(inputs), 'succeeded_subjects': len(inputs) - failed,
                   'failed_subjects': failed, 'skipped_subjects': 0,
                   'total_wall_seconds': 0.1, 'subjects': records}
        return types.SimpleNamespace(output_root=Path(output_dir), summary=summary,
                                     summary_path=Path(output_dir) / 'batch_qc_summary.json',
                                     errors=errors)

    def close(self):
        self.closed = True


class _Registry(object):
    def __init__(self):
        self.built = []
        self.actions = {}
        self.stage_hooks = {}  # {case_id: {stage: fn}}, fn runs inside that stage
        self.batch_calls = []
        self.run_settings = []  # [(case_id, per-run settings)]

    def factory(self, **kwargs):
        return _FakePipeline(self, **kwargs)


class JobManagerTests(_TmpDirCase):
    @classmethod
    def setUpClass(cls):
        cls._atlas_tmp = tempfile.TemporaryDirectory()
        cls.atlas = Path(cls._atlas_tmp.name).resolve() / 'atlas'
        _build_synthetic_org_atlas(cls.atlas)

    @classmethod
    def tearDownClass(cls):
        cls._atlas_tmp.cleanup()

    def setUp(self):
        super().setUp()
        self.data = self.tmp / 'data'
        self.out = self.tmp / 'out'
        self.data.mkdir()
        for cid in ('sub-01', 'sub-02', 'sub-03'):
            (self.data / f'{cid}.vtp').write_bytes(b'x')
        self.policy = core.PathPolicy([str(self.tmp), str(self.atlas)])
        self.reg = _Registry()
        self.mgr = self._manager()

    def tearDown(self):
        self.mgr.shutdown(timeout=10)
        super().tearDown()

    def _manager(self, **kw):
        kw.setdefault('pipeline_factory', self.reg.factory)
        return jobs.JobManager(**kw)

    def _spec(self, cid='sub-01', **kw):
        kw.setdefault('atlas_dir', str(self.atlas))
        return jobs.prepare_request(self.policy, str(self.data / f'{cid}.vtp'), str(self.out), **kw)

    def _run(self, cid='sub-01', mgr=None, **kw):
        mgr = mgr or self.mgr
        job_id = mgr.submit(self._spec(cid, **kw))['job_id']
        self.assertTrue(mgr.wait(job_id, 30))
        return mgr.status(job_id, include_tracts=True)

    def _blocker(self, cid):
        started, release = threading.Event(), threading.Event()

        def action():
            started.set()
            release.wait(30)
        self.reg.actions[cid] = action
        return started, release

    def test_prepare_request_checks(self):
        spec = self._spec(case_id='case-a', reg_mode='nonrig', gpu_devices='0, 1')
        self.assertEqual(spec['target'], str(self.out / 'case-a'))
        self.assertEqual((spec['atlas_family'], spec['atlas_dir']), ('org', str(self.atlas)))
        self.assertEqual(spec['gpu_devices'], '0,1')
        bad = [dict(case_id='../x'), dict(jobs=0), dict(gpu_devices='cuda:0'),
               dict(fiber_length=80, fiber_length_max=60), dict(keep_intermediates=3),
               dict(reg_mode='affine'), dict(atlas_family='other'), dict(outlier_std=float('nan'))]
        for kwargs in bad:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError):
                    self._spec(**kwargs)
        with self.assertRaises(core.PathPolicyError):
            jobs.prepare_request(core.PathPolicy([str(self.data)]), str(self.data / 'sub-01.vtp'),
                                 str(self.out), str(self.atlas))
        with self.assertRaises(FileNotFoundError):
            self._spec(transform=str(self.tmp / 'missing.tfm'))
        (self.out / 'sub-01').mkdir(parents=True)
        (self.out / 'sub-01' / 'qc_summary.json').write_text('{}')
        with self.assertRaises(FileExistsError):
            self._spec()

    def test_serial_lifecycle_and_status(self):
        started, release = self._blocker('sub-01')
        first = self.mgr.submit(self._spec('sub-01'))
        second = self.mgr.submit(self._spec('sub-02'))
        self.assertEqual(first['status'], 'queued')
        self.assertEqual(first['output_dir'], str(self.out / 'sub-01'))
        self.assertTrue(started.wait(10))
        running = self.mgr.status(first['job_id'])
        waiting = self.mgr.status(second['job_id'])
        self.assertEqual((running['status'], running['queue_position']), ('running', None))
        self.assertEqual((waiting['status'], waiting['queue_position']), ('queued', 1))
        self.assertIsNone(waiting['started_at'])
        release.set()
        self.assertTrue(self.mgr.wait(second['job_id'], 30))
        done = self.mgr.status(second['job_id'])
        self.assertEqual(done['status'], 'succeeded')
        self.assertIsNone(done['error'])
        self.assertEqual(done['result']['output_dir'], str(self.out / 'sub-02'))
        self.assertEqual(done['result']['qc_summary_path'], str(self.out / 'sub-02' / 'qc_summary.json'))
        self.assertNotIn('tracts', done['result']['qc_summary'])
        full = self.mgr.status(second['job_id'], include_tracts=True)
        self.assertIn('T_AF_left', full['result']['qc_summary']['tracts'])
        self.assertGreaterEqual(done['elapsed_seconds'], 0)
        # The first job started before the second one.
        self.assertLessEqual(self.mgr.status(first['job_id'])['started_at'], done['started_at'])
        with self.assertRaises(KeyError):
            self.mgr.status('wma-unknown')
        with self.assertRaises(ValueError):
            self.mgr.status(first['job_id'], tail_log_lines=jobs.TAIL_LOG_MAX + 1)

    def test_list_jobs(self):
        ids = [self._run(cid)['job_id'] for cid in ('sub-01', 'sub-02', 'sub-03')]
        res = self.mgr.list_jobs()
        self.assertEqual([j['job_id'] for j in res['jobs']], ids[::-1])
        self.assertEqual((res['total_tracked'], res['active_count'], res['queued_count']), (3, 0, 0))
        self.assertEqual(len(self.mgr.list_jobs(limit=2)['jobs']), 2)
        self.assertEqual(self.mgr.list_jobs(status='failed')['jobs'], [])
        for bad in (dict(status='done'), dict(limit=0), dict(limit=jobs.LIST_JOBS_MAX + 1)):
            with self.assertRaises(ValueError):
                self.mgr.list_jobs(**bad)

    def test_stage_progress_while_running_and_after(self):
        started, release = threading.Event(), threading.Event()

        def in_clustering():
            started.set()
            release.wait(30)
        self.reg.stage_hooks['sub-01'] = {'clustering': in_clustering}
        job_id = self.mgr.submit(self._spec('sub-01'))['job_id']
        queued = self.mgr.submit(self._spec('sub-02'))['job_id']
        self.assertTrue(started.wait(30))
        st = self.mgr.status(job_id)
        self.assertEqual((st['status'], st['stage'], st['stage_index'], st['stage_count']),
                         ('running', 'clustering', 4, 6))
        self.assertEqual([h['stage'] for h in st['stage_history']],
                         ['prepare', 'load_input', 'registration', 'clustering'])
        self.assertTrue(all(h['seconds'] is not None for h in st['stage_history'][:3]))
        self.assertIsNone(st['stage_history'][3]['seconds'])
        self.assertIsInstance(st['stage_elapsed_s'], float)
        self.assertIn('[wma-mcp] stage 4/6: clustering', st['log_tail'])
        listed = {j['job_id']: j for j in self.mgr.list_jobs()['jobs']}
        self.assertEqual(listed[job_id]['stage'], 'clustering')
        q = self.mgr.status(queued)
        self.assertEqual((q['stage'], q['stage_index'], q['stage_history']), (None, None, []))
        self.mgr.cancel(queued)
        self.assertIsNone(self.mgr.status(queued)['stage'])
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        st = self.mgr.status(job_id)
        self.assertEqual((st['status'], st['stage'], st['stage_index']), ('succeeded', 'output', 6))
        self.assertEqual(self.mgr.stage_names(job_id), list(jobs.job_stages()))
        self.assertTrue(all(h['seconds'] is not None for h in st['stage_history']))
        self.assertIsNone(st['stage_elapsed_s'])

    def test_failed_job_keeps_its_stage(self):
        def boom():
            raise RuntimeError('outlier step broke')
        self.reg.stage_hooks['sub-01'] = {'outlier_removal': boom}
        st = self._run('sub-01')
        self.assertEqual((st['status'], st['stage'], st['stage_index']),
                         ('failed', 'outlier_removal', 5))
        self.assertEqual(st['stage_history'][-1]['stage'], 'outlier_removal')
        self.assertIsNotNone(st['stage_history'][-1]['seconds'])
        self.assertEqual(st['error']['message'], 'outlier step broke')

    def test_cancel_queued_and_running_jobs(self):
        started, release = self._blocker('sub-01')
        ran = []
        self.reg.actions['sub-02'] = lambda: ran.append('sub-02')
        running = self.mgr.submit(self._spec('sub-01'))['job_id']
        queued = self.mgr.submit(self._spec('sub-02'))['job_id']
        last = self.mgr.submit(self._spec('sub-03'))['job_id']
        self.assertTrue(started.wait(10))
        self.assertEqual(self.mgr.status(last)['queue_position'], 2)

        res = self.mgr.cancel(queued)
        self.assertEqual((res['cancelled'], res['previous_status'], res['status']),
                         (True, 'queued', 'cancelled'))
        status = self.mgr.status(queued)
        self.assertEqual((status['status'], status['error'], status['result']),
                         ('cancelled', None, None))
        self.assertIsNotNone(status['finished_at'])
        self.assertIsNone(status['started_at'])
        self.assertTrue(self.mgr.is_done(queued))
        self.assertEqual(self.mgr.status(last)['queue_position'], 1)
        # A second cancel changes nothing; a running job stops at its next stage.
        again = self.mgr.cancel(queued)
        self.assertEqual((again['cancelled'], again['status']), (False, 'cancelled'))
        busy = self.mgr.cancel(running)
        self.assertEqual((busy['cancelled'], busy['cancel_requested'], busy['status']),
                         (False, True, 'running'))
        self.assertIn('current stage ends', busy['message'])
        self.assertTrue(self.mgr.status(running)['cancel_requested'])
        # The cancelled job's output target is free for a new job.
        resubmitted = self.mgr.submit(self._spec('sub-02'))['job_id']
        self.assertEqual([j['job_id'] for j in self.mgr.list_jobs(status='cancelled')['jobs']],
                         [queued])

        release.set()
        self.assertTrue(self.mgr.wait(running, 30))
        stopped = self.mgr.status(running)
        # Cancelled before its first pipeline stage: nothing ran, no error.
        self.assertEqual((stopped['status'], stopped['stage'], stopped['error'], stopped['result']),
                         ('cancelled', 'prepare', None, None))
        for job_id in (last, resubmitted):
            self.assertTrue(self.mgr.wait(job_id, 30))
            self.assertEqual(self.mgr.status(job_id)['status'], 'succeeded')
        self.assertEqual(ran, ['sub-02'])  # only the resubmitted job ran
        self.assertEqual(self.mgr.status(queued)['status'], 'cancelled')
        done = self.mgr.cancel(running)
        self.assertEqual((done['cancelled'], done['cancel_requested'], done['status']),
                         (False, False, 'cancelled'))
        self.assertEqual(self.mgr.cancel(last)['status'], 'succeeded')
        with self.assertRaises(KeyError):
            self.mgr.cancel('wma-unknown')

    def _stage_blocker(self, cid, stage):
        entered, release = threading.Event(), threading.Event()

        def hook():
            entered.set()
            release.wait(30)
        self.reg.stage_hooks.setdefault(cid, {})[stage] = hook
        return entered, release

    def test_cancel_stops_a_running_job_at_the_next_stage(self):
        store = self.tmp / 'state' / 'jobs.json'
        mgr, _ = self._store_manager(store)
        try:
            entered, release = self._stage_blocker('sub-01', 'registration')
            job_id = mgr.submit(self._spec('sub-01'))['job_id']
            self.assertTrue(entered.wait(10))
            res = mgr.cancel(job_id)
            self.assertEqual((res['cancel_requested'], res['status']), (True, 'running'))
            release.set()
            self.assertTrue(mgr.wait(job_id, 30))
            st = mgr.status(job_id, tail_log_lines=50)
            self.assertEqual((st['status'], st['stage'], st['error'], st['result']),
                             ('cancelled', 'registration', None, None))
            self.assertEqual([h['stage'] for h in st['stage_history']],
                             ['prepare', 'load_input', 'registration'])
            self.assertIn('[wma-mcp] cancelled in stage registration', st['log_tail'])
            # The resident pipeline is kept: the next job reuses it.
            self.assertFalse(self.reg.built[0].closed)
            again = self._run('sub-01', mgr=mgr)
            self.assertEqual(again['status'], 'succeeded')
            self.assertEqual(len(self.reg.built), 1)
        finally:
            mgr.shutdown(timeout=10)
        mgr2, _ = self._store_manager(store)
        try:
            back = mgr2.status(job_id)
            self.assertEqual((back['status'], back['stage'], back['error']),
                             ('cancelled', 'registration', None))
            self.assertNotIn('cancel_requested', back)
        finally:
            mgr2.shutdown(timeout=10)

    def test_cancel_in_the_last_stage_lets_the_job_succeed(self):
        entered, release = self._stage_blocker('sub-01', 'output')
        job_id = self.mgr.submit(self._spec('sub-01'))['job_id']
        self.assertTrue(entered.wait(10))
        self.assertTrue(self.mgr.cancel(job_id)['cancel_requested'])
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertEqual(self.mgr.status(job_id)['status'], 'succeeded')

    def test_clear_pipeline_cache(self):
        self._run('sub-01')
        first = self.reg.built[0]
        res = self.mgr.clear_pipeline_cache()
        self.assertEqual(res, {'closed_pipelines': 1, 'running_job_id': None,
                               'running_job_pipeline_closed_after_run': False})
        self.assertTrue(first.closed)
        self.assertEqual(self.mgr.clear_pipeline_cache()['closed_pipelines'], 0)
        self._run('sub-02')
        self.assertEqual(len(self.reg.built), 2)  # rebuilt after the clear
        second = self.reg.built[1]
        self.assertFalse(second.closed)

        # A pipeline in use is closed when its job ends, not put back in the cache.
        started, release = self._blocker('sub-03')
        job_id = self.mgr.submit(self._spec('sub-03'))['job_id']
        self.assertTrue(started.wait(10))
        res = self.mgr.clear_pipeline_cache()
        self.assertEqual(res, {'closed_pipelines': 0, 'running_job_id': job_id,
                               'running_job_pipeline_closed_after_run': True})
        self.assertFalse(second.closed)
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertEqual(self.mgr.status(job_id)['status'], 'succeeded')
        self.assertTrue(second.closed)
        self.assertEqual(len(self.mgr._cache), 0)
        self._run('sub-01', case_id='again')
        self.assertEqual(len(self.reg.built), 3)
        self.assertEqual(len(self.mgr._cache), 1)  # the cache still works

    def test_wait_timeout_does_not_cancel(self):
        started, release = self._blocker('sub-01')
        job_id = self.mgr.submit(self._spec())['job_id']
        self.assertTrue(started.wait(10))
        self.assertFalse(self.mgr.wait(job_id, 0.05))
        self.assertEqual(self.mgr.status(job_id)['status'], 'running')
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertEqual(self.mgr.status(job_id)['status'], 'succeeded')

    def test_same_target_conflict(self):
        started, release = self._blocker('sub-01')
        job_id = self.mgr.submit(self._spec())['job_id']
        with self.assertRaises(FileExistsError) as ctx:
            self.mgr.submit(self._spec())
        self.assertIn(job_id, str(ctx.exception))
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        # The fake pipeline writes nothing, so the target is free again.
        self.assertEqual(self._run('sub-01')['status'], 'succeeded')

    def test_failures_keep_the_worker_alive(self):
        def boom():
            raise ValueError('bad input')

        def legacy_exit():
            sys.exit(3)
        self.reg.actions.update({'sub-01': boom, 'sub-02': legacy_exit})
        failed = self._run('sub-01')
        self.assertEqual(failed['status'], 'failed')
        self.assertIsNone(failed['result'])
        self.assertEqual(failed['error'], {'type': 'ValueError', 'message': 'bad input'})
        exited = self._run('sub-02')
        self.assertEqual(exited['error']['type'], 'SystemExit')
        self.assertEqual(self._run('sub-03')['status'], 'succeeded')

    def test_stdout_is_captured_into_the_job_log(self):
        sink = io.StringIO()
        tee = jobs.LogTee(sink, self.mgr)
        old = sys.stdout
        sys.stdout = tee
        try:
            self.reg.actions['sub-01'] = lambda: print('stage one\nstage two')
            res = self._run('sub-01')
        finally:
            sys.stdout = old
        printed = [line for line in res['log_tail'] if not line.startswith('[wma-mcp] stage ')]
        self.assertEqual(printed[-2:], ['stage one', 'stage two'])
        self.assertIn('stage two', sink.getvalue())
        self.assertEqual(self.mgr.status(res['job_id'], tail_log_lines=0)['log_tail'], [])

    # ----- job store ----------------------------------------------------
    def _store_manager(self, store, **kw):
        with mock.patch('sys.stderr', new_callable=io.StringIO) as err:
            mgr = self._manager(job_store=str(store), **kw)
        return mgr, err.getvalue()

    def test_job_table_survives_a_restart_and_unfinished_jobs_come_back_failed(self):
        store = self.tmp / 'state' / 'jobs.json'
        mgr, _ = self._store_manager(store)
        try:
            self.assertEqual(mgr.store_info['persistent'], True)
            ok = self._run('sub-01', mgr=mgr)
            self.reg.actions['sub-02'] = lambda: (_ for _ in ()).throw(ValueError('bad input'))
            bad = self._run('sub-02', mgr=mgr)
            started, release = self._blocker('sub-03')
            running_id = mgr.submit(self._spec('sub-03'))['job_id']
            self.assertTrue(started.wait(10))
            queued_id = mgr.submit(self._spec('sub-01', case_id='later'))['job_id']
            # What the file holds if the server is killed now.
            snapshot = store.read_bytes()
            self.assertEqual(oct(store.stat().st_mode & 0o777), '0o600')
            running_stage = mgr.status(running_id)['stage']
            release.set()
            self.assertTrue(mgr.wait(queued_id, 30))
        finally:
            mgr.shutdown(timeout=10)
        store.write_bytes(snapshot)

        mgr2, _ = self._store_manager(store)
        try:
            self.assertEqual((mgr2.store_info['restored_jobs'], mgr2.store_info['marked_failed']),
                             (4, 2))
            again = mgr2.status(ok['job_id'], include_tracts=True)
            for key in ('status', 'result', 'created_at', 'finished_at', 'elapsed_seconds',
                        'stage', 'stage_history', 'case_id'):
                self.assertEqual(again[key], ok[key], key)
            self.assertEqual(mgr2.status(bad['job_id'])['error'], bad['error'])
            lost = mgr2.status(running_id)
            self.assertEqual((lost['status'], lost['error']['message'], lost['stage']),
                             ('failed', jobs.RESTART_FAILURE, running_stage))
            self.assertIn(jobs.RESTART_FAILURE, lost['log_tail'][-1])
            self.assertEqual(mgr2.status(queued_id)['error']['message'], jobs.RESTART_FAILURE)
            self.assertEqual(mgr2.list_jobs()['total_tracked'], 4)
            # Nothing reruns, the targets are free and new jobs continue the sequence.
            self.assertEqual(len(self.reg.run_settings), 4)  # the 4 runs of the first manager
            new = self._run('sub-03', mgr=mgr2)
            self.assertEqual(new['status'], 'succeeded')
            self.assertGreater(mgr2._jobs[new['job_id']].seq, mgr2._jobs[queued_id].seq)
        finally:
            mgr2.shutdown(timeout=10)
        saved = json.loads(store.read_text())
        self.assertEqual([r['status'] for r in saved['jobs']],
                         ['succeeded', 'failed', 'failed', 'failed', 'succeeded'])

        mgr3, _ = self._store_manager(store, max_jobs=2)  # the cap applies on restore
        try:
            self.assertEqual([j['job_id'] for j in mgr3.list_jobs()['jobs']],
                             [new['job_id'], queued_id])
        finally:
            mgr3.shutdown(timeout=10)

    def test_a_second_manager_neither_reads_nor_writes_a_locked_store(self):
        store = self.tmp / 'jobs.json'
        owner, _ = self._store_manager(store)
        try:
            started, release = self._blocker('sub-01')
            live = owner.submit(self._spec('sub-01'))['job_id']
            self.assertTrue(started.wait(10))
            before = store.read_bytes()
            other, warning = self._store_manager(store)
            try:
                self.assertFalse(other.store_info['persistent'])
                self.assertIn('another wma mcp server', other.store_info['reason'])
                self.assertIn('not kept across restarts', warning)
                self.assertEqual(other.list_jobs()['total_tracked'], 0)
                self.assertEqual(self._run('sub-02', mgr=other)['status'], 'succeeded')
                self.assertEqual(store.read_bytes(), before)
            finally:
                other.shutdown(timeout=10)
            self.assertEqual(owner.status(live)['status'], 'running')
            release.set()
            self.assertTrue(owner.wait(live, 30))
        finally:
            owner.shutdown(timeout=10)

    def test_unreadable_store_is_moved_aside_and_a_newer_one_left_alone(self):
        store = self.tmp / 'jobs.json'
        store.write_text('{not json')
        mgr, warning = self._store_manager(store)
        try:
            self.assertTrue(mgr.store_info['persistent'])
            self.assertIn('moved it to', warning)
            aside = list(self.tmp.glob('jobs.json.corrupt-*'))
            self.assertEqual(len(aside), 1)
            self.assertEqual(aside[0].read_text(), '{not json')
        finally:
            mgr.shutdown(timeout=10)
        newer = json.dumps({'version': 99, 'jobs': []})
        store.write_text(newer)
        mgr, _ = self._store_manager(store)
        try:
            self.assertFalse(mgr.store_info['persistent'])
            self.assertIn('version 99', mgr.store_info['reason'])
            self._run('sub-01', mgr=mgr)
            self.assertEqual(store.read_text(), newer)
        finally:
            mgr.shutdown(timeout=10)

    def test_a_failed_save_does_not_fail_the_job(self):
        store = self.tmp / 'jobs.json'
        mgr, _ = self._store_manager(store)
        try:
            mgr._store.path = self.tmp / 'missing-dir' / 'jobs.json'  # every save now fails
            with mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                status = self._run('sub-01', mgr=mgr)
            self.assertEqual(status['status'], 'succeeded')
            self.assertIn('could not save the job table', err.getvalue())
        finally:
            mgr.shutdown(timeout=10)

    def test_pipeline_cache(self):
        self._run('sub-01')
        rel = os.path.relpath(str(self.atlas))
        self._run('sub-02', atlas_dir=rel)
        self.assertEqual(len(self.reg.built), 1)  # same atlas, other spelling: reused
        first = self.reg.built[0]
        self.assertEqual(first.kwargs['atlas_dir'], str(self.atlas))
        self.assertTrue(first.kwargs['atomic_publish'])
        self.assertNotIn('jobs', first.kwargs)  # per-run settings are not build arguments
        # Settings other than GPU ones go to each run: the pipeline is reused.
        self._run('sub-03', jobs=2, reg_mode='nonrig', outlier_sigma=10.0, verbose=True)
        self.assertEqual(len(self.reg.built), 1)
        cid, settings = self.reg.run_settings[-1]
        self.assertEqual((cid, settings['jobs'], settings['reg_mode'], settings['outlier_sigma'],
                          settings['verbose'], settings['keep_intermediates']),
                         ('sub-03', 2, 'nonrig', 10.0, True, 0))
        self.assertEqual(sorted(settings), sorted(jobs.RUN_FIELDS))
        # A GPU setting changes the resident tensors: a new pipeline replaces the old one.
        self._run('sub-01', case_id='again', gpu_float32=True)
        self.assertEqual(len(self.reg.built), 2)
        self.assertTrue(first.closed)
        self.assertTrue(self.reg.built[1].kwargs['gpu_float32'])

    def test_cache_capacity_zero_and_fatal_errors(self):
        mgr = self._manager(max_cached_pipelines=0)
        try:
            self._run('sub-01', mgr=mgr)
            self.assertTrue(self.reg.built[0].closed)
        finally:
            mgr.shutdown(timeout=10)

        class OutOfMemoryError(RuntimeError):
            pass

        def oom():
            raise OutOfMemoryError('CUDA out of memory')
        self.reg.built.clear()
        self.reg.actions['sub-02'] = oom
        self.assertEqual(self._run('sub-02')['status'], 'failed')
        self.assertTrue(self.reg.built[0].closed)
        self._run('sub-03')
        self.assertEqual(len(self.reg.built), 2)  # rebuilt after the fatal error

    def test_nonrigid_env_is_restored(self):
        seen = []
        self.reg.actions['sub-01'] = lambda: seen.append(os.environ.get(jobs.NONRIG_ENV))
        self.reg.actions['sub-02'] = self.reg.actions['sub-01']
        old = os.environ.pop(jobs.NONRIG_ENV, None)
        try:
            self._run('sub-01', nonrigid_analytic_grad=True)
            self.assertNotIn(jobs.NONRIG_ENV, os.environ)
            os.environ[jobs.NONRIG_ENV] = '1'
            self._run('sub-02', nonrigid_analytic_grad=False)
            self.assertEqual(os.environ[jobs.NONRIG_ENV], '1')
        finally:
            os.environ.pop(jobs.NONRIG_ENV, None)
            if old is not None:
                os.environ[jobs.NONRIG_ENV] = old
        self.assertEqual(seen, ['1', '0'])

    @unittest.skipIf(os.name == 'nt', 'staging cleanup is disabled on Windows')
    def test_stale_staging_cleanup(self):
        proc = subprocess.Popen([sys.executable, '-c', 'pass'])
        proc.wait()
        dead = proc.pid
        self.out.mkdir()
        names = [f'.staging_sub-01_{dead}', f'.staging_sub-01_{os.getpid()}',
                 f'.staging_sub-01_{os.getppid()}', f'.staging_sub-02_{dead}',
                 '.staging_sub-01_x', f'.staging_sub-01_1_{dead}']
        for name in names:
            (self.out / name).mkdir()
        self.assertEqual(jobs.cleanup_stale_staging(self.out, 'sub-01'),
                         [str(self.out / names[0])])
        left = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(left, sorted(names[1:]))
        # A job removes the stale directories of its own case before it runs.
        res = self._run('sub-02')
        self.assertFalse((self.out / names[3]).exists())
        self.assertTrue(any(names[3] in line for line in res['log_tail']), res['log_tail'])
        mgr = self._manager(staging_cleanup=False)
        try:
            (self.out / f'.staging_sub-03_{dead}').mkdir()
            self._run('sub-03', mgr=mgr)
            self.assertTrue((self.out / f'.staging_sub-03_{dead}').exists())
        finally:
            mgr.shutdown(timeout=10)

    def test_real_pipeline_end_to_end(self):
        from whitematteranalysis.pipelines import ORGParcellationPipeline
        built = []

        def factory(**kwargs):
            built.append(kwargs)
            return ORGParcellationPipeline(**kwargs)

        for i, cid in enumerate(('real-01', 'real-02')):
            _write_synthetic_subject(self.data / f'{cid}.vtp', seed_offset=i)
        mgr = self._manager(pipeline_factory=factory)
        try:
            for cid in ('real-01', 'real-02'):
                res = self._run(cid, mgr=mgr, gpu=False)
                self.assertEqual(res['status'], 'succeeded', res['error'])
                qc_path = Path(res['result']['qc_summary_path'])
                self.assertTrue(qc_path.is_file())
                self.assertEqual(json.loads(qc_path.read_text())['case_id'], cid)
                self.assertGreater(len(res['result']['qc_summary']['tracts']), 0)
        finally:
            mgr.shutdown(timeout=30)
        self.assertEqual(len(built), 1)
        self.assertEqual([p.name for p in self.out.iterdir() if p.name.startswith('.')], [])
        with self.assertRaises(FileExistsError):
            self._spec('real-01')

    def test_dead_worker_is_restarted_and_its_job_failed(self):
        # Kill the worker in its bookkeeping (after _execute): the job is left
        # 'running'. The next query must fail it, free the target and restart.
        real_finish, calls = self.mgr._finish, []

        def dying_finish(job, **kw):
            if not calls and threading.current_thread() is self.mgr._worker:
                calls.append(job.job_id)
                raise SystemExit('worker dies')
            return real_finish(job, **kw)
        self.mgr._finish = dying_finish
        with mock.patch.object(threading, 'excepthook', lambda args: None):
            job_id = self.mgr.submit(self._spec('sub-01'))['job_id']
            worker = self.mgr._worker
            worker.join(10)
        self.assertFalse(worker.is_alive())
        status = self.mgr.status(job_id)
        self.assertEqual((status['status'], status['error']['message']),
                         ('failed', 'The job worker thread died'))
        self.assertTrue(self.mgr._worker.is_alive())
        self.assertEqual(self._run('sub-01')['status'], 'succeeded')  # target was released

    def test_shutdown_fails_queued_jobs_and_closes_pipelines(self):
        self._run('sub-01')
        started, release = self._blocker('sub-02')
        running = self.mgr.submit(self._spec('sub-02'))['job_id']
        queued = self.mgr.submit(self._spec('sub-03'))['job_id']
        self.assertTrue(started.wait(10))
        staging = self.out / f'.staging_sub-02_{os.getpid()}'
        staging.mkdir(parents=True)
        self.mgr.shutdown()  # no join: the job is still running
        # Left for the worker (or later stale cleanup): rmtree here races os.replace.
        self.assertTrue(staging.exists())
        release.set()
        self.assertEqual(self.mgr.status(queued)['status'], 'failed')
        self.assertTrue(self.mgr.wait(running, 10))
        self.assertTrue(all(p.closed for p in self.reg.built))
        with self.assertRaises(RuntimeError):
            self.mgr.submit(self._spec('sub-01', case_id='again'))

    # ----- batch jobs ---------------------------------------------------
    def _batch_spec(self, **kw):
        kw.setdefault('atlas_dir', str(self.atlas))
        if 'input_files' not in kw:
            kw.setdefault('input_dir', str(self.data))
        return jobs.prepare_batch_request(self.policy, str(self.out), **kw)

    def test_cancel_a_running_batch(self):
        entered, release = self._stage_blocker('sub-02', 'clustering')
        job_id = self.mgr.submit(self._batch_spec())['job_id']
        self.assertTrue(entered.wait(10))
        self.assertTrue(self.mgr.cancel(job_id)['cancel_requested'])
        release.set()
        self.assertTrue(self.mgr.wait(job_id, 30))
        st = self.mgr.status(job_id)
        self.assertEqual((st['status'], st['case_id'], st['stage'], st['error']),
                         ('cancelled', 'sub-02', 'clustering', None))
        self.assertIsNone(st['result'])  # this fake writes no batch_qc_summary.json
        self.assertEqual([cid for cid, _ in self.reg.run_settings], ['sub-01', 'sub-02'])
        self.assertFalse(self.reg.built[0].closed)

    def test_cancelled_batch_result_reads_only_this_runs_summary(self):
        spec = self._batch_spec()
        path = self.out / 'batch_qc_summary.json'
        started = time.time()
        self.assertIsNone(jobs._cancelled_batch_result(spec, started))
        self.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            'total_subjects': 3, 'succeeded_subjects': 1, 'failed_subjects': 0,
            'skipped_subjects': 0, 'total_wall_seconds': 1.5,
            'subjects': [{'case_id': 'sub-01', 'status': 'ok'},
                         {'case_id': 'sub-02', 'status': 'interrupted',
                          'error': 'JobCancelled: cancelled before stage clustering'}]}))
        res = jobs._cancelled_batch_result(spec, started)
        self.assertEqual((res['total_subjects'], res['succeeded_subjects'], res['errors']),
                         (3, 1, {}))
        self.assertEqual(res['subjects'][1], {'case_id': 'sub-02', 'status': 'interrupted'})
        os.utime(path, (started - 600, started - 600))  # a summary of an earlier run
        self.assertIsNone(jobs._cancelled_batch_result(spec, started))

    def test_batch_request_checks(self):
        spec = self._batch_spec()
        self.assertEqual(spec['kind'], 'batch')
        self.assertEqual(spec['case_ids'], ['sub-01', 'sub-02', 'sub-03'])
        self.assertEqual(spec['inputs'][1], ['sub-02', str(self.data / 'sub-02.vtp')])
        self.assertEqual(spec['targets'], [str(self.out / c) for c in spec['case_ids']]
                         + [str(self.out / 'batch_qc_summary.json')])
        picked = self._batch_spec(input_files=[str(self.data / 'sub-03.vtp')])
        self.assertEqual(picked['case_ids'], ['sub-03'])
        for kwargs in (dict(input_dir=None),
                       dict(input_dir=str(self.data), input_files=[str(self.data / 'sub-01.vtp')]),
                       dict(input_files=str(self.data / 'sub-01.vtp'))):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError):
                    self._batch_spec(**kwargs)
        other = self.tmp / 'other'
        other.mkdir()
        (other / 'sub-01.vtk').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'Duplicate case_id'):
            self._batch_spec(input_files=[str(self.data / 'sub-01.vtp'), str(other / 'sub-01.vtk')])
        # A link inside an allowed directory that points outside the roots is refused.
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / 'sub-09.vtp'
            target.write_bytes(b'x')
            (self.data / 'sub-09.vtp').symlink_to(target)
            with self.assertRaises(core.PathPolicyError):
                self._batch_spec()
            (self.data / 'sub-09.vtp').unlink()
        empty = self.tmp / 'empty'
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            self._batch_spec(input_dir=str(empty))
        # A transform directory must hold a file for each subject that will run.
        tdir = self.tmp / 'tfms'
        tdir.mkdir()
        for cid in ('sub-01', 'sub-02'):
            (tdir / f'{cid}.tfm').write_text('x')
        with self.assertRaisesRegex(FileNotFoundError, 'sub-03'):
            self._batch_spec(transform=str(tdir))
        (self.out / 'sub-03').mkdir(parents=True)
        (self.out / 'sub-03' / 'qc_summary.json').write_text('{}')
        with self.assertRaises(FileExistsError):
            self._batch_spec()
        # skip_existing: sub-03 is left to run_batch, so its transform is not needed.
        self.assertTrue(self._batch_spec(transform=str(tdir), skip_existing=True)['skip_existing'])
        # An earlier batch summary is not replaced unless the batch is resumed.
        (self.out / 'batch_qc_summary.json').write_text('{}')
        with self.assertRaisesRegex(FileExistsError, 'batch_qc_summary'):
            self._batch_spec(input_files=[str(self.data / 'sub-01.vtp')])
        self.assertTrue(self._batch_spec(skip_existing=True)['skip_existing'])

    def test_real_batch_through_the_job_manager_then_skip_existing(self):
        data = self.tmp / 'real'
        data.mkdir()
        for i, cid in enumerate(('sub-A', 'sub-B'), start=1):
            _write_synthetic_subject(data / f'{cid}.vtp', seed_offset=i)
        mgr = jobs.JobManager()  # the real ORGParcellationPipeline
        try:
            results = []
            for skip in (False, True):
                spec = self._batch_spec(input_dir=str(data), gpu=False, skip_existing=skip)
                job_id = mgr.submit(spec)['job_id']
                self.assertTrue(mgr.wait(job_id, 300))
                status = mgr.status(job_id, tail_log_lines=200)
                self.assertEqual(status['status'], 'succeeded', status['error'])
                results.append(status['result'])
        finally:
            mgr.shutdown(timeout=10)
        first, again = results
        self.assertEqual((first['succeeded_subjects'], first['skipped_subjects']), (2, 0))
        self.assertTrue(Path(first['summary_path']).is_file())
        self.assertTrue((self.out / 'sub-A' / 'qc_summary.json').is_file())
        self.assertEqual((again['succeeded_subjects'], again['skipped_subjects']), (0, 2))
        self.assertEqual(again['subjects'], [{'case_id': 'sub-A', 'status': 'skipped'},
                                             {'case_id': 'sub-B', 'status': 'skipped'}])

    def test_batch_job_reports_subject_and_stage(self):
        gate, release = threading.Event(), threading.Event()

        def hold():
            gate.set()
            release.wait(30)
        self.reg.stage_hooks['sub-02'] = {'clustering': hold}
        spec = self._batch_spec()
        submitted = self.mgr.submit(spec)
        self.assertEqual((submitted['kind'], submitted['subject_count']), ('batch', 3))
        self.assertTrue(gate.wait(10))
        running = self.mgr.status(submitted['job_id'])
        self.assertEqual(
            (running['kind'], running['case_id'], running['subject_index'],
             running['subject_count'], running['stage'], running['stage_index']),
            ('batch', 'sub-02', 2, 3, 'clustering', 4))
        # The history covers the current subject only.
        self.assertEqual([e['stage'] for e in running['stage_history']],
                         ['load_input', 'registration', 'clustering'])
        self.assertIn('[wma-mcp] subject 2/3 sub-02: stage 4/6: clustering', running['log_tail'])
        # Every subject directory and the batch summary are reserved.
        with self.assertRaisesRegex(FileExistsError, 'already used by job'):
            self.mgr.submit(self._spec('sub-03'))
        extra = self.tmp / 'extra'
        extra.mkdir()
        (extra / 'sub-04.vtp').write_bytes(b'x')
        with self.assertRaisesRegex(FileExistsError, 'batch_qc_summary'):
            self.mgr.submit(self._batch_spec(input_files=[str(extra / 'sub-04.vtp')]))
        release.set()
        self.assertTrue(self.mgr.wait(submitted['job_id'], 30))
        done = self.mgr.status(submitted['job_id'])
        self.assertEqual((done['status'], done['case_id'], done['stage']),
                         ('succeeded', 'sub-03', 'output'))
        result = done['result']
        self.assertEqual((result['succeeded_subjects'], result['failed_subjects']), (3, 0))
        self.assertEqual(result['subjects'][0], {'case_id': 'sub-01', 'status': 'ok'})
        self.assertNotIn('qc_summary', result)
        # The job ran exactly the pairs fixed at submit time.
        self.assertEqual([list(pair) for pair in self.reg.batch_calls[0][0]], spec['inputs'])
        self.assertEqual(self._run('sub-03')['status'], 'succeeded')  # targets released

    def test_batch_with_failed_subjects_ends_failed_with_counts(self):
        def fail():
            raise RuntimeError('bad input')
        # sub-01 fails in load_input; sub-02 must still get its own load_input entry.
        self.reg.stage_hooks['sub-01'] = {'load_input': fail}
        job_id = self.mgr.submit(self._batch_spec(continue_on_error=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 30))
        status = self.mgr.status(job_id, tail_log_lines=200)
        self.assertEqual((status['status'], status['error']['type']),
                         ('failed', 'BatchSubjectsFailed'))
        self.assertEqual((status['result']['failed_subjects'], status['result']['errors']),
                         (1, {'sub-01': 'RuntimeError: bad input'}))
        self.assertIn('[wma-mcp] subject 2/3 sub-02: stage 2/6: load_input', status['log_tail'])
        # Without continue_on_error the first failure ends the job.
        self.reg.stage_hooks['sub-02'] = {'registration': fail}
        stopped = self.mgr.submit(self._batch_spec(input_files=[
            str(self.data / 'sub-02.vtp'), str(self.data / 'sub-03.vtp')]))['job_id']
        self.assertTrue(self.mgr.wait(stopped, 30))
        status = self.mgr.status(stopped)
        self.assertEqual((status['status'], status['case_id'], status['stage']),
                         ('failed', 'sub-02', 'registration'))
        self.assertEqual(status['error']['message'], 'bad input')

    def test_batch_out_of_memory_drops_the_cached_pipeline(self):
        def oom():
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
        self.reg.stage_hooks['sub-02'] = {'clustering': oom}
        job_id = self.mgr.submit(self._batch_spec(continue_on_error=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertEqual(self.mgr.status(job_id)['result']['failed_subjects'], 1)
        self.assertEqual(len(self.mgr._cache), 0)
        self.assertTrue(self.reg.built[0].closed)
        del self.reg.stage_hooks['sub-02']
        self.out = self.tmp / 'out2'
        job_id = self.mgr.submit(self._batch_spec(continue_on_error=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertEqual(len(self.mgr._cache), 1)


# A stand-in for the 3D Slicer executable: stdlib only (the launcher drops
# PYTHONPATH). It records its arguments, then copies its partition of the inputs
# to the output directory and to each split folder. MODE 'fail' exits 1 after a
# log line; 'hang' writes its pid and sleeps; 'straggle' fails partition 0 and
# writes partition 1 after 3 s.
_FAKE_SLICER = """#!{python}
import glob, json, os, shutil, sys, time
MODE = {mode!r}
args = sys.argv[1:]
i = args.index('--python-script')
polydata, transform, inverse, outdir, part, parts = args[i + 2:i + 8]
split = args[args.index('--split-output-directory') + 1] if '--split-output-directory' in args else None
with open({calls!r}, 'a') as stream:
    stream.write(json.dumps(args) + '\\n')
if MODE == 'hang':
    with open({calls!r} + '.pid', 'w') as stream:
        stream.write(str(os.getpid()))
    time.sleep(60)
if MODE == 'fail' or (MODE == 'straggle' and part == '0'):
    print('fake slicer: could not load transform ' + transform, flush=True)
    sys.exit(1)
if MODE == 'straggle':
    time.sleep(3)
if MODE == 'tensor':  # the real helper's refusal, as its traceback ends
    print('Traceback (most recent call last):', flush=True)
    print('RuntimeError: ' + polydata + ' has tensor data (tensor1). Pure-Python hardening '
          'rotates them (--pure-python, or auto when it reads the transform); or pass '
          '--drop-tensors to leave them out of the outputs.', flush=True)
    sys.exit(1)
if os.path.isfile(polydata):  # -ts: one file per worker, as the real helper
    files = [polydata]
else:
    files = sorted(glob.glob(os.path.join(polydata, '*.vtk')) + glob.glob(os.path.join(polydata, '*.vtp')))
for path in files[int(part)::int(parts)]:
    shutil.copy(path, outdir)
    for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural'):
        if split:
            shutil.copy(path, os.path.join(split, folder))
"""


def _run_line(status):
    return next(line for line in status['log_tail'] if line.startswith('[wma-mcp] run: '))


def _hemisphere_polydata(shift=0.0):
    """Two fibers, left and right (HemisphereLocation 1 and 2), and one commissural (3)."""
    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    hemi = vtk.vtkFloatArray()
    hemi.SetName('HemisphereLocation')
    for label, xs in ((1.0, (-10.0, -12.0)), (2.0, (10.0, 12.0)), (3.0, (-5.0, 5.0))):
        lines.InsertNextCell(2)
        for x in xs:
            lines.InsertCellPoint(points.InsertNextPoint(x + shift, 1.0, 0.0))
            hemi.InsertNextValue(label)
    pd = vtk.vtkPolyData()
    pd.SetPoints(points)
    pd.SetLines(lines)
    pd.GetPointData().AddArray(hemi)
    return pd


class HardenJobTests(_TmpDirCase):
    """wma_harden_transform jobs; these run the real wm_harden_transform.py (3D Slicer
    is a stand-in script)."""

    AFFINE = ('#Insight Transform File V1.0\n#Transform 0\n'
              'Transform: AffineTransform_double_3_3\n'
              'Parameters: 1 0.1 0 0 1 0 0 0 1.2 5 -3 2\nFixedParameters: 0 0 0\n')

    def setUp(self):
        super().setUp()
        self.inp = self.tmp / 'in'
        self.inp.mkdir()
        self.out = self.tmp / 'out'
        _write_vtp(_polydata(), self.inp / 'a.vtp')
        _write_vtp(_polydata(n_fibers=2), self.inp / 'b.vtp')
        self.tfm = self.tmp / 'affine.tfm'
        self.tfm.write_text(self.AFFINE)
        self.policy = core.PathPolicy([str(self.tmp)])
        self.mgr = jobs.JobManager(pipeline_factory=lambda **kw: None)

    def tearDown(self):
        self.mgr.shutdown(timeout=10)
        super().tearDown()

    def _spec(self, **kw):
        return jobs.prepare_harden_request(self.policy, str(self.inp), str(self.out),
                                           str(self.tfm), **kw)

    def test_request_checks(self):
        spec = self._spec(inverse=True)
        self.assertEqual((spec['kind'], spec['files'], spec['inverse']),
                         ('harden', ['a.vtp', 'b.vtp'], True))
        with self.assertRaisesRegex(ValueError, 'differ'):
            jobs.prepare_harden_request(self.policy, str(self.inp), str(self.inp), str(self.tfm))
        euler = self.tmp / 'euler.tfm'
        euler.write_text('#Insight Transform File V1.0\n#Transform 0\n'
                         'Transform: Euler3DTransform_double_3_3\n'
                         'Parameters: 0 0 0 1 2 3\nFixedParameters: 0 0 0\n')
        with self.assertRaisesRegex(ValueError, 'Pure-Python hardening cannot read.*no 3D Slicer'):
            jobs.prepare_harden_request(self.policy, str(self.inp), str(self.out), str(euler))
        empty = self.tmp / 'empty'
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            jobs.prepare_harden_request(self.policy, str(empty), str(self.out), str(self.tfm))
        with self.assertRaises(core.PathPolicyError):
            jobs.prepare_harden_request(core.PathPolicy([str(self.inp)]), str(self.inp),
                                        str(self.out), str(self.tfm))
        # The script globs *.vtk and *.vtp, so an upper-case suffix is not an input.
        (self.inp / 'C.VTP').write_bytes(b'x')
        self.assertEqual(self._spec()['files'], ['a.vtp', 'b.vtp'])
        self.out.mkdir()
        (self.out / 'b.vtp').write_bytes(b'old')
        with self.assertRaisesRegex(FileExistsError, 'b.vtp'):
            self._spec()
        self.assertTrue(self._spec(skip_existing=True)['skip_existing'])

    def test_request_engine_transform_dir_and_split_checks(self):
        euler = self.tmp / 'euler.tfm'
        euler.write_text(self.AFFINE.replace('AffineTransform_double_3_3', 'Euler3DTransform_double_3_3'))
        spec = lambda tfm, **kw: jobs.prepare_harden_request(  # noqa: E731
            self.policy, str(self.inp), str(self.out), str(tfm), **kw)
        self.assertEqual(spec(self.tfm)['engine'], 'pure_python')
        self.assertEqual(spec(self.tfm, slicer_configured=True)['engine'], 'pure_python')
        # auto falls back to Slicer only for a transform pure Python cannot read.
        self.assertEqual(spec(euler, slicer_configured=True)['engine'], 'slicer')
        self.assertEqual(spec(euler, engine='slicer', slicer_configured=True)['engine'], 'slicer')
        self.assertEqual(spec(self.tfm, engine='slicer', slicer_configured=True)['engine'], 'slicer')
        with self.assertRaisesRegex(ValueError, "engine='auto' or 'slicer'"):
            spec(euler, engine='pure_python', slicer_configured=True)
        with self.assertRaisesRegex(ValueError, 'has none'):
            spec(self.tfm, engine='slicer')
        with self.assertRaisesRegex(ValueError, 'engine must be one of'):
            spec(self.tfm, engine='itk')

        # A directory pairs its sorted *.tfm files with the sorted inputs (-ts).
        tdir = self.tmp / 'tfms'
        tdir.mkdir()
        (tdir / 'itk_txform_a.tfm').write_text(self.AFFINE)
        with self.assertRaisesRegex(ValueError, '1 .tfm files for 2 input files'):
            spec(tdir)
        (tdir / 'z.tfm').write_text(self.AFFINE)
        (tdir / 'notes.txt').write_text('not a transform')
        (tdir / 'x.TFM').write_text(self.AFFINE)  # the script's glob skips it, so do we
        got = spec(tdir)
        self.assertTrue(got['transform_is_dir'])
        self.assertEqual(got['transform_pairs'], [['a.vtp', 'itk_txform_a.tfm'], ['b.vtp', 'z.tfm']])
        self.assertEqual(len(got['warnings']), 1)
        self.assertIn("'b'", got['warnings'][0])
        (tdir / 'z.tfm').write_text(euler.read_text())
        with self.assertRaisesRegex(ValueError, 'cannot read 1 transform'):
            spec(tdir)
        self.assertEqual(spec(tdir, slicer_configured=True)['engine'], 'slicer')
        empty = self.tmp / 'no-tfms'
        empty.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, 'No .tfm files'):
            spec(empty)

        # 3D Slicer 5.10.0 cannot load a composite block with a FixedParameters line.
        composite = self.tmp / 'composite.tfm'
        composite.write_text(self.AFFINE.replace(
            '#Transform 0\n', '#Transform 0\nTransform: CompositeTransform_double_3_3\n'
            'Parameters:\nFixedParameters:\n#Transform 1\n', 1))
        self.assertEqual(spec(composite, slicer_configured=True)['engine'], 'pure_python')
        with self.assertRaisesRegex(ValueError, "3D Slicer cannot read .*engine='pure_python'"):
            spec(composite, engine='slicer', slicer_configured=True)

        split = self.tmp / 'split'
        got = spec(self.tfm, split_output_dir=str(split))
        self.assertEqual((got['split_output_dir'], got['targets']),
                         (str(split), [str(self.out), str(split)]))
        self.assertEqual(spec(self.tfm, split_output_dir=str(self.out))['targets'], [str(self.out)])
        with self.assertRaisesRegex(ValueError, 'split_output_dir must differ'):
            spec(self.tfm, split_output_dir=str(self.inp))
        (split / 'tracts_commissural').mkdir(parents=True)
        (split / 'tracts_commissural' / 'a.vtp').write_bytes(b'old')
        with self.assertRaisesRegex(FileExistsError, 'tracts_commissural/a.vtp'):
            spec(self.tfm, split_output_dir=str(split))
        self.assertTrue(spec(self.tfm, split_output_dir=str(split), skip_existing=True)['skip_existing'])

    def test_skip_existing_resumes_a_cancelled_run(self):
        first = self.mgr.submit(self._spec())['job_id']
        self.assertTrue(self.mgr.wait(first, 120))
        # What a cancel mid-write leaves: no marker, no c.vtp, c's temporary file.
        _write_vtp(_polydata(n_fibers=3), self.inp / 'c.vtp')
        (self.out / 'transform_complete.log').unlink()
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        partial = self.out / ('.c.partial-%d-1.vtp' % dead.pid)
        partial.write_bytes(b'<?xml')
        again = self.mgr.submit(self._spec(skip_existing=True))['job_id']
        self.assertTrue(self.mgr.wait(again, 120))
        st = self.mgr.status(again, tail_log_lines=200)
        self.assertEqual(st['status'], 'succeeded', st['log_tail'])
        self.assertIn('Removed 1 partial file(s) of an earlier run.', st['log_tail'])
        self.assertFalse(partial.exists())
        self.assertEqual(wma.io.read_polydata(str(self.out / 'c.vtp')).GetNumberOfLines(), 3)

    def test_transform_dir_hardens_each_input_with_its_transform(self):
        tdir = self.tmp / 'tfms'
        tdir.mkdir()
        (tdir / 'a.tfm').write_text(self.AFFINE)
        (tdir / 'b.tfm').write_text(self.AFFINE.replace('5 -3 2', '-20 7 1'))
        submitted = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(tdir), jobs=2))
        self.assertEqual(submitted['transform_pairs'], [['a.vtp', 'a.tfm'], ['b.vtp', 'b.tfm']])
        self.assertTrue(self.mgr.wait(submitted['job_id'], 120))
        status = self.mgr.status(submitted['job_id'], tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status['log_tail'])
        self.assertIn(' -ts ', _run_line(status))
        for name, tfm in (('a.vtp', 'a.tfm'), ('b.vtp', 'b.tfm')):
            tx = wma.transform.read_itk_transform_ras(str(tdir / tfm))
            expected = wma.transform.apply_transform_to_polydata(
                wma.io.read_polydata(str(self.inp / name)), tx)
            got = wma.io.read_polydata(str(self.out / name))
            for i in range(expected.GetNumberOfPoints()):
                for gv, ev in zip(got.GetPoint(i), expected.GetPoint(i)):
                    self.assertAlmostEqual(gv, ev, places=4)

    def test_split_output_dir_writes_the_hemisphere_files(self):
        hemi_in = self.tmp / 'hemi-in'
        hemi_in.mkdir()
        _write_vtp(_hemisphere_polydata(), hemi_in / 'c1.vtp')
        _write_vtp(_hemisphere_polydata(shift=0.5), hemi_in / 'c2.vtp')
        split = self.tmp / 'split'
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(hemi_in), str(self.out), str(self.tfm),
            split_output_dir=str(split)))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id, tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status['log_tail'])
        self.assertEqual(status['result']['split_output_dir'], str(split))
        for folder in jobs.SPLIT_FOLDERS:
            for name in ('c1.vtp', 'c2.vtp'):
                self.assertEqual(wma.io.read_polydata(str(split / folder / name)).GetNumberOfLines(), 1)
        # Without HemisphereLocation the split fails the job (after the hardened files).
        out2 = self.tmp / 'out2'
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(out2), str(self.tfm),
            split_output_dir=str(self.tmp / 'split2')))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id)
        self.assertEqual(status['status'], 'failed')
        self.assertIn('HemisphereLocation', status['error']['message'])

    def _slicer_manager(self, mode='copy'):
        calls = self.tmp / f'slicer-{mode}.jsonl'
        fake = self.tmp / f'Slicer-{mode}'
        fake.write_text(_FAKE_SLICER.format(python=sys.executable, mode=mode, calls=str(calls)))
        fake.chmod(0o755)
        self.mgr.shutdown(timeout=10)
        # no_xvfb: Linux CI has no DISPLAY, and the fake needs no X server.
        self.mgr = jobs.JobManager(pipeline_factory=lambda **kw: None, slicer=str(fake),
                                   no_xvfb=True)
        return calls

    def test_slicer_engine_runs_one_worker_per_partition(self):
        calls = self._slicer_manager()
        split = self.tmp / 'split'
        submitted = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), inverse=True, jobs=2,
            engine='slicer', split_output_dir=str(split), slicer_configured=True))
        self.assertEqual(submitted['engine'], 'slicer')
        self.assertTrue(self.mgr.wait(submitted['job_id'], 120))
        status = self.mgr.status(submitted['job_id'], tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status['log_tail'])
        self.assertEqual(status['result']['engine'], 'slicer')
        self.assertIn('--no-xvfb', _run_line(status))
        self.assertNotIn('--pure-python', _run_line(status))
        runs = sorted(json.loads(line) for line in calls.read_text().splitlines())
        self.assertEqual(len(runs), 2)
        for index, args in enumerate(runs):
            i = args.index('--python-script')
            self.assertEqual(args[i + 2:i + 8], [str(self.inp), str(self.tfm), '1',
                                                 str(self.out), str(index), '2'])
            self.assertEqual(args[args.index('--split-output-directory') + 1], str(split))
        for name in ('a.vtp', 'b.vtp'):
            self.assertTrue((self.out / name).is_file())
            for folder in jobs.SPLIT_FOLDERS:
                self.assertTrue((split / folder / name).is_file())
        self.assertEqual(list(self.out.glob('wma-harden-*')), [])  # logs removed on success

    def test_slicer_engine_with_a_transform_dir_pairs_each_file(self):
        calls = self._slicer_manager()
        tdir = self.tmp / 'tfms'
        tdir.mkdir()
        (tdir / 'a.tfm').write_text(self.AFFINE)
        (tdir / 'b.tfm').write_text(self.AFFINE.replace('5 -3 2', '-20 7 1'))
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(tdir), jobs=2, engine='slicer',
            slicer_configured=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id, tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status['log_tail'])
        runs = [json.loads(line) for line in calls.read_text().splitlines()]
        pairs = sorted(tuple(args[args.index('--python-script') + 2:
                                  args.index('--python-script') + 4]) for args in runs)
        self.assertEqual(pairs, [(str(self.inp / 'a.vtp'), str(tdir / 'a.tfm')),
                                 (str(self.inp / 'b.vtp'), str(tdir / 'b.tfm'))])

    def test_slicer_failure_stops_the_other_workers(self):
        self._slicer_manager('straggle')
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), jobs=2, engine='slicer',
            slicer_configured=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        self.assertEqual(self.mgr.status(job_id)['status'], 'failed')
        # The job has ended and released output_dir: no worker may write there now.
        threading.Event().wait(4)
        self.assertEqual(sorted(p.name for p in self.out.glob('*.vtp')), [])

    def test_slicer_failure_copies_the_worker_log_tail(self):
        self._slicer_manager('fail')
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), engine='slicer',
            slicer_configured=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id, tail_log_lines=200)
        self.assertEqual(status['status'], 'failed')
        self.assertIn('exited with code', status['error']['message'])
        self.assertIn('fake slicer: could not load transform', '\n'.join(status['log_tail']))

    def test_slicer_tensor_refusal_is_the_job_error(self):
        calls = self._slicer_manager('tensor')
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), engine='slicer',
            slicer_configured=True))['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id)
        self.assertEqual(status['status'], 'failed')
        message = status['error']['message']
        self.assertIn('exited with code', message)
        self.assertIn('has tensor data (tensor1)', message)
        # The MCP job never keeps tensors unrotated: that flag is only for wma org.
        for line in calls.read_text().splitlines():
            self.assertNotIn('--keep-tensors-unrotated', json.loads(line))
        self.assertIn("rotates them (engine='pure_python', or 'auto' when it reads the transform); "
                      'or pass drop_tensors=True', message)

    def test_shutdown_stops_the_slicer_workers(self):
        calls = self._slicer_manager('hang')
        pid_file = Path(str(calls) + '.pid')
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), engine='slicer',
            slicer_configured=True))['job_id']
        for _ in range(400):
            if pid_file.is_file() and pid_file.read_text():
                break
            threading.Event().wait(0.05)
        pid = int(pid_file.read_text())
        self.mgr.shutdown(timeout=10)
        self.assertEqual(self.mgr.status(job_id)['status'], 'failed')
        for _ in range(100):  # the worker is a grandchild: init reaps it
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            threading.Event().wait(0.05)
        else:
            os.kill(pid, 9)
            self.fail('the Slicer worker outlived the server shutdown')

    def _wait_for_pid(self, pid_file):
        for _ in range(400):
            if pid_file.is_file() and pid_file.read_text():
                return int(pid_file.read_text())
            threading.Event().wait(0.05)
        self.fail('the fake Slicer did not start')

    def _assert_gone(self, pid):
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            threading.Event().wait(0.05)
        os.kill(pid, 9)
        self.fail('the Slicer worker outlived the cancel')

    def test_cancel_stops_a_running_harden_job(self):
        calls = self._slicer_manager('hang')
        job_id = self.mgr.submit(jobs.prepare_harden_request(
            self.policy, str(self.inp), str(self.out), str(self.tfm), engine='slicer',
            slicer_configured=True))['job_id']
        pid = self._wait_for_pid(Path(str(calls) + '.pid'))
        t0 = time.monotonic()
        res = self.mgr.cancel(job_id)
        self.assertEqual((res['cancel_requested'], res['status']), (True, 'running'))
        self.assertIn('skip_existing=True', res['message'])
        self.assertTrue(self.mgr.wait(job_id, 30))
        self.assertLess(time.monotonic() - t0, 20)  # the fake sleeps 60 s
        st = self.mgr.status(job_id)
        self.assertEqual((st['status'], st['stage'], st['error']), ('cancelled', 'harden', None))
        self.assertNotIn('cancel_requested', st)  # shown only while the job runs
        self.assertFalse((self.out / 'transform_complete.log').exists())
        self._assert_gone(pid)
        # The output target is free again.
        self.mgr.submit(self._spec(skip_existing=True))

    def test_cancel_before_the_harden_subprocess_starts(self):
        reached, release = threading.Event(), threading.Event()
        real = self.mgr._harden_command

        def slow_command(spec):
            reached.set()
            release.wait(30)
            return real(spec)
        with mock.patch.object(self.mgr, '_harden_command', side_effect=slow_command):
            job_id = self.mgr.submit(self._spec())['job_id']
            self.assertTrue(reached.wait(10))
            self.assertTrue(self.mgr.cancel(job_id)['cancel_requested'])
            release.set()
            self.assertTrue(self.mgr.wait(job_id, 30))
        st = self.mgr.status(job_id, tail_log_lines=50)
        self.assertEqual((st['status'], st['error']), ('cancelled', None))
        self.assertFalse(any(line.startswith('[wma-mcp] run: ') for line in st['log_tail']))
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def test_job_matches_in_process_hardening(self):
        for inverse in (False, True):
            with self.subTest(inverse=inverse):
                self.out = self.tmp / f'out-{inverse}'
                submitted = self.mgr.submit(self._spec(inverse=inverse, jobs=2))
                self.assertEqual((submitted['kind'], submitted['file_count']), ('harden', 2))
                self.assertTrue(self.mgr.wait(submitted['job_id'], 120))
                status = self.mgr.status(submitted['job_id'], tail_log_lines=200)
                self.assertEqual(status['status'], 'succeeded', status['log_tail'])
                self.assertEqual((status['stage'], status['stage_index'], status['stage_count']),
                                 ('harden', 1, 1))
                self.assertEqual(status['result']['files'], ['a.vtp', 'b.vtp'])
                self.assertTrue(Path(status['result']['marker_path']).is_file())
                tx = wma.transform.read_itk_transform_ras(str(self.tfm), inverse=inverse)
                for name in ('a.vtp', 'b.vtp'):
                    expected = wma.transform.apply_transform_to_polydata(
                        wma.io.read_polydata(str(self.inp / name)), tx)
                    got = wma.io.read_polydata(str(self.out / name))
                    exp_pts = [expected.GetPoint(i) for i in range(expected.GetNumberOfPoints())]
                    got_pts = [got.GetPoint(i) for i in range(got.GetNumberOfPoints())]
                    self.assertEqual(len(got_pts), len(exp_pts))
                    for g, e in zip(got_pts, exp_pts):
                        for gv, ev in zip(g, e):
                            self.assertAlmostEqual(gv, ev, places=4)
                    moved = wma.io.read_polydata(str(self.inp / name)).GetPoint(0)
                    self.assertNotAlmostEqual(got_pts[0][0], moved[0], places=3)

    def test_tensor_input_is_rotated_by_the_pure_python_job(self):
        _write_vtp(_polydata(tensor=True), self.inp / 'c.vtp')
        job_id = self.mgr.submit(self._spec())['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        status = self.mgr.status(job_id, tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status.get('error'))
        self.assertIn('Rotated tensor data (tensor1) of c.vtp with the transform (PPD).', status['log_tail'])
        out = wma.io.read_polydata(str(self.out / 'c.vtp'))
        # An isotropic tensor stays isotropic under any rotation.
        np.testing.assert_allclose(vtk_to_numpy(out.GetPointData().GetArray('tensor1')),
                                   np.tile(np.eye(3).ravel(), (15, 1)), atol=1e-6)

    def test_a_tensor_array_pure_python_cannot_rotate_fails_with_the_mcp_flag(self):
        pd = _polydata(tensor=True)
        bad = vtk_to_numpy(pd.GetPointData().GetArray('tensor1'))
        bad[0, 1] = 5.0  # not symmetric
        _write_vtp(pd, self.inp / 'c.vtp')
        job_id = self.mgr.submit(self._spec())['job_id']
        self.assertTrue(self.mgr.wait(job_id, 120))
        message = self.mgr.status(job_id)['error']['message']
        self.assertIn('not symmetric at 1 tuple(s)', message)
        self.assertIn('pass drop_tensors=True', message)
        self.assertNotIn('--drop-tensors', message)

    def test_drop_tensors_hardens_tensor_input_without_tensors(self):
        _write_vtp(_polydata(tensor=True, active_tensor=True), self.inp / 'c.vtp')
        submitted = self.mgr.submit(self._spec(drop_tensors=True))
        self.assertTrue(submitted['drop_tensors'])
        self.assertTrue(self.mgr.wait(submitted['job_id'], 120))
        status = self.mgr.status(submitted['job_id'], tail_log_lines=200)
        self.assertEqual(status['status'], 'succeeded', status.get('error'))
        self.assertTrue(status['result']['drop_tensors'])
        self.assertIn('--drop-tensors', _run_line(status))
        out = wma.io.read_polydata(str(self.out / 'c.vtp'))
        self.assertEqual(wma.transform.tensor_data_arrays(out), [])
        self.assertIsNotNone(out.GetPointData().GetArray('FA1'))
        self.assertEqual(out.GetNumberOfLines(), 3)
        self.assertNotIn('--drop-tensors', jobs.JobManager._harden_command(
            self.mgr, self._spec(skip_existing=True)))

    def test_shutdown_stops_a_running_harden_child(self):
        script = self.tmp / 'slow_harden.py'
        script.write_text('import sys, time\nprint("child started", flush=True)\ntime.sleep(60)\n')
        with mock.patch('whitematteranalysis.cli.resolve_script', return_value=str(script)):
            job_id = self.mgr.submit(self._spec())['job_id']
            for _ in range(200):
                if 'child started' in self.mgr.status(job_id)['log_tail']:
                    break
                threading.Event().wait(0.05)
            self.assertIn('child started', self.mgr.status(job_id)['log_tail'])
            child = self.mgr._child
            self.mgr.shutdown(timeout=10)
        self.assertIsNotNone(child.poll())
        status = self.mgr.status(job_id)
        self.assertEqual(status['status'], 'failed')
        self.assertIn('exited with code', status['error']['message'])


class DoctorTests(unittest.TestCase):
    def test_doctor_adds_server_metadata(self):
        info = core.doctor({'allowed_roots': 2, 'max_cached_pipelines': 1})
        self.assertIn('runtime', info)
        self.assertEqual(info['mcp_server'], {'allowed_roots': 2, 'max_cached_pipelines': 1})
        self.assertNotIn('mcp_server', core.doctor())


class ImportCompatibilityTests(unittest.TestCase):
    def test_core_and_jobs_import_without_torch_or_mcp(self):
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['mcp'] = None\n"
            "from whitematteranalysis.mcp import core, jobs\n"
            "jobs.JobManager(max_cached_pipelines=0).shutdown(timeout=5)\n"
            "policy = core.PathPolicy([sys.argv[1]])\n"
            "print(core.list_tractograms(policy, sys.argv[1])['total_matched'])\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            extra = os.environ.get('PYTHONPATH')
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                [str(REPO_ROOT)] + ([extra] if extra else [])))
            proc = subprocess.run([sys.executable, '-c', code, tmp], env=env,
                                  capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), '0')


class HardenSecurityAndConcurrencyTests(_TmpDirCase):
    def _setup_subject_and_atlas(self):
        atlas = self.tmp / 'atlas'
        _build_synthetic_org_atlas(atlas)
        inp = self.tmp / 'inp'
        out = self.tmp / 'out'
        inp.mkdir()
        out.mkdir()
        vtp = _write_vtp(_polydata(), inp / 'sub01.vtp')
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        secret = Path(outside.name) / 'secret.tfm'
        secret.write_text('#secret\n', encoding='utf-8')
        return atlas, inp, out, vtp, Path(outside.name), secret

    def test_symlink_escape_checks_in_prepare_helpers(self):
        atlas, inp, out, vtp, outside_dir, secret = self._setup_subject_and_atlas()
        policy = core.PathPolicy([str(self.tmp)])

        tx_dir = self.tmp / 'tx_dir'
        tx_dir.mkdir()
        (tx_dir / 'sub01.tfm').symlink_to(secret)
        with self.assertRaises(core.PathPolicyError):
            jobs.prepare_request(policy, vtp, out, atlas, transform=tx_dir, case_id='sub01')

        # prepare_batch_request with skip_existing=True must still validate transform_dir symlinks
        existing_sub = out / 'sub01'
        existing_sub.mkdir()
        (existing_sub / 'marker.txt').write_text('done', encoding='utf-8')
        with self.assertRaises(core.PathPolicyError):
            jobs.prepare_batch_request(
                policy, out, atlas, input_dir=inp, transform=tx_dir, skip_existing=True)

        # prepare_harden_request must reject a symlinked split output subfolder
        good_tfm = self.tmp / 'good.tfm'
        good_tfm.write_text(
            '#Insight Transform File V1.0\n'
            'Transform: AffineTransform_double_3_3\n'
            'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\n'
            'FixedParameters: 0 0 0\n',
            encoding='utf-8',
        )
        split_out = self.tmp / 'split_out'
        split_out.mkdir()
        (split_out / 'tracts_left_hemisphere').symlink_to(outside_dir)
        harden_out = self.tmp / 'harden_out'
        with self.assertRaises(core.PathPolicyError):
            jobs.prepare_harden_request(
                policy, inp, harden_out, good_tfm, split_output_dir=split_out)

    def test_job_store_future_version_untouched_and_pid_alive_overflow(self):
        from whitematteranalysis.mcp.job_store import JobStore

        store_path = self.tmp / 'jobs.json'
        payload = {'version': 999, 'records': [{'id': 'future'}]}
        store_path.write_text(json.dumps(payload), encoding='utf-8')
        store = JobStore(store_path)
        records = store.open()
        self.assertIsNone(records)
        self.assertTrue(store_path.is_file())
        self.assertEqual(json.loads(store_path.read_text(encoding='utf-8')), payload)
        self.assertEqual(list(self.tmp.glob('jobs.json.corrupt-*')), [])

        self.assertFalse(jobs._pid_alive(1 << 80))
        self.assertFalse(jobs._pid_alive(0))

        # JobStore deduplicates identical consecutive serialized payloads and caches finished records
        dedup_path = self.tmp / 'dedup.json'
        dedup_store = JobStore(dedup_path)
        self.addCleanup(dedup_store.close)
        self.assertEqual(dedup_store.open(), [])
        recs = [{'job_id': 'wma-1', 'seq': 1, 'status': 'succeeded'}]
        with mock.patch('os.replace', wraps=os.replace) as rep_spy:
            self.assertTrue(dedup_store.save(recs))
            self.assertTrue(dedup_store.save(recs))
            self.assertEqual(rep_spy.call_count, 1)
            self.assertTrue(dedup_store.save(recs + [{'job_id': 'wma-2', 'seq': 2, 'status': 'failed'}]))
            self.assertEqual(rep_spy.call_count, 2)

        fin_job = jobs.Job({'kind': 'subject', 'target': str(self.tmp / 'fin')}, 1)
        r_before = fin_job.to_record()
        self.assertIsNot(fin_job.to_record(), r_before)
        fin_job.done.set()
        r_after = fin_job.to_record()
        self.assertIs(fin_job.to_record(), r_after)

    def test_concurrent_job_log_append_and_snapshot(self):
        job = jobs.Job({'kind': 'subject', 'target': str(self.tmp / 'o')}, 1)
        errors = []

        def _writer():
            try:
                for i in range(500):
                    job.append_log(f'line-{i}')
            except Exception as exc:
                errors.append(exc)

        def _reader():
            try:
                for _ in range(500):
                    _ = job.log_tail(20)
                    _ = job.log_snapshot()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_writer), threading.Thread(target=_reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])

    @unittest.skipUnless(os.name == 'posix', 'SIGKILL escalation is POSIX only')
    def test_harden_cancel_escalates_to_sigkill_on_sigterm_ignored_child(self):
        inp = self.tmp / 'h_inp'
        out = self.tmp / 'h_out'
        inp.mkdir()
        _write_vtp(_polydata(), inp / 'c.vtp')
        tfm = self.tmp / 'id.tfm'
        tfm.write_text(
            '#Insight Transform File V1.0\n'
            'Transform: AffineTransform_double_3_3\n'
            'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\n'
            'FixedParameters: 0 0 0\n',
            encoding='utf-8',
        )
        script = self.tmp / 'ignore_sigterm.py'
        script.write_text(
            'import signal, time\n'
            'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
            'print("ready_ignore", flush=True)\n'
            'time.sleep(60)\n',
            encoding='utf-8',
        )
        mgr = jobs.JobManager(max_cached_pipelines=0)
        self.addCleanup(lambda: mgr.shutdown(timeout=5.0))
        policy = core.PathPolicy([str(self.tmp)])
        spec = jobs.prepare_harden_request(policy, inp, out, tfm)
        with mock.patch('whitematteranalysis.cli.resolve_script', return_value=str(script)):
            job_id = mgr.submit(spec)['job_id']
            for _ in range(200):
                if 'ready_ignore' in mgr.status(job_id)['log_tail']:
                    break
                threading.Event().wait(0.05)
            self.assertIn('ready_ignore', mgr.status(job_id)['log_tail'])
            t0 = time.monotonic()
            mgr.cancel(job_id)
            self.assertTrue(mgr.wait(job_id, timeout=15))
            self.assertLess(time.monotonic() - t0, 12.0)
        st = mgr.status(job_id)
        self.assertEqual(st['status'], 'cancelled')


if __name__ == '__main__':
    unittest.main()
