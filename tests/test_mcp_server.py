"""Tests for the MCP server support (doc/mcp-design.md §8).

The tests in this module need neither the ``mcp`` SDK nor ``torch``.
"""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import vtk

import whitematteranalysis as wma
from whitematteranalysis.mcp import core

from test_org_pipeline_cli import _build_synthetic_org_atlas

REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_DIR = REPO_ROOT / 'whitematteranalysis' / 'mcp'


def _polydata(n_fibers=3, n_pts=5, tensor=False, active_vectors=False):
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
        self.assertFalse(res['slicer_required_for_arrays'])
        self.assertEqual(res['file_size_bytes'], path.stat().st_size)

    def test_header_and_full_modes_agree(self):
        cases = {'scalar': _polydata(), 'tensor': _polydata(tensor=True),
                 'vectors': _polydata(active_vectors=True)}
        for name, pd in cases.items():
            with self.subTest(name):
                path = _write_vtp(pd, self.tmp / f'{name}.vtp')
                head = core.inspect_tractogram(self.policy, path)
                full = core.inspect_tractogram(self.policy, path, full_read=True)
                self.assertEqual(head['inspection_mode'], 'header')
                self.assertEqual(full['inspection_mode'], 'full')
                self.assertEqual(head['has_tensor_arrays'], name != 'scalar')
                self.assertEqual(full['has_tensor_arrays'], head['has_tensor_arrays'])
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
                    self.assertEqual(full['has_tensor_arrays'], head['has_tensor_arrays'])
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


class DoctorTests(unittest.TestCase):
    def test_doctor_adds_server_metadata(self):
        info = core.doctor({'allowed_roots': 2, 'max_cached_pipelines': 1})
        self.assertIn('runtime', info)
        self.assertEqual(info['mcp_server'], {'allowed_roots': 2, 'max_cached_pipelines': 1})
        self.assertNotIn('mcp_server', core.doctor())


class ImportCompatibilityTests(unittest.TestCase):
    def test_python38_syntax(self):
        for path in sorted(MCP_DIR.glob('*.py')):
            if path.name == 'server.py':  # server.py may use 3.10+ syntax (§2.2)
                continue
            with self.subTest(path.name):
                ast.parse(path.read_text(encoding='utf-8'), filename=str(path),
                          feature_version=(3, 8))

    def test_core_imports_without_torch_or_mcp(self):
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['mcp'] = None\n"
            "from whitematteranalysis.mcp import core\n"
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


if __name__ == '__main__':
    unittest.main()
