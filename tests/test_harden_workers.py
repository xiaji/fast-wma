"""Exercise the Slicer launcher and completion bookkeeping without Slicer."""
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import whitematteranalysis as wma

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'bin' / 'wm_harden_transform.py'
SPEC = importlib.util.spec_from_file_location('wm_harden_transform', SCRIPT)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class HardenWorkerTests(unittest.TestCase):
    def test_run_slicer_builds_structured_command_and_isolates_environment(self):
        thread_limits = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                         'NUMEXPR_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS')
        with tempfile.TemporaryDirectory(prefix='wma slicer launcher ') as temporary:
            root = Path(temporary)
            log = root / 'worker log.txt'
            profile = root / 'worker profile.json'
            command_paths = [root / name for name in ('input file.vtp', 'transform file.tfm',
                           'Slicer app', 'helper script.py', 'output files', 'split output')]
            slicer, helper, outdir, split = command_paths[2], command_paths[3], command_paths[4], command_paths[5]
            base_expected = [str(slicer), '--no-main-window',
                '--disable-modules',
                '--python-script', str(helper), str(command_paths[0]), str(command_paths[1]),
                '1', str(outdir), '2', '4', '--split-output-directory', str(split),
                '--profile-output', str(profile), '--python-code', 'slicer.app.quit()']

            # 1) Unwrapped when DISPLAY is set (even on headless Linux with xvfb-run)
            with patch.dict(os.environ, {'PYTHONPATH': 'parent path',
                                         'WMA_VTP_COMPRESSION': 'zlib',
                                         'DISPLAY': ':0'}, clear=True), \
                    patch.object(sys, 'platform', 'linux'), \
                    patch.object(launcher.shutil, 'which', return_value='/usr/bin/xvfb-run'), \
                    patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(command_paths[0], command_paths[1], True, slicer,
                                     helper, outdir, 2, 4, log, split, profile)
                command = run.call_args.args[0]
                env = run.call_args.kwargs['env']
                self.assertEqual(list(map(str, command)), base_expected)
                self.assertEqual(run.call_args.kwargs['stdout'].name, str(log))
                self.assertIs(run.call_args.kwargs['stderr'], launcher.subprocess.STDOUT)
                self.assertTrue(run.call_args.kwargs['check'])
                self.assertNotIn('PYTHONPATH', env)
                self.assertEqual(env['WMA_VTP_COMPRESSION'], 'zlib')
                self.assertEqual({name: env[name] for name in thread_limits},
                                 {name: '1' for name in thread_limits})
                self.assertIn('WMA_HARDEN_LAUNCH_TIME', env)
                self.assertEqual(os.environ.get('PYTHONPATH'), 'parent path')
                self.assertEqual(os.environ.get('WMA_VTP_COMPRESSION'), 'zlib')

            # 2) Unwrapped when WMA_NO_XVFB=1 or xvfb-run missing
            with patch.dict(os.environ, {'WMA_NO_XVFB': '1'}, clear=True), \
                    patch.object(sys, 'platform', 'linux'), \
                    patch.object(launcher.shutil, 'which', return_value='/usr/bin/xvfb-run'), \
                    patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(command_paths[0], command_paths[1], False, slicer,
                                     helper, outdir, 0, 1, log, split)
                self.assertEqual(run.call_args.args[0][0], str(slicer))
                self.assertEqual(run.call_args.kwargs['env']['WMA_VTP_COMPRESSION'], 'lz4')

            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(sys, 'platform', 'linux'), \
                    patch.object(launcher.shutil, 'which', return_value=None), \
                    patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(command_paths[0], command_paths[1], False, slicer,
                                     helper, outdir, 0, 1, log, split)
                self.assertEqual(run.call_args.args[0][0], str(slicer))

            # 3) Wrapped with xvfb-run -a on headless Linux when DISPLAY unset and xvfb-run available
            with patch.dict(os.environ, {'PYTHONPATH': 'parent path',
                                         'WMA_VTP_COMPRESSION': 'zlib'}, clear=True), \
                    patch.object(sys, 'platform', 'linux'), \
                    patch.object(launcher.shutil, 'which', return_value='/usr/bin/xvfb-run'), \
                    patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(command_paths[0], command_paths[1], True, slicer,
                                     helper, outdir, 2, 4, log, split, profile)
                command = run.call_args.args[0]
                env = run.call_args.kwargs['env']
                self.assertEqual(list(map(str, command)), ['/usr/bin/xvfb-run', '-a'] + base_expected)
                self.assertNotIn('PYTHONPATH', env)
                self.assertEqual({name: env[name] for name in thread_limits},
                                 {name: '1' for name in thread_limits})
                self.assertIn('WMA_HARDEN_LAUNCH_TIME', env)

            # 4) Bypassed when no_xvfb=True
            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(sys, 'platform', 'linux'), \
                    patch.object(launcher.shutil, 'which', return_value='/usr/bin/xvfb-run'), \
                    patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(command_paths[0], command_paths[1], True, slicer,
                                     helper, outdir, 2, 4, log, split, profile, no_xvfb=True)
                self.assertEqual(list(map(str, run.call_args.args[0])), base_expected)

    def test_main_keeps_profile_artifacts_only_when_requested(self):
        with tempfile.TemporaryDirectory(prefix='wma harden main ') as temporary:
            root = Path(temporary)
            source, output = root / 'input files', root / 'output files'
            source.mkdir()
            output.mkdir()
            (source / 'cluster_00001.vtp').write_bytes(b'input')
            (source / 'cluster_00002.vtp').write_bytes(b'input')
            transform = root / 'transform file.tfm'
            transform.write_text('unused by fake workers')
            slicer = root / 'Slicer app'
            slicer.touch()
            split = root / 'split output'

            def fake_worker(polydata, transform, inverse, slicer_path, helper, outdir,
                            partition, partitions, log, split_output_dir=None,
                            profile_output=None, input_status=None):
                names = sorted(path.name for path in source.glob('*.vtp'))[partition::partitions]
                for name in names:
                    (outdir / name).write_bytes(b'hardened')
                    if split_output_dir is not None:
                        for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere',
                                       'tracts_commissural'):
                            (split_output_dir / folder / name).write_bytes(b'split')
                log.write_text('fake worker log')
                if profile_output is not None:
                    Path(profile_output).write_text(json.dumps({'files': 1, 'success': True}))

            args = [str(source), str(output), str(slicer), '-t', str(transform), '-j', '2',
                    '--split-output-directory', str(split)]
            with patch.object(launcher, '_run_slicer', side_effect=fake_worker) as worker:
                with patch('sys.argv', ['wm_harden_transform.py'] + args + ['--profile']):
                    launcher.main()
                self.assertEqual(worker.call_count, 2)
                self.assertTrue((output / 'transform_complete.log').is_file())
                profiles = list(output.glob('wma-harden-*/*.json'))
                self.assertEqual(len(profiles), 2)
                for profile in profiles:
                    self.assertEqual(json.loads(profile.read_text()), {'files': 1, 'success': True})
                self.assertTrue(all((split / folder / name).is_file()
                    for folder in ('tracts_left_hemisphere', 'tracts_right_hemisphere',
                                   'tracts_commissural')
                    for name in ('cluster_00001.vtp', 'cluster_00002.vtp')))

            for path in output.glob('wma-harden-*'):
                if path.is_dir():
                    import shutil
                    shutil.rmtree(path)
            (output / 'transform_complete.log').unlink()
            with patch.object(launcher, '_run_slicer', side_effect=fake_worker) as worker:
                with patch('sys.argv', ['wm_harden_transform.py'] + args):
                    launcher.main()
                self.assertEqual(worker.call_count, 2)
                self.assertTrue((output / 'transform_complete.log').is_file())
                self.assertFalse(list(output.glob('wma-harden-*')))

    def _make_cluster_polydata(self, lines_coords, hemi_labels, tensors=False, vectors=False):
        pd = vtk.vtkPolyData()
        pts = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        pt_hemi = []
        for lidx, coords in enumerate(lines_coords):
            ids = vtk.vtkIdList()
            for xyz in coords:
                ids.InsertNextId(pts.InsertNextPoint(float(xyz[0]), float(xyz[1]), float(xyz[2])))
                pt_hemi.append(hemi_labels[lidx])
            lines.InsertNextCell(ids)
        pd.SetPoints(pts)
        pd.SetLines(lines)
        harr = numpy_to_vtk(np.asarray(pt_hemi, dtype=np.float64), deep=True)
        harr.SetName('HemisphereLocation')
        pd.GetPointData().AddArray(harr)
        if tensors:
            # diag(3, 2, 1): distinct eigenvalues, so a rotation shows in the values.
            tarr = numpy_to_vtk(np.tile(np.diag([3.0, 2.0, 1.0]).ravel(), (pd.GetNumberOfPoints(), 1))
                                .astype(np.float32), deep=True)
            tarr.SetName('tensors')
            pd.GetPointData().AddArray(tarr)
            pd.GetPointData().SetActiveTensors('tensors')
        if vectors:
            varr = numpy_to_vtk(np.ones((pd.GetNumberOfPoints(), 3), dtype=np.float32), deep=True)
            varr.SetName('directions')
            pd.GetPointData().AddArray(varr)
            pd.GetPointData().SetActiveVectors('directions')
        return pd

    def test_pure_python_and_slicer_none_linear_hardening_with_split(self):
        with tempfile.TemporaryDirectory(prefix='wma pure python harden ') as temporary:
            root = Path(temporary)
            source = root / 'input'
            source.mkdir()
            c1 = self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]],
                 [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]]],
                hemi_labels=[1.0, 2.0])
            c2 = self._make_cluster_polydata(
                [[[-5.0, 1.0, 0.0], [5.0, 1.0, 0.0]]],
                hemi_labels=[3.0])
            wma.io.write_polydata(c1, str(source / 'cluster_00001.vtp'))
            wma.io.write_polydata(c2, str(source / 'cluster_00002.vtp'))

            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            tx.RotateZ(15.0)
            tfm = Path(wma.io.write_transforms_to_itk_format([tx], str(root), ['case'])[0])

            for mode_name, extra_args in (
                ('pure_python_flag', [str(source), str(root / 'out_flag'), '-t', str(tfm),
                                      '-i', '-j', '2', '--pure-python',
                                      '--split-output-directory', str(root / 'split_flag')]),
                ('slicer_none', [str(source), str(root / 'out_none'), 'none', '-t', str(tfm),
                                 '-i', '-j', '2',
                                 '--split-output-directory', str(root / 'split_none')]),
            ):
                with self.subTest(mode=mode_name):
                    outdir = root / ('out_flag' if mode_name == 'pure_python_flag' else 'out_none')
                    splitdir = root / ('split_flag' if mode_name == 'pure_python_flag' else 'split_none')
                    with patch.object(launcher, '_run_slicer',
                                      side_effect=AssertionError('Slicer must not run in pure-python mode')), \
                            patch('sys.argv', ['wm_harden_transform.py'] + extra_args):
                        launcher.main()
                    self.assertTrue((outdir / 'transform_complete.log').is_file())
                    out_c1 = wma.io.read_polydata(str(outdir / 'cluster_00001.vtp'))
                    tf = vtk.vtkTransformPolyDataFilter()
                    tf.SetInputData(c1)
                    tf.SetTransform(tx.GetLinearInverse())
                    tf.Update()
                    np.testing.assert_allclose(
                        vtk_to_numpy(out_c1.GetPoints().GetData()),
                        vtk_to_numpy(tf.GetOutput().GetPoints().GetData()),
                        atol=1e-5,
                    )
                    self.assertEqual(
                        wma.io.read_polydata(str(splitdir / 'tracts_left_hemisphere' / 'cluster_00001.vtp')).GetNumberOfLines(), 1)
                    self.assertEqual(
                        wma.io.read_polydata(str(splitdir / 'tracts_right_hemisphere' / 'cluster_00001.vtp')).GetNumberOfLines(), 1)
                    self.assertEqual(
                        wma.io.read_polydata(str(splitdir / 'tracts_commissural' / 'cluster_00002.vtp')).GetNumberOfLines(), 1)

            # Pure Python rotates tensor data, and refuses active vectors with a
            # message that points to 3D Slicer.
            coords = [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]]
            for kind in ('tensors', 'vectors'):
                src = root / (kind + '_input')
                src.mkdir()
                wma.io.write_polydata(
                    self._make_cluster_polydata(coords, hemi_labels=[1.0], **{kind: True}),
                    str(src / 'cluster_00001.vtp'))
                with patch('sys.argv', ['wm_harden_transform.py', str(src),
                                        str(root / ('out_' + kind)), 'none', '-t', str(tfm), '-i']):
                    if kind == 'vectors':
                        with self.assertRaisesRegex(RuntimeError, 'vector/normal arrays; use 3D Slicer'):
                            launcher.main()
                        self.assertEqual(list((root / ('out_' + kind)).glob('*.vtp')), [])
                    else:
                        launcher.main()
            out = wma.io.read_polydata(str(root / 'out_tensors' / 'cluster_00001.vtp'))
            rotation = tx.GetLinearInverse().GetMatrix()
            R = np.array([[rotation.GetElement(i, j) for j in range(3)] for i in range(3)])
            np.testing.assert_allclose(
                vtk_to_numpy(out.GetPointData().GetTensors()).reshape(-1, 3, 3),
                np.broadcast_to(R @ np.diag([3.0, 2.0, 1.0]) @ R.T, (2, 3, 3)), atol=1e-5)

    def test_atomic_output_renames_only_a_complete_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            final = Path(temporary) / 'a.vtp'
            with wma.io.atomic_output(final) as tmp:
                self.assertTrue(Path(tmp).name.startswith('.a.partial-'))
                self.assertTrue(tmp.endswith('.vtp'))
                Path(tmp).write_text('whole')
            self.assertEqual(final.read_text(), 'whole')
            with self.assertRaises(OSError):
                with wma.io.atomic_output(final) as tmp:
                    Path(tmp).write_text('half')
                    raise OSError('disk full')
            self.assertEqual(final.read_text(), 'whole')  # the old file is untouched
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()), ['a.vtp'])

    @unittest.skipUnless(os.name == 'posix', 'stale cleanup is POSIX only')
    def test_remove_stale_partials_keeps_files_of_a_live_process(self):
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stale = root / ('.a.partial-%d-1.vtp' % dead.pid)
            live = root / ('.b.partial-%d-1.vtk' % os.getpid())
            for path in (stale, live, root / 'c.vtp', root / '.c.partial-x-1.vtp'):
                path.write_text('x')
            self.assertEqual(wma.io.remove_stale_partials(root), [str(stale)])
            self.assertEqual(sorted(p.name for p in root.iterdir()),
                             sorted([live.name, 'c.vtp', '.c.partial-x-1.vtp']))
            self.assertEqual(wma.io.list_vtk_files(str(root)), [str(root / 'c.vtp')])
            # wma org lists an input directory the same way.
            from types import SimpleNamespace
            from whitematteranalysis.pipelines.org import _discover_inputs
            is_batch, paths = _discover_inputs(SimpleNamespace(input=str(root)))
            self.assertEqual((is_batch, [cid for cid, _ in paths]), (True, ['c']))

    def test_a_cut_off_run_leaves_only_complete_outputs_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'input'
            source.mkdir()
            clusters = {
                'cluster_00001.vtp': self._make_cluster_polydata(
                    [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]],
                     [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]]], hemi_labels=[1.0, 2.0]),
                'cluster_00002.vtp': self._make_cluster_polydata(
                    [[[-5.0, 1.0, 0.0], [5.0, 1.0, 0.0]]], hemi_labels=[3.0]),
            }
            for name, pd in clusters.items():
                wma.io.write_polydata(pd, str(source / name))
            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            tfm = Path(wma.io.write_transforms_to_itk_format([tx], str(root), ['case'])[0])
            outdir, splitdir = root / 'out', root / 'split'
            argv = ['wm_harden_transform.py', str(source), str(outdir), '-t', str(tfm),
                    '-j', '1', '--pure-python', '--split-output-directory', str(splitdir)]
            folders = ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural')
            real_write = wma.io.write_polydata

            def fail_on_second_cluster(polydata, filename):
                if Path(filename).name.startswith('.cluster_00002.partial-'):
                    Path(filename).write_bytes(b'<?xml')  # cut short
                    raise IOError('disk full')
                return real_write(polydata, filename)

            with patch.object(wma.io, 'write_polydata', side_effect=fail_on_second_cluster), \
                    patch('sys.argv', argv):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    launcher.main()
            dirs = [outdir] + [splitdir / f for f in folders]
            self.assertEqual(sorted(p.name for p in outdir.iterdir()), ['cluster_00001.vtp'])
            for d in dirs:
                self.assertFalse([p.name for p in d.iterdir() if p.name.startswith('.')], d)
            kept = (outdir / 'cluster_00001.vtp').stat().st_mtime_ns

            # A killed run leaves its temporary files; the next run removes them.
            dead = subprocess.Popen([sys.executable, '-c', 'pass'])
            dead.wait()
            for d in (outdir, splitdir / 'tracts_commissural'):
                (d / ('.cluster_00002.partial-%d-7.vtp' % dead.pid)).write_bytes(b'<?xml')
            with patch('sys.argv', argv):
                launcher.main()
            self.assertTrue((outdir / 'transform_complete.log').is_file())
            self.assertEqual((outdir / 'cluster_00001.vtp').stat().st_mtime_ns, kept)  # skipped
            for d in dirs:
                self.assertFalse([p.name for p in d.iterdir() if p.name.startswith('.')], d)
            out2 = wma.io.read_polydata(str(outdir / 'cluster_00002.vtp'))
            np.testing.assert_allclose(vtk_to_numpy(out2.GetPoints().GetData())[0],
                                       [-5.0 + 2.0, 1.0 - 3.0, 4.0], atol=1e-5)
            self.assertEqual(wma.io.read_polydata(
                str(splitdir / 'tracts_commissural' / 'cluster_00002.vtp')).GetNumberOfLines(), 1)

    def test_slicer_auto_prepare_command_runs_once_and_avoids_redundant_reads(self):
        with tempfile.TemporaryDirectory(prefix='wma auto prepare ') as temporary:
            root = Path(temporary)
            catalogue = root / 'catalogue'
            catalogue.mkdir()
            for name in ('cluster_00001.vtp', 'cluster_00002.vtp'):
                (catalogue / name).write_bytes(b'catalogue')

            fake_slicer = root / 'Slicer'
            fake_slicer.write_text('#!/bin/sh\nexit 0\n')

            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            linear_tfm = Path(wma.io.write_transforms_to_itk_format([tx], str(root), ['lin'])[0])
            bspline_tfm = root / 'bspline.tfm'
            bspline_tfm.write_text(
                '#Insight Transform File V1.0\n# Transform 0\n'
                'Transform: BSplineTransform_double_3_3\nParameters: 0 0 0\n'
                'FixedParameters: 4 4 4 -100 -100 -100 50 50 50 1 0 0 0 1 0 0 0 1\n'
            )

            pd_free = self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0])
            pd_tensor = self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0], vectors=True)

            # 1) BSpline transform with Slicer='auto' + --prepare-command: goes directly to _run_prepared (1 prepare call)
            in_bspline = root / 'in_bspline'
            out_bspline = root / 'out_bspline'
            in_bspline.mkdir()
            prep_calls = []

            def fake_prepare_bspline(command, check=False):
                prep_calls.append(list(command))
                for name in ('cluster_00001.vtp', 'cluster_00002.vtp'):
                    wma.io.write_polydata(pd_free, str(in_bspline / name))

            def fake_slicer_worker(polydata, transform, inverse, slicer_path, helper, outdir,
                                   partition, partitions, log, split_output_dir=None,
                                   profile_output=None, input_status=None):
                import time
                while not Path(input_status).is_file():
                    time.sleep(0.01)
                self.assertEqual(Path(input_status).read_text(), 'ready')
                for name in sorted(p.name for p in in_bspline.glob('*.vtp'))[partition::partitions]:
                    (outdir / name).write_bytes(b'hardened')
                log.write_text('ok')

            stdout_bspline = io.StringIO()
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher.subprocess, 'run', side_effect=fake_prepare_bspline), \
                    patch.object(launcher, '_run_slicer', side_effect=fake_slicer_worker) as slicer_mock, \
                    patch('sys.stdout', stdout_bspline), \
                    patch('sys.argv', [
                        'wm_harden_transform.py', str(in_bspline), str(out_bspline), 'auto',
                        '-t', str(bspline_tfm), '-i', '-j', '2',
                        '--input-catalogue', str(catalogue), '--prepare-command', 'echo', 'prep']):
                launcher.main()
            self.assertEqual(len(prep_calls), 1)
            self.assertEqual(slicer_mock.call_count, 2)
            self.assertIsNotNone(slicer_mock.call_args_list[0].args[11])
            self.assertNotIn('pure-Python affine', stdout_bspline.getvalue())

            # 2) Linear .tfm + VTP with active vectors, Slicer='auto' + --prepare-command: prepares ONCE, falls back cleanly
            in_tensor = root / 'in_tensor'
            out_tensor = root / 'out_tensor'
            in_tensor.mkdir()
            prep_calls_tensor = []

            def fake_prepare_tensor(command, check=False):
                prep_calls_tensor.append(list(command))
                for name in ('cluster_00001.vtp', 'cluster_00002.vtp'):
                    wma.io.write_polydata(pd_tensor, str(in_tensor / name))

            def fake_slicer_tensor(polydata, transform, inverse, slicer_path, helper, outdir,
                                   partition, partitions, log, split_output_dir=None,
                                   profile_output=None, input_status=None):
                for name in sorted(p.name for p in in_tensor.glob('*.vtp'))[partition::partitions]:
                    (outdir / name).write_bytes(b'hardened')
                log.write_text('ok')

            stdout_tensor = io.StringIO()
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher.subprocess, 'run', side_effect=fake_prepare_tensor), \
                    patch.object(launcher, '_run_slicer', side_effect=fake_slicer_tensor) as slicer_mock, \
                    patch('sys.stdout', stdout_tensor), \
                    patch('sys.argv', [
                        'wm_harden_transform.py', str(in_tensor), str(out_tensor), 'auto',
                        '-t', str(linear_tfm), '-i', '-j', '2',
                        '--input-catalogue', str(catalogue), '--prepare-command', 'echo', 'prep']):
                launcher.main()
            self.assertEqual(len(prep_calls_tensor), 1)
            self.assertEqual(slicer_mock.call_count, 2)
            self.assertIsNone(slicer_mock.call_args_list[0].args[11])
            self.assertNotIn('pure-Python affine', stdout_tensor.getvalue())

            # 3) Linear .tfm + tensor-free VTPs with Slicer='auto' + --prepare-command: prepares ONCE, reads each VTP ONCE
            in_free = root / 'in_free'
            out_free = root / 'out_free'
            in_free.mkdir()
            prep_calls_free = []

            def fake_prepare_free(command, check=False):
                prep_calls_free.append(list(command))
                for name in ('cluster_00001.vtp', 'cluster_00002.vtp'):
                    wma.io.write_polydata(pd_free, str(in_free / name))

            stdout_free = io.StringIO()
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher.subprocess, 'run', side_effect=fake_prepare_free), \
                    patch.object(launcher, '_run_slicer', side_effect=AssertionError('Slicer must not run')), \
                    patch.object(wma.io, 'read_polydata', wraps=wma.io.read_polydata) as read_spy, \
                    patch('sys.stdout', stdout_free), \
                    patch('sys.argv', [
                        'wm_harden_transform.py', str(in_free), str(out_free), 'auto',
                        '-t', str(linear_tfm), '-i', '-j', '2',
                        '--input-catalogue', str(catalogue), '--prepare-command', 'echo', 'prep']):
                launcher.main()
            self.assertEqual(len(prep_calls_free), 1)
            self.assertEqual(read_spy.call_count, 2)
            self.assertIn('pure-Python affine', stdout_free.getvalue())
            self.assertTrue((out_free / 'transform_complete.log').is_file())

    def test_auto_rotates_tensor_data_and_slicer_refuses_it(self):
        with tempfile.TemporaryDirectory(prefix='wma auto tensor ') as temporary:
            root = Path(temporary)
            fake_slicer = root / 'Slicer'
            fake_slicer.write_text('#!/bin/sh\nexit 0\n')
            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            tx.RotateZ(30.0)
            linear_tfm = wma.io.write_transforms_to_itk_format([tx], str(root), ['lin'])[0]
            src = root / 'in'
            src.mkdir()
            wma.io.write_polydata(self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0], tensors=True),
                str(src / 'cluster_00001.vtp'))
            matrix = wma.transform.read_itk_transform_ras(linear_tfm, inverse=True)
            R = matrix[:3, :3]
            diag = np.diag([3.0, 2.0, 1.0])
            worker = patch.object(launcher, '_run_slicer', side_effect=AssertionError('Slicer started'))
            for name, extra, expected in (('out_rotated', [], R @ diag @ R.T),
                                          ('out_kept', ['--keep-tensors-unrotated'], diag)):
                stdout = io.StringIO()
                argv = ['wm_harden_transform.py', str(src), str(root / name), 'auto', '-t', linear_tfm, '-i']
                with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), worker, \
                        patch('sys.stdout', stdout), patch('sys.argv', argv + extra):
                    launcher.main()
                self.assertEqual('Rotated tensor data (tensors)' in stdout.getvalue(), not extra)
                out = wma.io.read_polydata(str(root / name / 'cluster_00001.vtp'))
                self.assertEqual(out.GetPointData().GetTensors().GetName(), 'tensors')
                np.testing.assert_allclose(
                    vtk_to_numpy(out.GetPointData().GetTensors()).reshape(-1, 3, 3),
                    np.broadcast_to(expected, (2, 3, 3)), atol=1e-5)

            # Tensors with active vectors: pure Python cannot map the vectors and
            # Slicer keeps the tensors, so auto refuses before it starts Slicer.
            src_vec = root / 'in_vec'
            src_vec.mkdir()
            wma.io.write_polydata(self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0], tensors=True, vectors=True),
                str(src_vec / 'c.vtp'))
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), worker, \
                    patch('sys.argv', ['wm_harden_transform.py', str(src_vec), str(root / 'out_vec'),
                                       'auto', '-t', linear_tfm, '-i']):
                with self.assertRaisesRegex(RuntimeError, 'has tensor data \\(tensors\\) and active '
                                            'vectors or normals.*--drop-tensors'):
                    launcher.main()

            # A worker that the helper refuses: the launcher raises the helper's text.
            def refusing_worker(polydata, transform, inverse, slicer_path, helper, outdir,
                                partition, partitions, log, *args, **kwargs):
                log.write_text('Traceback (most recent call last):\n'
                               'RuntimeError: c.vtp has tensor data (tensors). Remove the '
                               'tensor arrays first.\n')
                raise subprocess.CalledProcessError(1, ['Slicer'])

            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher, '_run_slicer', side_effect=refusing_worker), \
                    patch('sys.argv', ['wm_harden_transform.py', str(src), str(root / 'out_slicer'),
                                       str(fake_slicer), '-t', linear_tfm, '-i']):
                with self.assertRaisesRegex(RuntimeError, r'^c\.vtp has tensor data \(tensors\)'):
                    launcher.main()

            # The flag reaches the Slicer helper command line.
            with patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(src / 'cluster_00001.vtp', linear_tfm, True, fake_slicer,
                                     'helper.py', root, 0, 1, root / 'log.txt', no_xvfb=True,
                                     keep_tensors_unrotated=True)
            command = run.call_args.args[0]
            self.assertIn('--keep-tensors-unrotated', command)
            self.assertLess(command.index('--keep-tensors-unrotated'), command.index('--python-code'))

    def test_slicer_engine_refuses_a_composite_slicer_cannot_read(self):
        with tempfile.TemporaryDirectory(prefix='wma composite ') as temporary:
            root = Path(temporary)
            fake_slicer = root / 'Slicer'
            fake_slicer.write_text('#!/bin/sh\nexit 0\n')
            composite = root / 'composite.tfm'
            composite.write_text(
                '#Insight Transform File V1.0\n#Transform 0\n'
                'Transform: CompositeTransform_double_3_3\nParameters:\nFixedParameters:\n'
                '#Transform 1\nTransform: AffineTransform_double_3_3\n'
                'Parameters: 1 0 0 0 1 0 0 0 1 2 -3 4\nFixedParameters: 0 0 0\n')
            src = root / 'in'
            src.mkdir()
            wma.io.write_polydata(self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0]),
                str(src / 'cluster_00001.vtp'))
            tdir = root / 'tfms'
            tdir.mkdir()
            (tdir / 'a.tfm').write_text(composite.read_text())
            worker = patch.object(launcher, '_run_slicer', side_effect=AssertionError('Slicer started'))
            for transform in (['-t', str(composite)], ['-ts', str(tdir)]):
                argv = ['wm_harden_transform.py', str(src), str(root / 'out'), str(fake_slicer)] + transform
                with worker as slicer_mock, patch('sys.argv', argv):
                    with self.assertRaisesRegex(RuntimeError, '3D Slicer cannot read .*FixedParameters line'):
                        launcher.main()
                slicer_mock.assert_not_called()
            # auto hardens the same file with pure Python and never starts Slicer.
            argv = ['wm_harden_transform.py', str(src), str(root / 'out_auto'), 'auto', '-t', str(composite)]
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    worker as slicer_mock, patch('sys.argv', argv):
                launcher.main()
            slicer_mock.assert_not_called()
            moved = vtk_to_numpy(wma.io.read_polydata(
                str(root / 'out_auto' / 'cluster_00001.vtp')).GetPoints().GetData())
            matrix = wma.transform.read_itk_transform_ras(str(composite))
            np.testing.assert_allclose(moved[0], (matrix @ [-10.0, 0.0, 0.0, 1.0])[:3], atol=1e-5)
            self.assertGreater(np.abs(moved[0] - [-10.0, 0.0, 0.0]).max(), 1.0)

            # A worker that cannot load its transform: the launcher raises the helper's text.
            def failing_worker(polydata, transform, inverse, slicer_path, helper, outdir,
                               partition, partitions, log, *args, **kwargs):
                log.write_text('Traceback (most recent call last):\n'
                               'RuntimeError: Could not load transform file: x.tfm\n')
                raise subprocess.CalledProcessError(1, ['Slicer'])

            tx = vtk.vtkTransform()
            linear_tfm = wma.io.write_transforms_to_itk_format([tx], str(root), ['lin'])[0]
            argv = ['wm_harden_transform.py', str(src), str(root / 'out_fail'), str(fake_slicer),
                    '-t', linear_tfm]
            with patch.object(launcher, '_run_slicer', side_effect=failing_worker), patch('sys.argv', argv):
                with self.assertRaisesRegex(RuntimeError, '^Could not load transform file: x.tfm$'):
                    launcher.main()

    def test_drop_tensors_removes_tensor_data_before_hardening(self):
        with tempfile.TemporaryDirectory(prefix='wma drop tensors ') as temporary:
            root = Path(temporary)
            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            tfm = wma.io.write_transforms_to_itk_format([tx], str(root), ['lin'])[0]
            src = root / 'in'
            src.mkdir()
            coords = [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]], [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]]]
            wma.io.write_polydata(self._make_cluster_polydata(coords, [1.0, 2.0], tensors=True),
                                  str(src / 'cluster_00001.vtp'))
            wma.io.write_polydata(self._make_cluster_polydata([], [], tensors=True),
                                  str(src / 'cluster_00002.vtp'))
            self.assertTrue(wma.transform.has_tensor_data(
                wma.io.read_polydata(str(src / 'cluster_00002.vtp'))))

            # Pure Python, with split; the empty file is rewritten, not copied.
            out, split = root / 'out', root / 'split'
            stdout = io.StringIO()
            with patch('sys.stdout', stdout), \
                    patch('sys.argv', ['wm_harden_transform.py', str(src), str(out), 'none',
                                       '-t', tfm, '-i', '--drop-tensors',
                                       '--split-output-directory', str(split)]):
                launcher.main()
            self.assertIn('--drop-tensors', stdout.getvalue())
            outputs = [out / 'cluster_00001.vtp', out / 'cluster_00002.vtp',
                       split / 'tracts_left_hemisphere' / 'cluster_00001.vtp',
                       split / 'tracts_right_hemisphere' / 'cluster_00001.vtp']
            for path in outputs:
                pd = wma.io.read_polydata(str(path))
                self.assertEqual(wma.transform.tensor_data_arrays(pd), [], path)
                self.assertIsNotNone(pd.GetPointData().GetArray('HemisphereLocation'), path)
            hardened = wma.io.read_polydata(str(out / 'cluster_00001.vtp'))
            np.testing.assert_allclose(vtk_to_numpy(hardened.GetPoints().GetData())[0],
                                       [-10.0 - 2.0, 3.0, -4.0], atol=1e-5)

            # Auto: tensors alone stay on pure Python; with active vectors too,
            # the file goes to Slicer, which gets --drop-tensors.
            fake_slicer = root / 'Slicer'
            fake_slicer.write_text('#!/bin/sh\nexit 0\n')
            calls = []

            def fake_worker(polydata, transform, inverse, slicer_path, helper, outdir,
                            partition, partitions, log, *args, **kwargs):
                calls.append(kwargs)
                for path in sorted(Path(polydata).glob('*.vtp'))[partition::partitions]:
                    (outdir / path.name).write_bytes(b'hardened')
                log.write_text('ok')

            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher, '_run_slicer', side_effect=fake_worker):
                with patch('sys.argv', ['wm_harden_transform.py', str(src), str(root / 'out_auto'),
                                        'auto', '-t', tfm, '-i', '--drop-tensors']):
                    launcher.main()
                self.assertEqual(calls, [])
                src_vec = root / 'in_vec'
                src_vec.mkdir()
                wma.io.write_polydata(self._make_cluster_polydata(
                    coords, [1.0, 2.0], tensors=True, vectors=True), str(src_vec / 'c.vtp'))
                with patch('sys.argv', ['wm_harden_transform.py', str(src_vec), str(root / 'out_vec'),
                                        'auto', '-t', tfm, '-i', '--drop-tensors']):
                    launcher.main()
            self.assertEqual(calls, [{'drop_tensors': True}])
            self.assertEqual(wma.transform.tensor_data_arrays(
                wma.io.read_polydata(str(root / 'out_auto' / 'cluster_00001.vtp'))), [])

            with patch.object(launcher.subprocess, 'run') as run:
                launcher._run_slicer(src, tfm, True, fake_slicer, 'helper.py', root, 0, 1,
                                     root / 'log.txt', no_xvfb=True, drop_tensors=True)
            command = run.call_args.args[0]
            self.assertLess(command.index('--drop-tensors'), command.index('--python-code'))

            with patch('sys.argv', ['wm_harden_transform.py', str(src), str(root / 'x'), 'none',
                                    '-t', tfm, '--drop-tensors', '--keep-tensors-unrotated']), \
                    patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit):
                    launcher.main()

    def test_pure_python_converts_space_lps_before_hardening(self):
        with tempfile.TemporaryDirectory(prefix='wma lps harden ') as temporary:
            root = Path(temporary)
            source = root / 'input'
            source.mkdir()

            def _add_space(pd, space_value):
                arr = vtk.vtkStringArray()
                arr.SetName('SPACE')
                arr.InsertNextValue(space_value)
                pd.GetFieldData().AddArray(arr)

            # Non-empty LPS cluster with point (10, 20, 30)
            pd_lps = self._make_cluster_polydata(
                [[[10.0, 20.0, 30.0], [-10.0, -20.0, 30.0]]], hemi_labels=[1.0])
            _add_space(pd_lps, 'LPS')
            wma.io.write_polydata(pd_lps, str(source / 'cluster_00001.vtp'))

            # 0-cell / 0-point LPS polydata (must not retain stale SPACE=LPS)
            pd_empty_lps = vtk.vtkPolyData()
            pd_empty_lps.SetPoints(vtk.vtkPoints())
            pd_empty_lps.SetLines(vtk.vtkCellArray())
            _add_space(pd_empty_lps, 'lps')
            wma.io.write_polydata(pd_empty_lps, str(source / 'cluster_00002.vtp'))

            # 0-cell polydata with unreferenced points and SPACE=LPS
            pd_pts_only_lps = vtk.vtkPolyData()
            pts_only = vtk.vtkPoints()
            pts_only.InsertNextPoint(10.0, 20.0, 30.0)
            pd_pts_only_lps.SetPoints(pts_only)
            pd_pts_only_lps.SetLines(vtk.vtkCellArray())
            _add_space(pd_pts_only_lps, 'LPS')
            wma.io.write_polydata(pd_pts_only_lps, str(source / 'cluster_00003.vtp'))

            # Identity ITK transform -> LPS (10, 20, 30) must become RAS (-10, -20, 30)
            id_tx = vtk.vtkTransform()
            id_tfm = Path(wma.io.write_transforms_to_itk_format([id_tx], str(root), ['id'])[0])
            out_id = root / 'out_id'
            with patch('sys.argv', [
                'wm_harden_transform.py', str(source), str(out_id), '-t', str(id_tfm), '--pure-python'
            ]):
                launcher.main()

            out1 = wma.io.read_polydata(str(out_id / 'cluster_00001.vtp'))
            np.testing.assert_allclose(
                vtk_to_numpy(out1.GetPoints().GetData()),
                np.array([[-10.0, -20.0, 30.0], [10.0, 20.0, 30.0]]),
                atol=1e-5,
            )
            self.assertEqual(out1.GetFieldData().GetAbstractArray('SPACE').GetValue(0), 'RAS')

            out2 = wma.io.read_polydata(str(out_id / 'cluster_00002.vtp'))
            self.assertEqual(out2.GetNumberOfCells(), 0)
            self.assertEqual(out2.GetFieldData().GetAbstractArray('SPACE').GetValue(0), 'RAS')

            out3 = wma.io.read_polydata(str(out_id / 'cluster_00003.vtp'))
            np.testing.assert_allclose(
                vtk_to_numpy(out3.GetPoints().GetData()),
                np.array([[-10.0, -20.0, 30.0]]),
                atol=1e-5,
            )
            self.assertEqual(out3.GetFieldData().GetAbstractArray('SPACE').GetValue(0), 'RAS')

            # Tensors in an LPS file are LPS tensors: they flip with the points.
            tensor_lps = np.array([[2.0, 0.3, 0.4], [0.3, 1.0, 0.2], [0.4, 0.2, 0.5]])
            pd_tensor = self._make_cluster_polydata(
                [[[10.0, 20.0, 30.0], [-10.0, -20.0, 30.0]]], hemi_labels=[1.0])
            tarr = numpy_to_vtk(np.tile(tensor_lps.ravel(), (2, 1)), deep=True)
            tarr.SetName('tensor1')
            pd_tensor.GetPointData().AddArray(tarr)
            _add_space(pd_tensor, 'LPS')
            tensor_src = root / 'tensor_input'
            tensor_src.mkdir()
            wma.io.write_polydata(pd_tensor, str(tensor_src / 'c.vtp'))
            with patch('sys.argv', ['wm_harden_transform.py', str(tensor_src), str(root / 'out_tensor'),
                                    '-t', str(id_tfm), '--pure-python']):
                launcher.main()
            flip = np.diag([-1.0, -1.0, 1.0])
            np.testing.assert_allclose(
                vtk_to_numpy(wma.io.read_polydata(str(root / 'out_tensor' / 'c.vtp'))
                             .GetPointData().GetArray('tensor1')).reshape(-1, 3, 3),
                np.broadcast_to(flip @ tensor_lps @ flip, (2, 3, 3)), atol=1e-12)

            # Translated ITK transform applied after LPS->RAS conversion
            shift_tx = vtk.vtkTransform()
            shift_tx.Translate(2.0, -3.0, 4.0)
            shift_tfm = Path(wma.io.write_transforms_to_itk_format([shift_tx], str(root), ['shift'])[0])
            out_shift = root / 'out_shift'
            with patch('sys.argv', [
                'wm_harden_transform.py', str(source), str(out_shift), '-t', str(shift_tfm), '--pure-python'
            ]):
                launcher.main()
            out1_shift = wma.io.read_polydata(str(out_shift / 'cluster_00001.vtp'))
            np.testing.assert_allclose(
                vtk_to_numpy(out1_shift.GetPoints().GetData())[0],
                np.array([-8.0, -23.0, 34.0]),
                atol=1e-5,
            )
            self.assertEqual(out1_shift.GetFieldData().GetAbstractArray('SPACE').GetValue(0), 'RAS')

    def test_pure_python_and_auto_harden_valid_bspline_transform(self):
        with tempfile.TemporaryDirectory(prefix='wma bspline harden ') as temporary:
            root = Path(temporary)
            source = root / 'input'
            out_pure = root / 'out_pure'
            out_auto = root / 'out_auto'
            source.mkdir()

            pd_free = self._make_cluster_polydata(
                [[[-10.0, 5.0, 2.0], [10.0, -5.0, 8.0]]], hemi_labels=[1.0])
            wma.io.write_polydata(pd_free, str(source / 'cluster_00001.vtp'))

            disp = np.zeros((4, 4, 4, 3), dtype=np.float64)
            disp[:, :, :, 0] = 3.0
            disp[:, :, :, 1] = -2.0
            disp[:, :, :, 2] = 1.5
            image = vtk.vtkImageData()
            image.SetDimensions(4, 4, 4)
            image.SetOrigin(-100.0, -100.0, -100.0)
            image.SetSpacing(200.0 / 3.0, 200.0 / 3.0, 200.0 / 3.0)
            from vtk.util.numpy_support import numpy_to_vtk
            image.GetPointData().SetScalars(numpy_to_vtk(disp.reshape(-1, 3), deep=True))
            bs = vtk.vtkBSplineTransform()
            bs.SetBorderModeToZero()
            bs.SetCoefficientData(image)
            bs_tfm = Path(wma.io.write_transforms_to_itk_format([bs], str(root), ['bs'])[0])

            stdout_auto = io.StringIO()
            with patch.object(launcher, '_run_slicer', side_effect=AssertionError('Slicer must not run')), \
                    patch('sys.stdout', stdout_auto), \
                    patch('sys.argv', [
                        'wm_harden_transform.py', str(source), str(out_auto), 'auto',
                        '-t', str(bs_tfm), '-i', '-j', '1',
                    ]):
                launcher.main()
            self.assertIn('pure-Python/VTK nonrigid', stdout_auto.getvalue())
            self.assertTrue((out_auto / 'transform_complete.log').is_file())

            with patch('sys.argv', [
                'wm_harden_transform.py', str(source), str(out_pure),
                '-t', str(bs_tfm), '-i', '--pure-python',
            ]):
                launcher.main()

            out_pd = wma.io.read_polydata(str(out_pure / 'cluster_00001.vtp'))
            tx_ras = wma.transform.read_itk_transform_ras(str(bs_tfm), inverse=True)
            expected_pd = wma.transform.apply_transform_to_polydata(pd_free, tx_ras)
            np.testing.assert_allclose(
                vtk_to_numpy(out_pd.GetPoints().GetData()),
                vtk_to_numpy(expected_pd.GetPoints().GetData()),
                atol=1e-6,
            )


    def _load_slicer_helper(self):
        import types
        with patch.dict(sys.modules, {'slicer': types.ModuleType('slicer')}):
            spec = importlib.util.spec_from_file_location(
                'harden_helper_split_test', ROOT / 'bin' / 'harden_transform_with_slicer.py')
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
        return helper

    def test_split_of_an_empty_vtk_file_writes_three_empty_files(self):
        # The legacy .vtk writer drops empty point arrays, so an empty cluster has
        # no HemisphereLocation: both engines split it into three empty files.
        folders = ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'input'
            source.mkdir()
            wma.io.write_polydata(self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]], [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]]],
                hemi_labels=[1.0, 2.0]), str(source / 'cluster_00001.vtk'))
            empty = self._make_cluster_polydata([], hemi_labels=[])
            wma.io.write_polydata(empty, str(source / 'cluster_empty.vtk'))
            reread = wma.io.read_polydata(str(source / 'cluster_empty.vtk'))
            self.assertEqual(reread.GetPointData().GetNumberOfArrays(), 0)
            tx = vtk.vtkTransform()
            tx.Translate(2.0, -3.0, 4.0)
            tfm = Path(wma.io.write_transforms_to_itk_format([tx], str(root), ['case'])[0])
            outdir, splitdir = root / 'out', root / 'split'
            argv = ['wm_harden_transform.py', str(source), str(outdir), '-t', str(tfm),
                    '-j', '1', '--pure-python', '--split-output-directory', str(splitdir)]
            with patch('sys.argv', argv):
                launcher.main()
            self.assertTrue((outdir / 'transform_complete.log').is_file())
            for folder, lines in zip(folders, (1, 1, 0)):
                self.assertEqual(wma.io.read_polydata(
                    str(splitdir / folder / 'cluster_00001.vtk')).GetNumberOfLines(), lines)
                self.assertTrue((splitdir / folder / 'cluster_empty.vtk').is_file())
                self.assertEqual(wma.io.read_polydata(
                    str(splitdir / folder / 'cluster_empty.vtk')).GetNumberOfLines(), 0)

            helper = self._load_slicer_helper()
            slicer_split = root / 'slicer-split'
            for folder in folders:
                (slicer_split / folder).mkdir(parents=True)
            helper.split_polydata(reread, str(outdir / 'cluster_empty.vtk'), str(slicer_split))
            for folder in folders:
                self.assertTrue((slicer_split / folder / 'cluster_empty.vtk').is_file())
                self.assertEqual(wma.io.read_polydata(
                    str(slicer_split / folder / 'cluster_empty.vtk')).GetNumberOfLines(), 0)
            labeled_without_array = self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]]], hemi_labels=[1.0])
            labeled_without_array.GetPointData().RemoveArray('HemisphereLocation')
            with self.assertRaisesRegex(RuntimeError, 'HemisphereLocation is missing'):
                helper.split_polydata(labeled_without_array, 'c.vtk', str(slicer_split))

    def test_slicer_split_runs_without_joblib(self):
        # 3D Slicer's own Python often has no joblib: the helper's split must not
        # import it (it did through wm_separate_clusters_by_hemisphere and wma.io).
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'c.vtp'
            wma.io.write_polydata(self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0]], [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]]],
                hemi_labels=[1.0, 2.0]), str(source))
            folders = ('tracts_left_hemisphere', 'tracts_right_hemisphere', 'tracts_commissural')
            for folder in folders:
                (root / 'split' / folder).mkdir(parents=True)
            code = '\n'.join([
                'import importlib.util, sys, types',
                "sys.modules['joblib'] = None",
                "sys.modules['slicer'] = types.ModuleType('slicer')",
                'spec = importlib.util.spec_from_file_location("helper", sys.argv[1])',
                'helper = importlib.util.module_from_spec(spec)',
                'spec.loader.exec_module(helper)',
                'wma, _ = helper._prepare_split_modules()',
                'pd = wma.io.read_polydata(sys.argv[2])',
                'helper.split_polydata(pd, sys.argv[2], sys.argv[3])',
            ])
            env = dict(os.environ)
            env['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + [
                p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])
            result = subprocess.run(
                [sys.executable, '-c', code, str(ROOT / 'bin' / 'harden_transform_with_slicer.py'),
                 str(source), str(root / 'split')],
                capture_output=True, text=True, env=env, timeout=300)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            for folder, lines in zip(folders, (1, 1, 0)):
                self.assertTrue((root / 'split' / folder / 'c.vtp').is_file())
                self.assertEqual(wma.io.read_polydata(
                    str(root / 'split' / folder / 'c.vtp')).GetNumberOfLines(), lines)

    def test_io_errors_glob_escape_hemisphere_scatter_and_mrml_escape(self):
        import xml.etree.ElementTree as ET
        from whitematteranalysis._hemisphere import (
            read_mask_location_from_vtk,
            write_mask_location_to_vtk,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Corrupt VTP and VTK must raise OSError
            bad_vtp = root / 'bad.vtp'
            bad_vtp.write_text('not valid xml', encoding='utf-8')
            with self.assertRaises(OSError):
                wma.io.read_polydata(str(bad_vtp))
            with self.assertRaises(OSError):
                wma.io.read_polydata(str(bad_vtp), geometry_only=True)

            bad_vtk = root / 'bad.vtk'
            bad_vtk.write_text('not valid vtk', encoding='utf-8')
            with self.assertRaises(OSError):
                wma.io.read_polydata(str(bad_vtk))

            # Valid empty VTP still reads cleanly after error
            empty_vtp = root / 'empty.vtp'
            wma.io.write_polydata(vtk.vtkPolyData(), str(empty_vtp))
            empty_pd = wma.io.read_polydata(str(empty_vtp), geometry_only=True)
            self.assertEqual(empty_pd.GetNumberOfPoints(), 0)

            # Directories with [bracket] characters still list VTK/VTP and .tfm files
            bracket_dir = root / 'sub[01]'
            bracket_dir.mkdir()
            wma.io.write_polydata(vtk.vtkPolyData(), str(bracket_dir / 'a.vtp'))
            (bracket_dir / 'a.tfm').write_text('#tfm\n', encoding='utf-8')
            self.assertEqual(wma.io.list_vtk_files(str(bracket_dir)), [str(bracket_dir / 'a.vtp')])
            self.assertEqual(wma.io.list_transform_files(str(bracket_dir)), [str(bracket_dir / 'a.tfm')])

            # MRML XML escaping handles '&' and quotes in tract names
            mrml_path = root / 'scene.mrml'
            wma.mrml.write(
                [str(root / 'T_Intra-CBLM-I&P.vtp')],
                np.array([[100, 150, 200]]),
                str(mrml_path),
            )
            parsed = ET.parse(str(mrml_path))
            bundle = parsed.find('.//FiberBundle')
            self.assertEqual(bundle.attrib['name'], 'T_Intra-CBLM-I&P')

        # Non-sequential connectivity scatters hemisphere labels to actual point IDs
        pts = vtk.vtkPoints()
        for x in range(4):
            pts.InsertNextPoint(float(x), 0.0, 0.0)
        lines = vtk.vtkCellArray()
        # Line 0 uses point IDs [3, 2]; Line 1 uses point IDs [1, 0]
        lines.InsertNextCell(2, [3, 2])
        lines.InsertNextCell(2, [1, 0])
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(lines)
        # Include a non-numeric vtkStringArray to ensure _hemisphere skips array is None cleanly
        sarr = vtk.vtkStringArray()
        sarr.SetName('Tags')
        for _ in range(4):
            sarr.InsertNextValue('x')
        pd.GetPointData().AddArray(sarr)

        write_mask_location_to_vtk(pd, np.array([1.0, 2.0]))
        found, read_labels = read_mask_location_from_vtk(pd)
        self.assertTrue(found)
        np.testing.assert_allclose(read_labels, [1.0, 2.0])

    def test_clone_transform_is_thread_safe_for_bspline(self):
        from concurrent.futures import ThreadPoolExecutor
        bs = vtk.vtkBSplineTransform()
        img = vtk.vtkImageData()
        img.SetDimensions(4, 4, 4)
        img.SetOrigin(-50.0, -50.0, -50.0)
        img.SetSpacing(40.0, 40.0, 40.0)
        img.AllocateScalars(vtk.VTK_DOUBLE, 3)
        img.GetPointData().GetScalars().Fill(1.25)
        bs.SetCoefficientData(img)
        gt = vtk.vtkGeneralTransform()
        gt.Concatenate(bs)
        gt.Update()

        pd = self._make_cluster_polydata(
            [[[-10.0, 0.0, 0.0], [10.0, 5.0, 2.0]]], hemi_labels=[1.0])
        expected = vtk_to_numpy(
            wma.transform.apply_transform_to_polydata(pd, gt).GetPoints().GetData())

        def _worker(_):
            cloned = wma.transform.clone_transform(gt)
            return vtk_to_numpy(
                wma.transform.apply_transform_to_polydata(pd, cloned).GetPoints().GetData())

        with ThreadPoolExecutor(max_workers=4) as pool:
            for actual in pool.map(_worker, range(8)):
                np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_auto_prefetch_cache_respects_memory_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = root / 'in'
            out_zero = root / 'out_zero'
            src.mkdir()
            tx = vtk.vtkTransform()
            tx.Translate(1.0, 2.0, 3.0)
            tfm = wma.io.write_transforms_to_itk_format([tx], str(root), ['lin'])[0]
            pd = self._make_cluster_polydata(
                [[[-10.0, 0.0, 0.0], [10.0, 5.0, 2.0]]], hemi_labels=[1.0])
            for name in ('c1.vtp', 'c2.vtp'):
                wma.io.write_polydata(pd, str(src / name))

            fake_slicer = root / 'Slicer'
            fake_slicer.write_text('#!/bin/sh\nexit 0\n')
            with patch.object(launcher.shutil, 'which', return_value=str(fake_slicer)), \
                    patch.object(launcher, '_AUTO_PREFETCH_CACHE_BYTES', 0), \
                    patch.object(wma.io, 'read_polydata', wraps=wma.io.read_polydata) as spy, \
                    patch('sys.argv', ['wm_harden_transform.py', str(src), str(out_zero), 'auto', '-t', tfm, '-i']):
                launcher.main()
            self.assertEqual(spy.call_count, 4)
            self.assertEqual(wma.io.read_polydata(str(out_zero / 'c1.vtp')).GetNumberOfLines(), 1)
            self.assertEqual(wma.io.read_polydata(str(out_zero / 'c2.vtp')).GetNumberOfLines(), 1)


if __name__ == '__main__':
    unittest.main()
