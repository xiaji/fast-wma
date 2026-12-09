"""Regression tests for fixes from the 2026-12 package review."""
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import vtk
from vtk.util import numpy_support

import whitematteranalysis as wma
from whitematteranalysis import cli

from test_atlas_construction import _make_bundle_polydata


def _interleaved_nystrom_mask():
    # spectral() needs >= 100 Nystrom fibers; interleave A and B fibers so
    # the (A, B) order differs from the input order.
    mask = np.ones(180, dtype=bool)
    mask[1::3] = False
    return mask


def _build_nystrom_atlas(nystrom_mask):
    pd, n_fibers = _make_bundle_polydata(seed=7, fibers_per_cluster=60)
    assert nystrom_mask.shape == (n_fibers,)
    np.random.seed(123)
    out_pd, _, _, _, _, atlas, reject_idx = wma.cluster.spectral(
        pd, number_of_clusters=3, number_of_eigenvectors=3, sigma=30.0,
        threshold=0.0, number_of_jobs=1, use_nystrom=True,
        nystrom_mask=nystrom_mask.copy(), distance_method='MeanSquared',
        outlier_std_threshold=np.inf, pos_def_approx=True, bilateral=False,
        use_gpu=False)
    assert len(reject_idx) == 0
    return out_pd, atlas


def _cell_array(polydata, name):
    return numpy_support.vtk_to_numpy(polydata.GetCellData().GetArray(name))


class GpuKmeansSeedTests(unittest.TestCase):
    """Item 1: GPU k-means init follows numpy's global seed like scipy."""

    def test_global_seed_matches_scipy_points_init_and_is_reproducible(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('torch is required')
        import scipy.cluster.vq

        data = np.random.RandomState(4).normal(size=(300, 5))
        np.random.seed(11)
        exp_c, exp_l = scipy.cluster.vq.kmeans2(data, 6, iter=10, minit='points')
        runs = []
        for _ in range(2):
            np.random.seed(11)
            runs.append(wma.gpu.linalg.kmeans2(
                data, 6, n_iter=10, gpu_float32=False, device='cpu'))
        for act_c, act_l in runs:
            np.testing.assert_array_equal(act_l, exp_l)
            np.testing.assert_allclose(act_c, exp_c, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(runs[0][0], runs[1][0])


class SpectralRowSumTests(unittest.TestCase):

    def test_nystrom_row_sums_follow_output_fiber_order(self):
        """Item 3: a non-contiguous Nystrom mask must not permute row sums."""
        nystrom_mask = _interleaved_nystrom_mask()
        out_pd, atlas = _build_nystrom_atlas(nystrom_mask)
        total = _cell_array(out_pd, 'TotalFiberSimilarity')
        self.assertEqual(total.shape, (180,))
        np.testing.assert_allclose(
            total[nystrom_mask], atlas.row_sum_1.astype(np.float32), rtol=1e-6)

    def test_atlas_label_writes_subject_row_sums(self):
        """Item 2: labelled output gets the subject row sums, not the atlas ones."""
        nystrom_mask = _interleaved_nystrom_mask()
        _, atlas = _build_nystrom_atlas(nystrom_mask)
        subject, n_subject = _make_bundle_polydata(seed=8, fibers_per_cluster=10)

        B = wma.cluster._rectangular_similarity_matrix(
            subject, wma.cluster._ensure_nystrom_polydata(atlas),
            atlas.threshold, atlas.sigma, 1,
            distance_method=atlas.distance_method, bilateral=atlas.bilateral,
            use_gpu=False)
        expected = np.sum(B, axis=0) + np.dot(atlas.row_sum_matrix, B)
        self.assertEqual(expected.shape, (n_subject,))

        for cpu_fast in (False, True):
            with self.subTest(cpu_fast=cpu_fast):
                pd = vtk.vtkPolyData()
                pd.DeepCopy(subject)
                with patch.object(wma.gpu.config, 'requested', False), \
                        patch.object(wma.gpu.config, 'cpu_fast_enabled',
                                     return_value=cpu_fast):
                    out_pd = wma.cluster.spectral_atlas_label(
                        pd, atlas, number_of_jobs=1, use_gpu=False)[0]
                total = _cell_array(out_pd, 'TotalFiberSimilarity')
                np.testing.assert_allclose(
                    total, expected.astype(np.float32), rtol=1e-5)


class LateralityPickleTests(unittest.TestCase):
    """Item 4: laterality pickles are written and read in binary mode."""

    def test_write_read_round_trip(self):
        pd, n_fibers = _make_bundle_polydata(seed=1, fibers_per_cluster=2)
        res = wma.io.LateralityResults()
        res.polydata = pd
        res.laterality_index = np.linspace(-1.0, 1.0, n_fibers)
        res.left_hem_similarity = np.arange(n_fibers, dtype=float)
        res.right_hem_similarity = np.arange(n_fibers, dtype=float)[::-1]
        res.hemisphere = np.array([1, -1] * (n_fibers // 2))
        res.left_hem_distance = np.eye(3)
        res.right_hem_distance = 2 * np.eye(3)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'li')
            res.write(out_dir, savedist=True)
            with open(os.path.join(out_dir, 'pickle_hemisphere.txt'), 'rb') as fid:
                np.testing.assert_array_equal(pickle.load(fid), res.hemisphere)
            back = wma.io.LateralityResults()
            back.read(out_dir, readpd=True, readdist=True)
        for name in ('laterality_index', 'left_hem_similarity', 'right_hem_similarity',
                     'hemisphere', 'left_hem_distance', 'right_hem_distance'):
            np.testing.assert_array_equal(getattr(back, name), getattr(res, name))
        self.assertEqual(back.polydata.GetNumberOfLines(), n_fibers)


class TractMeasurementTests(unittest.TestCase):
    """Item 5: measurement loading works on NumPy >= 1.24 (no numpy.float)."""

    def test_load_measurement_parses_float_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'sub-01.txt')
            with open(path, 'w') as fid:
                fid.write('Name\tNum_Points\tNum_Fibers\tFA1.Mean\n')
                fid.write('cluster_00001.vtp\t150\t10\t0.45\n')
                fid.write('cluster_00002.vtp\t75\t5\t\n')
            tm = wma.tract_measurement.load_measurement(path)
        self.assertEqual(tm.case_id, 'sub-01')
        self.assertEqual(tm.measurement_matrix.dtype, np.float64)
        np.testing.assert_array_equal(tm.get_measurements_by_name('Num_Fibers'), [10.0, 5.0])
        self.assertTrue(np.isnan(tm.measurement_matrix[1, 2]))


class CliSignalExitTests(unittest.TestCase):
    """Item 6: a wrapped script killed by a signal exits 1, not 256 - n."""

    def test_negative_returncode_maps_to_runtime_failure(self):
        def fake_run(cmd, env=None):
            return subprocess.CompletedProcess(cmd, -9)

        with patch.object(cli, 'resolve_script', return_value='/fake/wm_cluster_from_atlas.py'), \
                patch.object(cli.subprocess, 'run', side_effect=fake_run):
            self.assertEqual(cli.main(['cluster', 'x']), 1)

        with patch.object(cli, 'resolve_script', return_value='/fake/wm_cluster_from_atlas.py'), \
                patch.object(cli.subprocess, 'run',
                             side_effect=lambda cmd, env=None: subprocess.CompletedProcess(cmd, 3)):
            self.assertEqual(cli.main(['cluster', 'x']), 3)


class PolydataExtensionCaseTests(unittest.TestCase):
    """Item 7: .VTK/.VTP extensions are read and written like lower case."""

    def test_upper_case_extensions_round_trip(self):
        pd, n_fibers = _make_bundle_polydata(seed=2, fibers_per_cluster=3)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ('.VTK', '.VTP', '.Vtp'):
                with self.subTest(ext=ext):
                    path = os.path.join(tmp, 'tract' + ext)
                    wma.io.write_polydata(pd, path)
                    self.assertTrue(os.path.isfile(path))
                    for geometry_only in (False, True):
                        back = wma.io.read_polydata(path, geometry_only=geometry_only)
                        self.assertIsNotNone(back)
                        self.assertEqual(back.GetNumberOfLines(), n_fibers)



def _short_fiber_polydata(n_fibers=6, n_pts=3):
    """Polydata whose fibers all have fewer than 5 points."""
    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    for f in range(n_fibers):
        lines.InsertNextCell(n_pts)
        for p in range(n_pts):
            lines.InsertCellPoint(pts.InsertNextPoint(float(f), float(p), 0.0))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    return pd


class LegacyCrashTests(unittest.TestCase):
    """Level-1 fixes: legacy paths that crashed on real inputs."""

    def test_spectral_without_nystrom_fails_with_clear_error(self):
        pd, _ = _make_bundle_polydata(seed=7, fibers_per_cluster=20)
        with self.assertRaisesRegex(ValueError, r'use_nystrom=False\) is not supported'):
            wma.cluster.spectral(pd, number_of_clusters=3, number_of_eigenvectors=3,
                                 sigma=30.0, number_of_jobs=1, use_nystrom=False,
                                 distance_method='MeanSquared', use_gpu=False)

    def test_load_atlas_missing_files_raise_os_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotADirectoryError):
                wma.cluster.load_atlas(os.path.join(tmp, 'missing'), 'atlas')
            with self.assertRaises(FileNotFoundError):
                wma.cluster.load_atlas(tmp, 'atlas')

    def test_preprocess_all_short_fibers_keeps_none(self):
        pd = _short_fiber_polydata()
        out = wma.filter.preprocess(pd, 40)
        self.assertEqual(out.GetNumberOfLines(), 0)
        out, idx = wma.filter.preprocess(pd, 40, return_indices=True)
        self.assertEqual(len(idx), 0)

    def test_laterality_script_with_outlier_removal_writes_results(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pd, _ = _make_bundle_polydata(seed=3, fibers_per_cluster=10)
        with tempfile.TemporaryDirectory() as tmp:
            in_dir, out_dir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
            os.mkdir(in_dir)
            wma.io.write_polydata(pd, os.path.join(in_dir, 'sub-01.vtp'))
            env = dict(os.environ, MPLBACKEND='Agg',
                       PYTHONPATH=os.pathsep.join(filter(None, [repo, os.environ.get('PYTHONPATH')])))
            proc = subprocess.run(
                [sys.executable, os.path.join(repo, 'utilities', 'wm_laterality_all.py'),
                 in_dir, out_dir, '-rm_outlier', '-s', '20'],
                env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
            with open(os.path.join(out_dir, 'sub-01', 'pickle_laterality_index.txt'), 'rb') as fid:
                self.assertEqual(len(pickle.load(fid)), pd.GetNumberOfLines())


class DemographicsXlsxTests(unittest.TestCase):
    """Level-1 fix: .xlsx demographics load with xlrd >= 2 (via openpyxl)."""

    def test_load_xlsx_demographics(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest('openpyxl is required')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'Demo.XLSX')
            wb = openpyxl.Workbook()
            ws = wb.active
            for row in (('subjectID', 'groupID', 'Age'), ('sub-01', 1, 30),
                        ('sub-02', 2, None)):
                ws.append(row)
            wb.save(path)
            dg = wma.tract_measurement.load_demographics(path)
        self.assertEqual(dg.demographics_header, ['subjectID', 'groupID', 'Age'])
        self.assertEqual(dg.case_id_list, ['sub-01', 'sub-02'])
        self.assertEqual(dg.group_id_list, ['1', '2'])
        self.assertEqual(dg.get_demographics_by_header('Age'), ['30', ''])


class PipelineRobustnessTests(unittest.TestCase):
    """Level-2 fixes: ORG pipeline and atlas-cache robustness."""

    def test_existing_output_fails_before_reading_input(self):
        from pathlib import Path
        from test_org_pipeline_cli import _build_synthetic_org_atlas
        from whitematteranalysis.pipelines import ORGParcellationPipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_org_atlas(root / 'atlas')
            subject = root / 'sub-01.vtp'
            subject.write_text('not a tractogram')
            (root / 'out' / 'sub-01').mkdir(parents=True)
            (root / 'out' / 'sub-01' / 'old.txt').write_text('x')
            with patch.object(wma.io, 'read_polydata', wraps=wma.io.read_polydata) as reader:
                with ORGParcellationPipeline(root / 'atlas', gpu=False, jobs=1) as pipe:
                    reader.reset_mock()
                    with self.assertRaises(FileExistsError):
                        pipe.run(subject, root / 'out')
                self.assertNotIn(str(subject), [str(c.args[0]) for c in reader.call_args_list])

    def test_session_close_empties_device_cache_without_importing_torch(self):
        from whitematteranalysis.gpu import _memory
        from whitematteranalysis.pipelines.org import _AtlasSession
        session = _AtlasSession.__new__(_AtlasSession)
        fake_dev = object()

        def _reset():
            session._prepared_gpu = {fake_dev: 'prepared'}
            session._prepared_gpu_key = 'key'
            session._reg_atlas_pd = session._spectral_atlas = None
            session.ref_cache = {}

        fake_torch = type('T', (), {'cuda': type('C', (), {'is_initialized': staticmethod(lambda: False)})})
        with patch.object(_memory, 'empty_cache') as empty:
            _reset()
            with patch.dict(sys.modules, {'torch': fake_torch}):
                session.close()
            empty.assert_called_once_with(fake_dev)
            self.assertIsNone(session._prepared_gpu)

            empty.reset_mock()
            _reset()
            with patch.dict(sys.modules, {'torch': None}):
                session.close()
            empty.assert_not_called()

    def test_spectral_cache_key_tracks_resampling_code(self):
        from whitematteranalysis.gpu import atlas_cache
        with tempfile.TemporaryDirectory() as tmp:
            atlas_p, atlas_vtp = os.path.join(tmp, 'atlas.p'), os.path.join(tmp, 'atlas.vtp')
            for path in (atlas_p, atlas_vtp):
                with open(path, 'w') as fid:
                    fid.write('x')
            with patch.dict(os.environ, {'WMA_ATLAS_CACHE': os.path.join(tmp, 'cache')}):
                with patch.object(atlas_cache, '_resampling_digest', return_value='a'):
                    first = atlas_cache._spectral_cache_file(atlas_p, atlas_vtp)
                with patch.object(atlas_cache, '_resampling_digest', return_value='b'):
                    second = atlas_cache._spectral_cache_file(atlas_p, atlas_vtp)
        self.assertNotEqual(first, second)


def _write_complete_output(case_dir, atlas_family='org', reg_mode='rig'):
    import json
    (case_dir / 'AnatomicalTracts').mkdir(parents=True)
    (case_dir / 'AnatomicalTracts' / 'anatomical_tracts_complete.log').write_text('done')
    (case_dir / 'qc_summary.json').write_text(json.dumps(
        {'atlas_family': atlas_family, 'reg_mode': reg_mode, 'retained_clustered_fibers': 7}))


class SkipExistingAndStagingTests(unittest.TestCase):
    """Level-3 fixes: batch skip_existing and the in-process staging guard."""

    def _fake_run_subject(self, calls):
        def _run(case_id, input_path, args, session, workers, slicer_path, progress=None):
            from pathlib import Path
            calls.append(case_id)
            out = Path(args.output) / case_id
            (out / 'AnatomicalTracts').mkdir(parents=True, exist_ok=True)
            return out, {'tracts': {}, 'retained_clustered_fibers': 1, 'stage_timings_s': {}}
        return _run

    def _subjects(self, root):
        from test_pipelines_sdk import _write_synthetic_subject
        in_dir = root / 'in'
        in_dir.mkdir()
        for name in ('sub-A', 'sub-B', 'sub-C'):
            _write_synthetic_subject(in_dir / f'{name}.vtp')
        _write_complete_output(root / 'out' / 'sub-A')
        _write_complete_output(root / 'out' / 'sub-C', reg_mode='nonrig')
        return in_dir

    def test_sdk_batch_skips_complete_outputs_and_rejects_mismatched_ones(self):
        from pathlib import Path
        from test_org_pipeline_cli import _build_synthetic_org_atlas
        from whitematteranalysis.pipelines import ORGParcellationPipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_org_atlas(root / 'atlas')
            in_dir = self._subjects(root)
            calls = []
            with patch('whitematteranalysis.pipelines.org._run_subject',
                       side_effect=self._fake_run_subject(calls)):
                with ORGParcellationPipeline(root / 'atlas', gpu=False, jobs=1) as pipe:
                    batch = pipe.run_batch(in_dir, root / 'out', continue_on_error=True,
                                           skip_existing=True)
        self.assertEqual(calls, ['sub-B'])
        status = {r['case_id']: r['status'] for r in batch.summary['subjects']}
        self.assertEqual(status, {'sub-A': 'skipped', 'sub-B': 'ok', 'sub-C': 'failed'})
        self.assertIn('reg_mode', batch.errors['sub-C'])
        self.assertEqual((batch.summary['skipped_subjects'], batch.succeeded, batch.failed), (1, 1, 1))

    def test_sdk_batch_validates_case_id_before_reading_outputs(self):
        from pathlib import Path
        from test_org_pipeline_cli import _build_synthetic_org_atlas
        from test_pipelines_sdk import _write_synthetic_subject
        from whitematteranalysis.pipelines import ORGParcellationPipeline, org
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_org_atlas(root / 'atlas')
            _write_synthetic_subject(root / 'sub.vtp')
            with patch.object(org, '_completed_subject_qc') as probe:
                with ORGParcellationPipeline(root / 'atlas', gpu=False, jobs=1) as pipe:
                    with self.assertRaises(ValueError):
                        pipe.run_batch([('../x', root / 'sub.vtp')], root / 'out',
                                       continue_on_error=True, skip_existing=True)
            probe.assert_not_called()

    def test_cli_batch_skip_existing_flag(self):
        from pathlib import Path
        from test_org_pipeline_cli import _build_synthetic_org_atlas
        from whitematteranalysis.pipelines import org
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_org_atlas(root / 'atlas')
            in_dir = self._subjects(root)
            calls = []
            args = org._build_arg_parser().parse_args(
                ['-i', str(in_dir), '-o', str(root / 'out'), '-a', str(root / 'atlas'),
                 '-gpu', 'off', '--continue-on-error', '--skip-existing'])
            with patch.object(org, '_run_subject', side_effect=self._fake_run_subject(calls)):
                _, failed = org._run_pipeline_with_status(args)
            import json
            summary = json.loads((root / 'out' / 'batch_qc_summary.json').read_text())
        self.assertEqual(calls, ['sub-B'])
        self.assertEqual(failed, 1)
        self.assertEqual(summary['skipped_subjects'], 1)

    def test_live_staging_directory_is_not_deleted(self):
        from pathlib import Path
        from test_org_pipeline_cli import _build_synthetic_org_atlas
        from test_pipelines_sdk import _write_synthetic_subject
        from whitematteranalysis.pipelines import ORGParcellationPipeline, org
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_org_atlas(root / 'atlas')
            _write_synthetic_subject(root / 'sub-01.vtp')
            staging = (root / 'out').resolve() / f'.staging_sub-01_{os.getpid()}'
            staging.mkdir(parents=True)
            (staging / 'live.txt').write_text('in use')
            org._ACTIVE_STAGING.add(str(staging))
            try:
                with ORGParcellationPipeline(root / 'atlas', gpu=False, jobs=1) as pipe:
                    with self.assertRaisesRegex(RuntimeError, 'already being processed'):
                        pipe.run(root / 'sub-01.vtp', root / 'out')
                self.assertTrue((staging / 'live.txt').is_file())
            finally:
                org._ACTIVE_STAGING.discard(str(staging))
            # A leftover from a finished process is still replaced, and the run cleans up.
            with ORGParcellationPipeline(root / 'atlas', gpu=False, jobs=1) as pipe:
                pipe.run(root / 'sub-01.vtp', root / 'out')
            self.assertFalse(staging.exists())
            self.assertTrue((root / 'out' / 'sub-01' / 'qc_summary.json').is_file())
            self.assertEqual(org._ACTIVE_STAGING, set())


class OomRetryCacheFlushTests(unittest.TestCase):
    """Level-3: the OOM retry flushes the allocator cache after leaving the except
    block, when the failed attempt's tensors (held by the traceback) are freed.
    Measured on an RTX 3090: flushing inside the except left 1 GiB reserved and
    the smaller retry still ran out of memory."""

    def _oom_once(self, real):
        state = {'raised': False}

        def _call(*args, **kwargs):
            if not state['raised']:
                state['raised'] = True
                raise RuntimeError('CUDA out of memory')
            return real(*args, **kwargs)
        return _call

    def test_cache_flush_runs_outside_the_exception_handler(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is required')
        from whitematteranalysis.gpu import _memory, distance, registration
        flushes = []

        def _record_flush(device=None):
            flushes.append(sys.exc_info()[1])

        rng = np.random.RandomState(5)
        Xn, Xm = rng.normal(size=(6, 15, 3)), rng.normal(size=(9, 15, 3))
        cpu = torch.device('cpu')
        calls = [
            ('_fiber_block_distances', lambda: distance._distance_matrix(
                Xn, Xm, 0.0, 'Mean', tile_rows=4)),
            ('_fiber_block_distances', lambda: distance.similarity_row_sums_from_arrays(
                Xn, Xm, 0.0, distance_method='Mean', sigmasq=400.0, tile_rows=4)),
            ('_fiber_block_distances', lambda: distance.total_similarity_matrix_strict(
                Xn, Xm, np.zeros(6, dtype=bool), 0.1, 400.0, tile_rows=4)),
            ('_similarity_tensor_block', lambda: list(distance._iter_rectangular_similarity_arrays(
                Xn, Xm, 0.0, 20.0, distance_method='Mean', tile_rows=4, device=cpu))),
        ]
        with patch.object(distance, 'get_device', return_value=cpu), \
                patch.object(_memory, 'empty_cache', side_effect=_record_flush):
            for name, run in calls:
                flushes.clear()
                with patch.object(distance, name,
                                  side_effect=self._oom_once(getattr(distance, name))):
                    run()
                self.assertEqual(flushes, [None], name)

            flushes.clear()
            F = torch.as_tensor(Xm, dtype=torch.float64)
            M = torch.as_tensor(Xn, dtype=torch.float64)
            with patch.object(registration, '_pairwise_probability',
                              side_effect=self._oom_once(registration._pairwise_probability)):
                registration._inner_loop_objective(F, M, 400.0, cpu, chunk_rows=4)
            self.assertEqual(flushes, [None], '_inner_loop_objective')


class P0CorrectnessAndSecurityTests(unittest.TestCase):
    def test_spectral_cache_hit_reloads_nystrom_polydata_for_unsupported_distance(self):
        import json
        from pathlib import Path
        from whitematteranalysis.gpu import atlas_cache

        pd, _ = _make_bundle_polydata(seed=3, fibers_per_cluster=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atlas_dir = root / 'atlas'
            atlas_dir.mkdir()
            vtp = atlas_dir / 'atlas.vtp'
            p_file = atlas_dir / 'atlas.p'
            wma.io.write_polydata(pd, str(vtp))
            p_file.write_bytes(b'placeholder')
            cache_dir = root / 'cache'
            cache_path = None
            with patch.dict(os.environ, {'WMA_ATLAS_CACHE': str(cache_dir)}):
                cache_path = atlas_cache._spectral_cache_file(str(p_file), str(vtp))
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                m = 4
                meta_json = json.dumps({
                    'number_of_eigenvectors': 1, 'top_count': 2,
                    'sigma': 30.0, 'threshold': 0.0, 'bilateral': False,
                    'distance_method': 'Frechet', 'version': 1.0,
                })
                np.savez(
                    cache_path,
                    nystrom_coords=np.zeros((m, 15, 3), dtype=np.float64),
                    row_sum_1=np.ones(m, dtype=np.float64),
                    row_sum_matrix=np.ones(m, dtype=np.float64),
                    e_vec=np.eye(m, 2, dtype=np.float64),
                    e_val=np.ones(2, dtype=np.float64),
                    e_vec_norm=np.ones(2, dtype=np.float64),
                    centroids=np.zeros((2, 1), dtype=np.float64),
                    metadata=np.array(meta_json),
                )
                loaded = atlas_cache.load_spectral_atlas(str(atlas_dir), 'atlas')
            self.assertIsNotNone(loaded.nystrom_polydata)
            self.assertEqual(loaded.nystrom_polydata.GetNumberOfLines(), pd.GetNumberOfLines())

    def test_safe_extract_zip_blocks_traversal_and_symlinks(self):
        import importlib.util
        import stat
        import zipfile
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            'atlas_dl', Path(__file__).resolve().parents[1] / 'bin' / 'wm_download_anatomically_curated_atlas.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'out'
            out.mkdir()

            slip_zip = root / 'slip.zip'
            with zipfile.ZipFile(slip_zip, 'w') as zf:
                zf.writestr('../escape.txt', 'bad')
            with self.assertRaisesRegex(ValueError, 'unsafe zip member'):
                mod._safe_extract_zip(str(slip_zip), str(out))

            sym_zip = root / 'sym.zip'
            with zipfile.ZipFile(sym_zip, 'w') as zf:
                info = zipfile.ZipInfo('link')
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, '/etc/passwd')
            with self.assertRaisesRegex(ValueError, 'symlink entry'):
                mod._safe_extract_zip(str(sym_zip), str(out))

            ok_zip = root / 'ok.zip'
            with zipfile.ZipFile(ok_zip, 'w') as zf:
                zf.writestr('sub/file.txt', 'good')
            mod._safe_extract_zip(str(ok_zip), str(out))
            self.assertEqual((out / 'sub' / 'file.txt').read_text(), 'good')

    def test_zero_row_sum_is_clamped_without_nan(self):
        from types import SimpleNamespace
        from whitematteranalysis.gpu import cpu_backend

        pd, _ = _make_bundle_polydata(seed=5, fibers_per_cluster=2)
        atlas = SimpleNamespace(
            nystrom_coords=np.zeros((2, 15, 3), dtype=np.float64),
            row_sum_1=np.ones(2, dtype=np.float64),
            row_sum_matrix=np.array([-1.0, -1.0], dtype=np.float64),
            e_vec=np.eye(2, dtype=np.float64),
            e_val=np.array([1.0, 2.0], dtype=np.float64),
            e_vec_norm=np.ones(2, dtype=np.float64),
            centroids=np.zeros((2, 1), dtype=np.float64),
            number_of_eigenvectors=1,
            sigma=10.0,
            threshold=0.0,
            bilateral=False,
            distance_method='StrictSimilarity',
        )
        # B = 1 and row_sum_matrix = [-1, -1] -> row_sum = 0 -> clamped to 0.1 without inf/nan
        with patch.object(cpu_backend, '_distance_matrix', return_value=np.ones((pd.GetNumberOfLines(), 2))):
            embed, labels, dists, row_sum, cols = cpu_backend.atlas_label(pd, atlas, number_of_jobs=1)
        self.assertTrue(np.isfinite(embed).all())
        self.assertTrue(np.all(row_sum[2:] == 0.1))


if __name__ == '__main__':
    unittest.main()
