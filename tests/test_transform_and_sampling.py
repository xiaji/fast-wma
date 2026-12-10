"""Tests for whitematteranalysis.transform and vectorized registration sampling."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import whitematteranalysis as wma
from test_output_pipeline import fixture as tensor_fixture


def _build_polydata(coords_list, point_dtype=np.float64):
    """Build a vtkPolyData from a list of (N_i, 3) fiber coordinate arrays."""
    polydata = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    all_pts = []
    for coords in coords_list:
        start = len(all_pts)
        all_pts.extend(coords)
        ids = vtk.vtkIdList()
        for pid in range(start, len(all_pts)):
            ids.InsertNextId(pid)
        lines.InsertNextCell(ids)
    pts_arr = np.asarray(all_pts, dtype=point_dtype).reshape(-1, 3)
    points.SetData(numpy_to_vtk(pts_arr, deep=True))
    polydata.SetPoints(points)
    polydata.SetLines(lines)
    return polydata


def _vtk_transform_polydata(polydata, transform):
    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputData(polydata)
    tf.SetTransform(transform)
    tf.Update()
    return tf.GetOutput()


class TransformModuleTests(unittest.TestCase):
    def test_lazy_attribute_import_on_wma_package(self):
        from whitematteranalysis import transform as direct_mod
        self.assertIs(wma.transform, direct_mod)

    def test_tensor_data_arrays_names_tensors_but_not_vectors_or_normals(self):
        coords = [np.column_stack([np.arange(5, dtype=np.float64),
                                   np.zeros(5), np.zeros(5)])]
        pd = _build_polydata(coords)
        self.assertEqual(wma.transform.tensor_data_arrays(pd), [])
        self.assertEqual(wma.transform.tensor_data_arrays(None), [])
        for name, comps, setter in (('dirs', 3, 'SetActiveVectors'), ('nrm', 3, 'SetActiveNormals')):
            arr = numpy_to_vtk(np.ones((5, comps)), deep=True)
            arr.SetName(name)
            pd.GetPointData().AddArray(arr)
            getattr(pd.GetPointData(), setter)(name)
        self.assertTrue(wma.transform.has_tensor_arrays(pd))
        self.assertFalse(wma.transform.has_tensor_data(pd))

        ten = numpy_to_vtk(np.zeros((5, 9)), deep=True)
        ten.SetName('tensor1')
        pd.GetPointData().AddArray(ten)
        pd.GetPointData().SetActiveTensors('tensor1')
        plain = numpy_to_vtk(np.zeros((1, 9)), deep=True)
        plain.SetName('cell9')
        pd.GetCellData().AddArray(plain)
        self.assertEqual(wma.transform.tensor_data_arrays(pd), ['tensor1', 'cell9'])
        self.assertTrue(wma.transform.has_tensor_data(pd))
        message = wma.transform.tensor_data_error('/d/a.vtp', pd)
        self.assertTrue(message.startswith('/d/a.vtp has tensor data (tensor1, cell9). '))
        self.assertIn('Pure-Python hardening rotates them', message)

    def test_drop_tensor_data_keeps_vectors_normals_and_scalars(self):
        coords = [np.column_stack([np.arange(5, dtype=np.float64), np.zeros(5), np.zeros(5)])]
        pd = _build_polydata(coords)
        self.assertEqual(wma.transform.drop_tensor_data(pd), [])
        def add(data, name, values, active=None):
            arr = numpy_to_vtk(values, deep=True)
            arr.SetName(name)
            data.AddArray(arr)
            if active:
                getattr(data, active)(name)
        point = pd.GetPointData()
        add(point, 'FA', np.ones(5))
        add(point, 'dirs', np.ones((5, 3)), 'SetActiveVectors')
        add(point, 'nrm', np.ones((5, 3)), 'SetActiveNormals')
        add(point, 'tensor1', np.zeros((5, 9)), 'SetActiveTensors')
        add(point, 'tensor2', np.zeros((5, 9)))
        add(pd.GetCellData(), 'cell9', np.zeros((1, 9)))
        add(pd.GetCellData(), 'cluster', np.ones(1))
        self.assertEqual(wma.transform.drop_tensor_data(pd), ['tensor1', 'tensor2', 'cell9'])
        self.assertFalse(wma.transform.has_tensor_data(pd))
        self.assertIsNone(point.GetTensors())
        self.assertEqual(point.GetVectors().GetName(), 'dirs')
        self.assertEqual(point.GetNormals().GetName(), 'nrm')
        self.assertEqual(sorted(point.GetArrayName(i) for i in range(point.GetNumberOfArrays())),
                         ['FA', 'dirs', 'nrm'])
        self.assertEqual(pd.GetCellData().GetArrayName(0), 'cluster')
        self.assertEqual(pd.GetCellData().GetNumberOfArrays(), 1)

    def test_has_tensor_arrays_detection(self):
        empty = vtk.vtkPolyData()
        self.assertFalse(wma.transform.has_tensor_arrays(empty))

        coords = [np.column_stack([np.arange(5, dtype=np.float64),
                                   np.zeros(5), np.zeros(5)])]
        pd = _build_polydata(coords)
        self.assertFalse(wma.transform.has_tensor_arrays(pd))

        # Scalars, RGB uint8 colors, 10-component embeddings must return False
        scalar = numpy_to_vtk(np.arange(5, dtype=np.float64), deep=True)
        scalar.SetName('scalar')
        pd.GetPointData().AddArray(scalar)
        pd.GetPointData().SetActiveScalars('scalar')

        rgb = numpy_to_vtk(np.zeros((5, 3), dtype=np.uint8), deep=True)
        rgb.SetName('EmbeddingColor')
        pd.GetPointData().AddArray(rgb)

        embed = numpy_to_vtk(np.zeros((1, 10), dtype=np.float32), deep=True)
        embed.SetName('EmbeddingCoordinate')
        pd.GetCellData().AddArray(embed)

        cluster_num = numpy_to_vtk(np.zeros(1, dtype=np.int32), deep=True)
        cluster_num.SetName('ClusterNumber')
        pd.GetCellData().AddArray(cluster_num)
        self.assertFalse(wma.transform.has_tensor_arrays(pd))

        # 9-component array in PointData
        pd_pt9 = _build_polydata(coords)
        arr9 = numpy_to_vtk(np.zeros((5, 9), dtype=np.float32), deep=True)
        arr9.SetName('tensor1')
        pd_pt9.GetPointData().AddArray(arr9)
        self.assertTrue(wma.transform.has_tensor_arrays(pd_pt9))

        # 9-component array in CellData
        pd_cell9 = _build_polydata(coords)
        carr9 = numpy_to_vtk(np.zeros((1, 9), dtype=np.float32), deep=True)
        carr9.SetName('cell_tensors')
        pd_cell9.GetCellData().AddArray(carr9)
        self.assertTrue(wma.transform.has_tensor_arrays(pd_cell9))

        # SetTensors / SetVectors / SetNormals on PointData or CellData
        for setter in ('SetTensors', 'SetVectors', 'SetNormals'):
            comp = 9 if setter == 'SetTensors' else 3
            for loc in ('GetPointData', 'GetCellData'):
                count = 5 if loc == 'GetPointData' else 1
                pd_attr = _build_polydata(coords)
                arr = numpy_to_vtk(np.zeros((count, comp), dtype=np.float32), deep=True)
                arr.SetName(setter + '_arr')
                getattr(pd_attr, loc)().AddArray(arr)
                getattr(getattr(pd_attr, loc)(), setter)(arr)
                self.assertTrue(wma.transform.has_tensor_arrays(pd_attr),
                                f'{setter} on {loc}')

    def test_apply_affine_to_polydata_matches_vtk_and_chunks_cleanly(self):
        rng = np.random.RandomState(123)
        fibers = [rng.normal(scale=40.0, size=(8, 3)) for _ in range(15)]

        tx = vtk.vtkTransform()
        tx.Translate(4.5, -3.25, 7.125)
        tx.RotateX(15.0)
        tx.RotateY(-22.5)
        tx.RotateZ(9.0)
        tx.Scale(1.04, 0.96, 1.02)
        m_vtk = tx.GetMatrix()
        m_np = np.array([[m_vtk.GetElement(i, j) for j in range(4)] for i in range(4)],
                        dtype=np.float64)

        for dtype in (np.float32, np.float64):
            pd = _build_polydata(fibers, point_dtype=dtype)
            # Attach non-tensor attributes to verify preservation
            pt_scalar = numpy_to_vtk(np.arange(pd.GetNumberOfPoints(), dtype=np.float32), deep=True)
            pt_scalar.SetName('HemisphereLocation')
            pd.GetPointData().AddArray(pt_scalar)
            cell_scalar = numpy_to_vtk(np.arange(pd.GetNumberOfLines(), dtype=np.int32), deep=True)
            cell_scalar.SetName('ClusterNumber')
            pd.GetCellData().AddArray(cell_scalar)
            pd.GetCellData().SetActiveScalars('ClusterNumber')
            text = vtk.vtkStringArray()
            text.SetName('SPACE')
            text.InsertNextValue('RAS')
            pd.GetFieldData().AddArray(text)

            before_pts = vtk_to_numpy(pd.GetPoints().GetData()).copy()
            expected_pd = _vtk_transform_polydata(pd, tx)
            expected_pts = vtk_to_numpy(expected_pd.GetPoints().GetData())

            for transform_arg in (tx, m_vtk, m_np):
                with self.subTest(dtype=dtype, arg=type(transform_arg).__name__):
                    with patch.object(vtk, 'vtkTransformPolyDataFilter',
                                      side_effect=AssertionError('should not delegate without tensors')):
                        actual_pd = wma.transform.apply_affine_to_polydata(
                            pd, transform_arg, chunk_points=17)
                    actual_pts = vtk_to_numpy(actual_pd.GetPoints().GetData())
                    self.assertEqual(actual_pts.dtype, dtype)
                    if dtype == np.float32:
                        np.testing.assert_allclose(actual_pts, expected_pts, atol=1e-5, rtol=1e-6)
                    else:
                        np.testing.assert_allclose(actual_pts, expected_pts, atol=1e-12, rtol=1e-13)
                    # Input untouched
                    np.testing.assert_array_equal(vtk_to_numpy(pd.GetPoints().GetData()), before_pts)
                    # Metadata & connectivity preserved
                    np.testing.assert_array_equal(
                        vtk_to_numpy(actual_pd.GetPointData().GetArray('HemisphereLocation')),
                        vtk_to_numpy(pd.GetPointData().GetArray('HemisphereLocation')))
                    np.testing.assert_array_equal(
                        vtk_to_numpy(actual_pd.GetCellData().GetArray('ClusterNumber')),
                        vtk_to_numpy(pd.GetCellData().GetArray('ClusterNumber')))
                    self.assertEqual(actual_pd.GetCellData().GetScalars().GetName(), 'ClusterNumber')
                    self.assertEqual(actual_pd.GetFieldData().GetAbstractArray('SPACE').GetValue(0), 'RAS')

    def test_apply_affine_empty_and_tensor_delegation(self):
        tx = vtk.vtkTransform()
        tx.Translate(2.0, -3.0, 4.0)

        # Empty polydata with 0 points
        empty_with_pts = vtk.vtkPolyData()
        empty_with_pts.SetPoints(vtk.vtkPoints())
        empty_with_pts.SetLines(vtk.vtkCellArray())
        out_empty = wma.transform.apply_affine_to_polydata(empty_with_pts, tx)
        self.assertEqual(out_empty.GetNumberOfPoints(), 0)
        self.assertEqual(out_empty.GetNumberOfLines(), 0)

        # Empty polydata with no vtkPoints object
        empty_no_pts = vtk.vtkPolyData()
        out_empty2 = wma.transform.apply_affine_to_polydata(empty_no_pts, tx)
        self.assertEqual(out_empty2.GetNumberOfPoints(), 0)

        # Delegation when 9-component tensors exist
        tensor_pd = tensor_fixture()
        expected = _vtk_transform_polydata(tensor_pd, tx)
        with patch.object(vtk, 'vtkTransformPolyDataFilter',
                          wraps=vtk.vtkTransformPolyDataFilter) as filter_cls:
            actual = wma.transform.apply_affine_to_polydata(tensor_pd, tx)
        self.assertGreaterEqual(filter_cls.call_count, 1)
        np.testing.assert_array_equal(
            vtk_to_numpy(actual.GetPoints().GetData()),
            vtk_to_numpy(expected.GetPoints().GetData()))

        # points_only=True skips vtkTransformPolyDataFilter on 9-comp tensors without vectors/normals
        with patch.object(vtk, 'vtkTransformPolyDataFilter',
                          wraps=vtk.vtkTransformPolyDataFilter) as filter_cls_fast:
            fast_actual = wma.transform.apply_affine_to_polydata(tensor_pd, tx, points_only=True)
        self.assertEqual(filter_cls_fast.call_count, 0)
        np.testing.assert_allclose(
            vtk_to_numpy(fast_actual.GetPoints().GetData()),
            vtk_to_numpy(expected.GetPoints().GetData()),
            atol=1e-12,
        )

    def test_read_itk_affine_matrix_ras_against_io_and_centered_fixture(self):
        tx = vtk.vtkTransform()
        tx.Translate(12.5, -7.25, 3.75)
        tx.RotateX(11.0)
        tx.RotateY(-19.0)
        tx.RotateZ(27.0)
        tx.Scale(1.03, 0.98, 1.01)

        coords = [np.array([[10.0, -5.0, 2.0], [20.0, 15.0, -8.0]], dtype=np.float64)]
        pd = _build_polydata(coords, point_dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fnames = wma.io.write_transforms_to_itk_format([tx], str(root), ['subj'])
            tfm_path = Path(fnames[0])

            mat_fwd = wma.transform.read_itk_affine_matrix_ras(str(tfm_path), inverse=False)
            mat_inv = wma.transform.read_itk_affine_matrix_ras(str(tfm_path), inverse=True)
            self.assertIsNotNone(mat_fwd)
            self.assertIsNotNone(mat_inv)

            expected_fwd = np.array([[tx.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
            tx_inv = tx.GetLinearInverse()
            expected_inv = np.array([[tx_inv.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
            np.testing.assert_allclose(mat_fwd, expected_fwd, atol=1e-12, rtol=1e-13)
            np.testing.assert_allclose(mat_inv, expected_inv, atol=1e-12, rtol=1e-13)

            fwd_pd = wma.transform.apply_affine_to_polydata(pd, mat_fwd)
            vtk_fwd_pd = _vtk_transform_polydata(pd, tx)
            np.testing.assert_allclose(
                vtk_to_numpy(fwd_pd.GetPoints().GetData()),
                vtk_to_numpy(vtk_fwd_pd.GetPoints().GetData()),
                atol=1e-12, rtol=1e-13)

            inv_pd = wma.transform.apply_affine_to_polydata(fwd_pd, mat_inv)
            np.testing.assert_allclose(
                vtk_to_numpy(inv_pd.GetPoints().GetData()),
                vtk_to_numpy(pd.GetPoints().GetData()),
                atol=1e-12, rtol=1e-13)

            # Independently constructed ITK .tfm fixture with non-zero FixedParameters center
            A = np.array([[0.9, -0.2, 0.1],
                          [0.25, 1.05, -0.15],
                          [-0.05, 0.12, 0.98]], dtype=np.float64)
            t = np.array([-4.0, 7.5, 2.25], dtype=np.float64)
            c = np.array([10.0, -20.0, 5.0], dtype=np.float64)
            centered_tfm = root / 'centered.tfm'
            centered_tfm.write_text(
                '#Insight Transform File V1.0\n'
                '# Transform 0\n'
                'Transform: MatrixOffsetTransformBase_double_3_3\n'
                'Parameters: ' + ' '.join(repr(float(x)) for x in list(A.ravel()) + list(t)) + '\n'
                'FixedParameters: ' + ' '.join(repr(float(x)) for x in c) + '\n'
            )

            m_inv = wma.transform.read_itk_affine_matrix_ras(str(centered_tfm), inverse=True)
            m_fwd = wma.transform.read_itk_affine_matrix_ras(str(centered_tfm), inverse=False)
            self.assertIsNotNone(m_inv)
            self.assertIsNotNone(m_fwd)

            # Verify exact L(p_lps) = A(p_lps - c) + c + t in RAS
            p_ras = np.array([14.2, -9.5, 22.1], dtype=np.float64)
            C3 = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
            p_lps = C3 * p_ras
            q_lps = A @ (p_lps - c) + c + t
            expected_q_ras = C3 * q_lps

            actual_q_ras = (m_inv @ np.append(p_ras, 1.0))[:3]
            np.testing.assert_allclose(actual_q_ras, expected_q_ras, atol=1e-12, rtol=1e-13)
            recovered_p_ras = (m_fwd @ np.append(actual_q_ras, 1.0))[:3]
            np.testing.assert_allclose(recovered_p_ras, p_ras, atol=1e-12, rtol=1e-13)

            # BSpline .tfm and HDF5 binary files return None
            bspline_tfm = root / 'bspline.tfm'
            bspline_tfm.write_text(
                '#Insight Transform File V1.0\n'
                '# Transform 0\n'
                'Transform: BSplineTransform_double_3_3\n'
                'Parameters: 0 0 0\n'
                'FixedParameters: 4 4 4 -100 -100 -100 50 50 50 1 0 0 0 1 0 0 0 1\n'
            )
            self.assertIsNone(wma.transform.read_itk_affine_matrix_ras(str(bspline_tfm)))

            h5_file = root / 'transform.h5'
            h5_file.write_bytes(b'\x89HDF\r\n\x1a\n\x00\x00\xff')
            self.assertIsNone(wma.transform.read_itk_affine_matrix_ras(str(h5_file)))

            # Singular linear matrix raises explicit ValueError context message
            singular_tfm = root / 'singular.tfm'
            singular_tfm.write_text(
                '#Insight Transform File V1.0\n'
                '# Transform 0\n'
                'Transform: AffineTransform_double_3_3\n'
                'Parameters: 0 0 0 0 0 0 0 0 0 0 0 0\n'
                'FixedParameters: 0 0 0\n'
            )
            with self.assertRaisesRegex(ValueError, 'Singular linear transform matrix'):
                wma.transform.read_itk_affine_matrix_ras(str(singular_tfm), inverse=False)

    def test_slicer_transform_problem_flags_composite_fixed_parameters(self):
        affine = ('Transform: AffineTransform_double_3_3\n'
                  'Parameters: 1 0 0 0 1 0 0 0 1 2 -3 4\nFixedParameters: 0 0 0\n')
        head = '#Insight Transform File V1.0\n#Transform 0\nTransform: CompositeTransform_double_3_3\n'
        cases = {
            # The form 3D Slicer 5.10.0 writes: no lines in the composite block.
            'slicer_form.tfm': (head + '#Transform 1\n' + affine, False),
            'parameters_only.tfm': (head + 'Parameters: \n#Transform 1\n' + affine, False),
            'fixed_only.tfm': (head + 'FixedParameters: \n#Transform 1\n' + affine, True),
            'both.tfm': (head + 'Parameters:\nFixedParameters:\n#Transform 1\n' + affine, True),
            'affine.tfm': ('#Insight Transform File V1.0\n#Transform 0\n' + affine, False),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, (text, flagged) in cases.items():
                (root / name).write_text(text)
                problem = wma.transform.slicer_transform_problem(str(root / name))
                self.assertEqual(problem is not None, flagged, name)
                # Pure-Python hardening reads every one of these forms.
                self.assertIsInstance(
                    wma.transform.read_itk_transform_ras(str(root / name)), np.ndarray, name)
            self.assertIn('FixedParameters line', wma.transform.slicer_transform_problem(str(root / 'both.tfm')))
            (root / 'x.h5').write_bytes(b'\x89HDF\r\n\x1a\n\x00\x00')
            self.assertIsNone(wma.transform.slicer_transform_problem(str(root / 'x.h5')))
            self.assertIsNone(wma.transform.slicer_transform_problem(str(root / 'missing.tfm')))


def _random_spd(rng, n):
    """n symmetric positive-definite tensors with distinct eigenvalues."""
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    values = np.sort(rng.uniform(0.1, 2.0, size=(n, 3)), axis=1) + np.array([0.0, 0.5, 1.0])
    return np.einsum('nij,nj,nkj->nik', q, values, q)


def _reference_ppd(tensor, jac):
    """PPD in the Gram-Schmidt form of Alexander et al. 2001, one tensor at a time."""
    values, vectors = np.linalg.eigh(tensor)
    e1 = jac @ vectors[:, 2]
    e1 /= np.linalg.norm(e1)
    e2 = jac @ vectors[:, 1]
    e2 -= (e2 @ e1) * e1
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return values[2] * np.outer(e1, e1) + values[1] * np.outer(e2, e2) + values[0] * np.outer(e3, e3)


def _tensor_polydata(points, tensors, name='tensor1', active=True, cell_tensors=None):
    pd = _build_polydata([np.asarray(points, dtype=np.float64)])
    arr = numpy_to_vtk(np.ascontiguousarray(np.asarray(tensors).reshape(-1, 9)), deep=True)
    arr.SetName(name)
    pd.GetPointData().AddArray(arr)
    if active:
        pd.GetPointData().SetActiveTensors(name)
    if cell_tensors is not None:
        carr = numpy_to_vtk(np.ascontiguousarray(np.asarray(cell_tensors).reshape(-1, 9)), deep=True)
        carr.SetName('cell_tensor')
        pd.GetCellData().AddArray(carr)
    return pd


def _bspline_tfm(path, seed=77):
    rng = np.random.default_rng(seed)
    coeffs = rng.uniform(-1.5, 1.5, size=(64, 3))
    Path(path).write_text(
        '#Insight Transform File V1.0\n# Transform 0\nTransform: BSplineTransform_double_3_3\n'
        'Parameters: ' + ' '.join(f'{v:.15g}' for v in coeffs.T.ravel()) + '\n'
        'FixedParameters: 4 4 4 -90 -90 -90 60 60 60 1 0 0 0 1 0 0 0 1\n', encoding='utf-8')
    return str(path)


class ReorientTensorTests(unittest.TestCase):
    def _reorient(self, pd, tx):
        hardened = wma.transform.apply_transform_to_polydata(pd, tx)
        names = wma.transform.reorient_tensor_data(pd, hardened, tx)
        return hardened, names

    def test_rigid_transform_rotates_tensors_exactly(self):
        rng = np.random.default_rng(1)
        tensors = _random_spd(rng, 40)
        tensors[3] = 0.0  # a zero tensor stays zero
        pd = _tensor_polydata(rng.uniform(-50, 50, size=(40, 3)), tensors)
        tx = vtk.vtkTransform()
        tx.Translate(5.0, -7.0, 2.0)
        tx.RotateWXYZ(37.0, 0.3, -0.5, 0.8)
        R = np.array([[tx.GetMatrix().GetElement(i, j) for j in range(3)] for i in range(3)])
        hardened, names = self._reorient(pd, tx)
        self.assertEqual(names, ['tensor1'])
        out = vtk_to_numpy(hardened.GetPointData().GetTensors()).reshape(-1, 3, 3)
        np.testing.assert_allclose(out, R @ tensors @ R.T, atol=1e-12)
        self.assertEqual(hardened.GetPointData().GetTensors().GetName(), 'tensor1')
        # The source is unchanged.
        np.testing.assert_array_equal(
            vtk_to_numpy(pd.GetPointData().GetTensors()).reshape(-1, 3, 3), tensors)

    def test_shear_keeps_eigenvalues_and_follows_the_principal_direction(self):
        rng = np.random.default_rng(2)
        tensors = _random_spd(rng, 30).astype(np.float32)
        pd = _tensor_polydata(rng.uniform(-50, 50, size=(30, 3)), tensors)
        A = np.eye(4)
        A[:3, :3] = [[1.0, 0.6, 0.0], [0.0, 1.2, 0.3], [0.1, 0.0, 0.9]]
        A[:3, 3] = [1.0, 2.0, 3.0]
        hardened, _ = self._reorient(pd, A)
        arr = hardened.GetPointData().GetTensors()
        self.assertEqual(arr.GetDataType(), vtk.VTK_FLOAT)
        out = vtk_to_numpy(arr).reshape(-1, 3, 3).astype(np.float64)
        src = tensors.astype(np.float64)
        np.testing.assert_allclose(np.linalg.eigvalsh(out), np.linalg.eigvalsh(src), rtol=1e-5)
        e1_src = np.linalg.eigh(src)[1][:, :, 2]
        e1_out = np.linalg.eigh(out)[1][:, :, 2]
        expected = (A[:3, :3] @ e1_src.T).T
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(np.abs(np.sum(e1_out * expected, axis=1)), 1.0, atol=1e-5)
        for k in range(len(src)):
            np.testing.assert_allclose(out[k], _reference_ppd(src[k], A[:3, :3]), atol=1e-5)

    def test_bspline_matches_per_point_ppd_and_round_trips(self):
        rng = np.random.default_rng(3)
        n = 60
        points = rng.uniform(-40, 40, size=(n, 3))
        tensors = _random_spd(rng, n)
        pd = _tensor_polydata(points, tensors, active=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            tfm = _bspline_tfm(Path(tmpdir) / 'bs.tfm')
            tx_inv = wma.transform.read_itk_transform_ras(tfm, inverse=True)
            tx_fwd = wma.transform.read_itk_transform_ras(tfm, inverse=False)
        hardened, names = self._reorient(pd, tx_inv)
        self.assertEqual(names, ['tensor1'])
        out = vtk_to_numpy(hardened.GetPointData().GetArray('tensor1')).reshape(-1, 3, 3)
        tx_inv.Update()
        for k in range(n):
            mapped, jac = [0.0] * 3, [[0.0] * 3 for _ in range(3)]
            tx_inv.InternalTransformDerivative(points[k].tolist(), mapped, jac)
            jac = np.array(jac)
            self.assertGreater(np.abs(jac - np.eye(3)).max(), 1e-3)  # really nonlinear
            np.testing.assert_allclose(out[k], _reference_ppd(tensors[k], jac), atol=1e-10)
        back, _ = self._reorient(hardened, tx_fwd)
        np.testing.assert_allclose(vtk_to_numpy(back.GetPointData().GetArray('tensor1')).reshape(-1, 3, 3),
                                   tensors, atol=1e-6)

    def test_bspline_chunks_give_the_same_result(self):
        rng = np.random.default_rng(4)
        points = rng.uniform(-40, 40, size=(25, 3))
        pd = _tensor_polydata(points, _random_spd(rng, 25))
        with tempfile.TemporaryDirectory() as tmpdir:
            tx = wma.transform.read_itk_transform_ras(_bspline_tfm(Path(tmpdir) / 'bs.tfm'), inverse=True)
        whole, _ = self._reorient(pd, tx)
        with patch.object(wma.transform, '_REORIENT_CHUNK', 7):
            chunked, _ = self._reorient(pd, tx)
        np.testing.assert_array_equal(vtk_to_numpy(whole.GetPointData().GetTensors()),
                                      vtk_to_numpy(chunked.GetPointData().GetTensors()))

    def test_cell_data_is_rotated_by_a_linear_transform_and_refused_by_a_nonlinear_one(self):
        rng = np.random.default_rng(5)
        cell = _random_spd(rng, 1)
        pd = _tensor_polydata(rng.uniform(-40, 40, size=(4, 3)), _random_spd(rng, 4), cell_tensors=cell)
        tx = vtk.vtkTransform()
        tx.RotateX(25.0)
        R = np.array([[tx.GetMatrix().GetElement(i, j) for j in range(3)] for i in range(3)])
        hardened, names = self._reorient(pd, tx)
        self.assertEqual(names, ['tensor1', 'cell_tensor'])
        np.testing.assert_allclose(
            vtk_to_numpy(hardened.GetCellData().GetArray('cell_tensor')).reshape(3, 3),
            R @ cell[0] @ R.T, atol=1e-12)
        with tempfile.TemporaryDirectory() as tmpdir:
            bs = wma.transform.read_itk_transform_ras(_bspline_tfm(Path(tmpdir) / 'bs.tfm'), inverse=True)
        hardened = wma.transform.apply_transform_to_polydata(pd, bs)
        before = vtk_to_numpy(hardened.GetPointData().GetTensors()).copy()
        with self.assertRaisesRegex(ValueError, 'cell-data tensor arrays \\(cell_tensor\\)'):
            wma.transform.reorient_tensor_data(pd, hardened, bs)
        np.testing.assert_array_equal(vtk_to_numpy(hardened.GetPointData().GetTensors()), before)

    def test_refuses_asymmetric_non_finite_and_singular_cases(self):
        rng = np.random.default_rng(6)
        points = rng.uniform(-40, 40, size=(5, 3))
        good = _random_spd(rng, 5)
        asym = good.copy()
        asym[2, 0, 1] += 0.5
        nan = good.copy()
        nan[1, 1, 1] = np.nan
        tx = vtk.vtkTransform()
        tx.RotateZ(10.0)
        for tensors, pattern in ((asym, 'not symmetric at 1 tuple'), (nan, 'NaN or Inf')):
            pd = _tensor_polydata(points, tensors)
            with self.assertRaisesRegex(ValueError, pattern):
                self._reorient(pd, tx)
        flat = np.diag([1.0, 1.0, 0.0, 1.0])
        with self.assertRaisesRegex(ValueError, 'singular or non-finite Jacobian at 5 point'):
            self._reorient(_tensor_polydata(points, good), flat)
        # A reflection has one sign of det(J) everywhere, so it is not a fold.
        mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
        hardened, _ = self._reorient(_tensor_polydata(points, good), mirror)
        M = mirror[:3, :3]
        np.testing.assert_allclose(vtk_to_numpy(hardened.GetPointData().GetTensors()).reshape(-1, 3, 3),
                                   M @ good @ M.T, atol=1e-12)

    def test_a_folding_transform_is_refused(self):
        rng = np.random.default_rng(8)
        pd = _tensor_polydata(rng.uniform(-40, 40, size=(4, 3)), _random_spd(rng, 4))
        with tempfile.TemporaryDirectory() as tmpdir:
            bs = wma.transform.read_itk_transform_ras(_bspline_tfm(Path(tmpdir) / 'bs.tfm'), inverse=True)
        jacobians = np.stack([np.eye(3), np.diag([-1.0, 1.0, 1.0]), np.eye(3), np.eye(3)])
        with patch.object(wma.transform, '_point_jacobians', return_value=jacobians):
            with self.assertRaisesRegex(ValueError, 'folds space'):
                self._reorient(pd, bs)

    def test_unnamed_nine_component_array_is_refused(self):
        rng = np.random.default_rng(7)
        pd = _tensor_polydata(rng.uniform(-40, 40, size=(3, 3)), _random_spd(rng, 3), active=False)
        unnamed = numpy_to_vtk(np.zeros((3, 9)), deep=True)
        pd.GetPointData().AddArray(unnamed)
        with self.assertRaisesRegex(ValueError, 'unnamed 9-component point-data array'):
            self._reorient(pd, np.eye(4))

    def test_six_component_tensors_are_refused(self):
        pd = _build_polydata([np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])])
        six = numpy_to_vtk(np.ones((2, 6)), deep=True)
        six.SetName('t6')
        pd.GetPointData().SetTensors(six)
        with self.assertRaisesRegex(ValueError, 'tensor array t6 has 6 components'):
            self._reorient(pd, np.eye(4))


class DirectSamplingTests(unittest.TestCase):
    def _non_integer_float64_polydata(self):
        # Include short (< 3mm), medium eligible (3..7mm), and long (> 7mm) fibers
        # with non-integer float64 coordinates (10.123456789) to test float32 rounding.
        fibers = []
        for idx, count in enumerate((8, 7, 6, 5, 4, 3, 2, 9)):
            pts = np.zeros((count, 3), dtype=np.float64)
            for p in range(count):
                pts[p] = (10.123456789 + idx * 5.987654321,
                          float(p) + 0.111111111,
                          -3.333333333 + idx * 0.777777777)
            fibers.append(pts)
        return _build_polydata(fibers, point_dtype=np.float64)

    def test_sample_preprocessed_fiber_array_matches_polydata_bit_for_bit(self):
        for dtype in (np.float64, np.float32):
            raw = self._non_integer_float64_polydata()
            if dtype == np.float32:
                pts = numpy_to_vtk(vtk_to_numpy(raw.GetPoints().GetData()).astype(np.float32), deep=True)
                raw.GetPoints().SetData(pts)
            for sample_count in (2, 4, 10):
                with self.subTest(dtype=dtype.__name__, sample_count=sample_count):
                    reg = wma.congeal_to_atlas.SubjectToAtlasRegistration()
                    reg.fiber_length = 3.0
                    reg.fiber_length_max = 7.0
                    reg.points_per_fiber = 15

                    np.random.seed(99)
                    expected_pd = reg._sample_preprocessed_polydata(raw, 'subject', sample_count, 2026)
                    expected_state = np.random.get_state()
                    fa = wma.fibers.FiberArray()
                    fa.convert_from_polydata(expected_pd, reg.points_per_fiber)
                    expected = np.array([fa.fiber_array_r, fa.fiber_array_a, fa.fiber_array_s])

                    np.random.seed(99)
                    actual = reg._sample_preprocessed_fiber_array(raw, 'subject', sample_count, 2026)
                    actual_state = np.random.get_state()

                    self.assertEqual(actual.dtype, np.float64)
                    self.assertEqual(actual.shape, expected.shape)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(actual_state[1], expected_state[1])
                    self.assertEqual(actual_state[2:], expected_state[2:])

    def test_sample_preprocessed_fiber_array_fallback_and_empty(self):
        raw = self._non_integer_float64_polydata()
        reg = wma.congeal_to_atlas.SubjectToAtlasRegistration()
        reg.fiber_length = 3.0
        reg.fiber_length_max = 7.0
        reg.points_per_fiber = 15

        expected_pd = reg._sample_preprocessed_polydata(raw, 'atlas', 4, 555)
        fa = wma.fibers.FiberArray()
        fa.convert_from_polydata(expected_pd, reg.points_per_fiber)
        expected = np.array([fa.fiber_array_r, fa.fiber_array_a, fa.fiber_array_s])

        # Force geometry=None in cache to exercise fallback
        cached = reg._preprocessed['atlas']
        reg._preprocessed['atlas'] = (cached[0], cached[1], None)
        actual = reg._sample_preprocessed_fiber_array(raw, 'atlas', 4, 555)
        np.testing.assert_array_equal(actual, expected)

        # Empty polydata
        empty = vtk.vtkPolyData()
        out_empty = reg._sample_preprocessed_fiber_array(empty, 'empty', 4, 555)
        self.assertEqual(out_empty.shape, (3, 0, reg.points_per_fiber))
        self.assertEqual(out_empty.dtype, np.float64)

    def test_read_itk_transform_ras_bspline_composite_and_apply(self):
        rng = np.random.default_rng(77)
        nx, ny, nz = 4, 4, 4
        n_grid = nx * ny * nz
        coeffs_lps = rng.uniform(-1.5, 1.5, size=(n_grid, 3)).astype(np.float64)

        image = vtk.vtkImageData()
        image.SetDimensions(nx, ny, nz)
        image.SetOrigin(-90.0, -90.0, -90.0)
        image.SetSpacing(60.0, 60.0, 60.0)
        scalars = numpy_to_vtk(np.ascontiguousarray(coeffs_lps), deep=True)
        image.GetPointData().SetScalars(scalars)
        ref_bspline = vtk.vtkBSplineTransform()
        ref_bspline.SetBorderModeToZero()
        ref_bspline.SetCoefficientData(image)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bs_path = root / 'bspline.tfm'
            params_flat = np.concatenate([coeffs_lps[:, 0], coeffs_lps[:, 1], coeffs_lps[:, 2]])
            bs_path.write_text(
                '#Insight Transform File V1.0\n'
                '# Transform 0\n'
                'Transform: BSplineTransform_double_3_3\n'
                'Parameters: ' + ' '.join(f'{v:.15g}' for v in params_flat) + '\n'
                'FixedParameters: 4 4 4 -90 -90 -90 60 60 60 1 0 0 0 1 0 0 0 1\n',
                encoding='utf-8',
            )

            tx_inv = wma.transform.read_itk_transform_ras(str(bs_path), inverse=True)
            tx_fwd = wma.transform.read_itk_transform_ras(str(bs_path), inverse=False)
            self.assertIsInstance(tx_inv, vtk.vtkAbstractTransform)
            self.assertIsInstance(tx_fwd, vtk.vtkAbstractTransform)

            pd = _build_polydata(
                [np.array([[-15.0, 12.0, 5.0], [10.0, -20.0, 18.0]], dtype=np.float64)],
                point_dtype=np.float64,
            )
            out_inv = wma.transform.apply_transform_to_polydata(pd, tx_inv)
            pts_inv = vtk_to_numpy(out_inv.GetPoints().GetData())
            # Expected inverse (resampling) in RAS: C * B(C * p_ras)
            for idx, p_ras in enumerate((np.array([-15.0, 12.0, 5.0]), np.array([10.0, -20.0, 18.0]))):
                p_lps = np.array([-p_ras[0], -p_ras[1], p_ras[2]])
                q_lps = np.array(ref_bspline.TransformPoint(p_lps))
                np.testing.assert_allclose(pts_inv[idx], np.array([-q_lps[0], -q_lps[1], q_lps[2]]), atol=1e-12)

            # Forward then inverse roundtrips back to original coordinates
            out_roundtrip = wma.transform.apply_transform_to_polydata(out_inv, tx_fwd)
            np.testing.assert_allclose(
                vtk_to_numpy(out_roundtrip.GetPoints().GetData()),
                vtk_to_numpy(pd.GetPoints().GetData()),
                atol=1e-6,
            )

            # CompositeTransform: Linear T1 followed by BSpline T2 -> p -> T1(T2(p))
            comp_path = root / 'composite.tfm'
            comp_path.write_text(
                '#Insight Transform File V1.0\n'
                '# Transform 0\n'
                'Transform: CompositeTransform_double_3_3\n'
                'Parameters:\n'
                'FixedParameters:\n'
                '# Transform 1\n'
                'Transform: AffineTransform_double_3_3\n'
                'Parameters: 1 0 0 0 1 0 0 0 1 2 -3 4\n'
                'FixedParameters: 0 0 0\n'
                '# Transform 2\n'
                'Transform: BSplineTransform_double_3_3\n'
                'Parameters: ' + ' '.join(f'{v:.15g}' for v in params_flat) + '\n'
                'FixedParameters: 4 4 4 -90 -90 -90 60 60 60 1 0 0 0 1 0 0 0 1\n',
                encoding='utf-8',
            )
            comp_inv = wma.transform.read_itk_transform_ras(str(comp_path), inverse=True)
            comp_fwd = wma.transform.read_itk_transform_ras(str(comp_path), inverse=False)
            out_comp = wma.transform.apply_transform_to_polydata(pd, comp_inv)
            pts_comp = vtk_to_numpy(out_comp.GetPoints().GetData())
            # In LPS: T_1 adds (2, -3, 4) after T_2; in RAS that shifts by (-2, +3, +4)
            np.testing.assert_allclose(pts_comp, pts_inv + np.array([-2.0, 3.0, 4.0]), atol=1e-12)
            out_comp_rt = wma.transform.apply_transform_to_polydata(out_comp, comp_fwd)
            np.testing.assert_allclose(
                vtk_to_numpy(out_comp_rt.GetPoints().GetData()),
                vtk_to_numpy(pd.GetPoints().GetData()),
                atol=1e-5,
            )

            # All-affine composite folds into a single (4, 4) ndarray matching compose_ras_transforms
            comp_lin = root / 'composite_lin.tfm'
            comp_lin.write_text(
                '#Insight Transform File V1.0\n'
                'Transform: CompositeTransform_double_3_3\n'
                'Parameters:\nFixedParameters:\n'
                'Transform: AffineTransform_double_3_3\n'
                'Parameters: 1 0 0 0 1 0 0 0 1 2 -3 4\n'
                'FixedParameters: 0 0 0\n'
                'Transform: AffineTransform_double_3_3\n'
                'Parameters: 2 0 0 0 2 0 0 0 2 0 0 0\n'
                'FixedParameters: 0 0 0\n',
                encoding='utf-8',
            )
            lin_mat = wma.transform.read_itk_transform_ras(str(comp_lin), inverse=True)
            self.assertIsInstance(lin_mat, np.ndarray)
            expected_lin = wma.transform.compose_ras_transforms([
                np.diag([2.0, 2.0, 2.0, 1.0]),
                np.array([[1, 0, 0, -2], [0, 1, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]], dtype=np.float64),
            ])
            np.testing.assert_allclose(lin_mat, expected_lin, atol=1e-12)

            # Malformed parameter count or non-identity direction cosines returns None cleanly
            bad_bs = root / 'bad_bspline.tfm'
            bad_bs.write_text(
                '#Insight Transform File V1.0\n'
                'Transform: BSplineTransform_double_3_3\n'
                'Parameters: 0 0 0\n'
                'FixedParameters: 4 4 4 -90 -90 -90 60 60 60 1 0 0 0 1 0 0 0 1\n',
                encoding='utf-8',
            )
            self.assertIsNone(wma.transform.read_itk_transform_ras(str(bad_bs), inverse=True))

    def test_ppd_cofactor_and_near_singular_and_h5_fallback(self):
        rng = np.random.default_rng(42)
        # Positive and negative determinant well-conditioned Jacobians
        for sign in (1.0, -1.0):
            M = rng.normal(size=(5, 3, 3)) + 2.0 * np.eye(3)
            M[:, :, 0] *= sign
            A = rng.normal(size=(5, 3, 3))
            tensors = np.einsum('nij,nkj->nik', A, A) + 0.1 * np.eye(3)
            actual = wma.transform._ppd_reorient(tensors, M)
            values, vectors = np.linalg.eigh(tensors)
            e1 = np.einsum('nij,nj->ni', M, vectors[:, :, 2])
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e3 = np.linalg.solve(np.swapaxes(M, 1, 2), vectors[:, :, 0][..., None])[..., 0]
            e3 -= np.sum(e3 * e1, axis=1, keepdims=True) * e1
            e3 /= np.linalg.norm(e3, axis=1, keepdims=True)
            e2 = np.cross(e3, e1)
            expected = sum(values[:, k, None, None] * vec[:, :, None] * vec[:, None, :]
                           for k, vec in ((2, e1), (1, e2), (0, e3)))
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

        # Near-singular Jacobian must raise ValueError (not LinAlgError or NaNs)
        src = _build_polydata([np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])])
        tarr = numpy_to_vtk(np.tile(np.eye(3, dtype=np.float64).ravel(), (2, 1)), deep=True)
        tarr.SetName('tensors')
        src.GetPointData().SetTensors(tarr)
        dst = _build_polydata([np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])])
        near_sing = np.diag([1.0, 1.0, 1e-16, 1.0])
        near_sing[3, 3] = 1.0
        with self.assertRaises(ValueError):
            wma.transform.reorient_tensor_data(src, dst, near_sing)

        # Missing points under nonlinear transform must raise ValueError
        no_pts_src = vtk.vtkPolyData()
        no_pts_src.GetPointData().SetTensors(tarr)
        with self.assertRaises(ValueError):
            wma.transform.reorient_tensor_data(no_pts_src, vtk.vtkPolyData(), vtk.vtkGeneralTransform())

        # Closed-form 3x3 PPD + similarity R T R^T fast path across spectral edge cases
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        edge_tensors = np.stack([
            np.zeros((3, 3)),
            2.5 * np.eye(3),
            q_rot @ np.diag([1.0, 1.0, 4.0]) @ q_rot.T,
            q_rot @ np.diag([1.0, 4.0, 4.0]) @ q_rot.T,
            q_rot @ np.diag([1.0, 1.0 + 1e-7, 4.0]) @ q_rot.T,
            q_rot @ np.diag([0.5, 1.8, 3.7]) @ q_rot.T,
        ])
        sim_M = 2.3 * q_rot  # uniform scale * orthogonal: M^T M = alpha I
        sim_actual = wma.transform._ppd_reorient(edge_tensors, sim_M)
        np.testing.assert_allclose(sim_actual, q_rot @ edge_tensors @ q_rot.T, atol=1e-12)

        shear_J = np.stack([np.eye(3) + 0.15 * rng.normal(size=(3, 3)) for _ in range(len(edge_tensors))])
        shear_actual = wma.transform._ppd_reorient(edge_tensors, shear_J)
        for idx in range(len(edge_tensors)):
            np.testing.assert_allclose(
                shear_actual[idx], _reference_ppd(edge_tensors[idx], shear_J[idx]), atol=1e-11)

        # Analytic chain extractor handles composite linear+forward BSpline and skips inverted BSpline
        with tempfile.TemporaryDirectory() as tmp_chain:
            comp_tfm = Path(tmp_chain) / 'comp_bs.tfm'
            coeffs = rng.uniform(-1.5, 1.5, size=(64, 3))
            comp_tfm.write_text(
                '#Insight Transform File V1.0\n'
                '#Transform 0\nTransform: CompositeTransform_double_3_3\n'
                '#Transform 1\nTransform: AffineTransform_double_3_3\n'
                'Parameters: 0.96 -0.08 0.03 0.08 1.01 -0.02 -0.03 0.02 0.99 2.0 -1.5 3.0\n'
                'FixedParameters: 1.0 -1.0 2.0\n'
                '#Transform 2\nTransform: BSplineTransform_double_3_3\n'
                'Parameters: ' + ' '.join(f'{v:.15g}' for v in coeffs.T.ravel()) + '\n'
                'FixedParameters: 4 4 4 -90 -90 -90 60 60 60 1 0 0 0 1 0 0 0 1\n',
                encoding='utf-8',
            )
            tx_inv = wma.transform.read_itk_transform_ras(str(comp_tfm), inverse=True)
            tx_fwd = wma.transform.read_itk_transform_ras(str(comp_tfm), inverse=False)
            chain = wma.transform._extract_analytic_chain(tx_inv)
            self.assertIsNotNone(chain)
            self.assertIsNone(wma.transform._extract_analytic_chain(tx_fwd))

            from whitematteranalysis.gpu import harden as gpu_harden
            if gpu_harden.torch is not None:
                probe_pts = rng.uniform(-140, 140, size=(48, 3))
                pts_t, jac_t = gpu_harden.eval_analytic_chain_torch(
                    probe_pts, chain, need_jacobian=True, device='cpu')
                tx_inv.Update()
                for idx in range(len(probe_pts)):
                    mp, jc = [0.0] * 3, [[0.0] * 3 for _ in range(3)]
                    tx_inv.InternalTransformDerivative(probe_pts[idx].tolist(), mp, jc)
                    np.testing.assert_allclose(pts_t[idx], mp, atol=1e-12)
                    np.testing.assert_allclose(jac_t[idx], jc, atol=1e-12)
                ppd_t = gpu_harden.ppd_reorient_torch(edge_tensors, shear_J, device='cpu')
                np.testing.assert_allclose(ppd_t, shear_actual, atol=1e-12)

        # HDF5 transform stored with non-.h5 extension (.tfm) returns transform object, not list
        try:
            import h5py
        except ImportError:
            return
        with tempfile.TemporaryDirectory() as tmp:
            h5_as_tfm = Path(tmp) / 'composite.tfm'
            with h5py.File(str(h5_as_tfm), 'w') as hf:
                grp = hf.create_group('TransformGroup')
                g0 = grp.create_group('0')
                g0.create_dataset('TransformType', data=np.bytes_(b'AffineTransform_double_3_3'))
                g0.create_dataset('TransformParameters', data=np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 2, -3, 4], dtype=np.float64))
                g0.create_dataset('TransformFixedParameters', data=np.array([0, 0, 0], dtype=np.float64))
            res = wma.transform.read_itk_transform_ras(str(h5_as_tfm), inverse=True)
            self.assertIsInstance(res, np.ndarray)
            expected = np.array([[1, 0, 0, -2], [0, 1, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]], dtype=np.float64)
            np.testing.assert_allclose(res, expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
