# -*- coding: utf-8 -*-
"""Vectorized affine transforms and ITK transform parsing for tractography."""

from pathlib import Path
import numpy
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


def has_tensor_arrays(polydata):
    """Return True if polydata contains tensor, vector, normal, or 9-component arrays."""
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


def tensor_data_arrays(polydata):
    """Names of the tensor arrays in polydata: active tensors and other
    9-component arrays, in point and cell data. Pure-Python hardening rotates them
    (``reorient_tensor_data``); 3D Slicer hardening keeps them as they are."""
    names = []
    if polydata is None:
        return names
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


def has_tensor_data(polydata):
    """Return True if polydata has tensor arrays (see ``tensor_data_arrays``)."""
    return bool(tensor_data_arrays(polydata))


TENSOR_DATA_MESSAGE = ('{path} has tensor data ({names}). ' + '3D Slicer hardening moves the points but keeps tensor values as they are (measured with Slicer 5.10 and SlicerDMRI), so the hardened file would have wrong tensors. Pure-Python hardening rotates them (--pure-python, or auto when it reads the transform); or pass --drop-tensors to leave them out of the outputs.')


def drop_tensor_data(polydata):
    """Remove the arrays ``tensor_data_arrays`` names, in place, and return their names."""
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


def tensor_data_error(path, polydata):
    """The error text for a file with tensor data that a harden run refuses."""
    return TENSOR_DATA_MESSAGE.format(path=path, names=', '.join(tensor_data_arrays(polydata)))


def has_vector_or_normal_arrays(polydata):
    """Return True if point or cell data has active vectors or active normals."""
    if polydata is None:
        return False
    return any(data is not None and (data.GetVectors() is not None or data.GetNormals() is not None)
               for data in (polydata.GetPointData(), polydata.GetCellData()))


TENSOR_SYMMETRY_TOLERANCE = 1e-4
_REORIENT_CHUNK = 65536
_PPD_SUBCHUNK = 16384


def _cross3(a, b):
    out = numpy.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _det3(jac):
    c0, c1, c2 = jac[:, :, 0], jac[:, :, 1], jac[:, :, 2]
    return (
        c0[:, 0] * (c1[:, 1] * c2[:, 2] - c1[:, 2] * c2[:, 1])
        + c0[:, 1] * (c1[:, 2] * c2[:, 0] - c1[:, 0] * c2[:, 2])
        + c0[:, 2] * (c1[:, 0] * c2[:, 1] - c1[:, 1] * c2[:, 0])
    )


def _extract_analytic_chain(transform):
    """Extract [('linear', M_4x4) | ('bspline', spec), ...] in point-application order, or None."""
    if not isinstance(transform, vtk.vtkAbstractTransform):
        return None
    transform.Update()
    steps = []

    def _collect(tx):
        tx.Update()
        if isinstance(tx, vtk.vtkLinearTransform):
            m = tx.GetMatrix()
            mat = numpy.array(
                [[m.GetElement(i, j) for j in range(4)] for i in range(4)],
                dtype=numpy.float64,
            )
            if (mat[3, 0] != 0.0 or mat[3, 1] != 0.0
                    or mat[3, 2] != 0.0 or mat[3, 3] != 1.0):
                return False
            if steps and steps[-1][0] == 'linear':
                steps[-1] = ('linear', mat @ steps[-1][1])
            else:
                steps.append(('linear', mat))
            return True
        if isinstance(tx, vtk.vtkBSplineTransform):
            if tx.GetInverseFlag() or tx.GetBorderMode() != vtk.VTK_BSPLINE_ZERO:
                return False
            coeff_img = (tx.GetCoefficientData() if hasattr(tx, 'GetCoefficientData')
                         else tx.GetCoefficients())
            if coeff_img is None:
                return False
            dims = tuple(int(d) for d in coeff_img.GetDimensions())
            if len(dims) != 3 or min(dims) < 4:
                return False
            scalars = coeff_img.GetPointData().GetScalars()
            if (scalars is None or scalars.GetNumberOfComponents() != 3
                    or scalars.GetNumberOfTuples() != dims[0] * dims[1] * dims[2]):
                return False
            origin = numpy.asarray(coeff_img.GetOrigin(), dtype=numpy.float64)
            spacing = numpy.asarray(coeff_img.GetSpacing(), dtype=numpy.float64)
            if numpy.any(spacing <= 0.0):
                return False
            scale = float(tx.GetDisplacementScale())
            coeffs = vtk_to_numpy(scalars)
            steps.append(('bspline', (dims, origin, spacing, scale, coeffs)))
            return True
        if isinstance(tx, vtk.vtkGeneralTransform):
            if tx.GetInverseFlag():
                return False
            n_cat = tx.GetNumberOfConcatenatedTransforms()
            if n_cat == 0:
                steps.append(('linear', numpy.eye(4, dtype=numpy.float64)))
                return True
            for idx in range(n_cat):
                if not _collect(tx.GetConcatenatedTransform(idx)):
                    return False
            return True
        return False

    if not _collect(transform):
        return None
    return steps or None


def _cuda_harden_module():
    try:
        from .gpu import harden as gpu_harden
    except Exception:
        return None, None
    dev = gpu_harden.cuda_harden_device()
    return (gpu_harden, dev) if dev is not None else (None, None)


def _tensor_arrays(data):
    """[(array, is_active)] for the active tensors and other 9-component arrays of data."""
    found = []
    if data is None:
        return found
    tensors = data.GetTensors()
    for idx in range(data.GetNumberOfArrays()):
        arr = data.GetAbstractArray(idx)
        if arr is not None and isinstance(arr, vtk.vtkDataArray) and (
                arr is tensors or arr.GetNumberOfComponents() == 9):
            found.append((arr, arr is tensors))
    if tensors is not None and not any(active for _, active in found):
        found.append((tensors, True))
    return found


def _point_jacobians(points, transform):
    """(n, 3, 3) Jacobians of a VTK transform at points (n, 3).

    Evaluates analytical cubic B-spline / composite chains in float64 on CUDA when
    GPU acceleration is active, else uses ``vtkTransformFilter`` in C++.
    """
    chunk = numpy.ascontiguousarray(points, dtype=numpy.float64)
    if len(chunk) == 0:
        return numpy.empty((0, 3, 3), dtype=numpy.float64)
    gpu_harden, cuda_dev = _cuda_harden_module()
    if gpu_harden is not None and len(chunk) >= 512:
        chain = _extract_analytic_chain(transform)
        if chain is not None:
            _, jac = gpu_harden.eval_analytic_chain_torch(
                chunk, chain, need_jacobian=True, device=cuda_dev)
            return jac

    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(chunk, deep=True))
    polydata.SetPoints(vtk_points)
    names = ('wma_jacobian_x', 'wma_jacobian_y', 'wma_jacobian_z')
    for axis, name in enumerate(names):
        basis = numpy.zeros_like(chunk)
        basis[:, axis] = 1.0
        arr = numpy_to_vtk(basis, deep=True)
        arr.SetName(name)
        polydata.GetPointData().AddArray(arr)
    mapper = vtk.vtkTransformFilter()
    mapper.SetInputData(polydata)
    mapper.SetTransform(transform)
    mapper.TransformAllInputVectorsOn()
    mapper.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    mapper.Update()
    out = mapper.GetOutput().GetPointData()
    return numpy.stack([vtk_to_numpy(out.GetArray(name)).astype(numpy.float64)
                        for name in names], axis=2)


def _eigh3_ppd_chunk(T):
    """Closed-form float64 3x3 symmetric eigensolver returning (vals, v0, v2) with LAPACK fallback."""
    t00, t11, t22 = T[:, 0, 0], T[:, 1, 1], T[:, 2, 2]
    t01, t02, t12 = T[:, 0, 1], T[:, 0, 2], T[:, 1, 2]
    m = (t00 + t11 + t22) * (1.0 / 3.0)
    b00, b11, b22 = t00 - m, t11 - m, t22 - m
    p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (t01 * t01 + t02 * t02 + t12 * t12)) * (1.0 / 6.0)
    p = numpy.sqrt(numpy.maximum(p2, 0.0))
    safe_p = numpy.where(p > 0.0, p, 1.0)
    inv_p = 1.0 / safe_p

    c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
    c01, c02, c12 = t01 * inv_p, t02 * inv_p, t12 * inv_p
    half_det = 0.5 * (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = numpy.clip(half_det, -1.0, 1.0)
    phi = numpy.arctan2(numpy.sqrt(numpy.maximum(0.0, 1.0 - r * r)), r) * (1.0 / 3.0)
    lam2 = m + 2.0 * p * numpy.cos(phi)
    lam0 = m + 2.0 * p * numpy.cos(phi + (2.0 * numpy.pi / 3.0))
    lam1 = 3.0 * m - lam0 - lam2

    def _eigvec(lam):
        d0, d1, d2 = t00 - lam, t11 - lam, t22 - lam
        x01_0 = t01 * t12 - t02 * d1
        x01_1 = t02 * t01 - d0 * t12
        x01_2 = d0 * d1 - t01 * t01
        n01 = x01_0 * x01_0 + x01_1 * x01_1 + x01_2 * x01_2

        x02_0 = t01 * d2 - t02 * t12
        x02_1 = t02 * t02 - d0 * d2
        x02_2 = d0 * t12 - t01 * t02
        n02 = x02_0 * x02_0 + x02_1 * x02_1 + x02_2 * x02_2

        x12_0 = d1 * d2 - t12 * t12
        x12_1 = t12 * t02 - t01 * d2
        x12_2 = t01 * t12 - d1 * t02
        n12 = x12_0 * x12_0 + x12_1 * x12_1 + x12_2 * x12_2

        m01 = (n01 >= n02) & (n01 >= n12)
        m02 = (~m01) & (n02 >= n12)
        v = numpy.empty((len(T), 3), dtype=numpy.float64)
        v[:, 0] = numpy.where(m01, x01_0, numpy.where(m02, x02_0, x12_0))
        v[:, 1] = numpy.where(m01, x01_1, numpy.where(m02, x02_1, x12_1))
        v[:, 2] = numpy.where(m01, x01_2, numpy.where(m02, x02_2, x12_2))
        n2 = numpy.maximum(numpy.maximum(n01, n02), n12)
        return v, n2

    v0, n2_0 = _eigvec(lam0)
    v2, n2_2 = _eigvec(lam2)

    scale4 = numpy.maximum(p2 * p2, 1e-60)
    good = (
        numpy.isfinite(p)
        & (p > 0.0)
        & (n2_0 > 1e-8 * scale4)
        & (n2_2 > 1e-8 * scale4)
        & ((lam2 - lam1) > 1e-3 * safe_p)
        & ((lam1 - lam0) > 1e-3 * safe_p)
    )
    v0 /= numpy.sqrt(numpy.where(good, n2_0, 1.0))[:, None]
    v2 /= numpy.sqrt(numpy.where(good, n2_2, 1.0))[:, None]
    vals = numpy.stack((lam0, lam1, lam2), axis=1)
    if not numpy.all(good):
        bad = numpy.flatnonzero(~good)
        b_vals, b_vecs = numpy.linalg.eigh(T[bad])
        vals[bad] = b_vals
        v0[bad] = b_vecs[:, :, 0]
        v2[bad] = b_vecs[:, :, 2]
    return vals, v0, v2


def _ppd_reorient(tensors, jacobians):
    """Reorient symmetric (n, 3, 3) tensors by preservation of principal directions.

    Alexander et al. 2001: e1' = J e1 / |J e1|; e3' is the unit normal of the
    plane of J e1 and J e2, which is J^-T e3 / |J^-T e3|; e2' = e3' x e1'. The
    eigenvalues are kept. ``jacobians`` is (n, 3, 3) or one (3, 3) matrix.
    """
    tens = numpy.asarray(tensors, dtype=numpy.float64)
    n = int(tens.shape[0])
    if n == 0:
        return numpy.empty((0, 3, 3), dtype=numpy.float64)

    jac_arr = numpy.asarray(jacobians, dtype=numpy.float64)
    if jac_arr.ndim == 2 or jac_arr.shape[0] == 1:
        M = jac_arr.reshape(3, 3)
        gram = M.T @ M
        alpha = float(numpy.trace(gram)) / 3.0
        if (alpha > 0.0 and numpy.isfinite(alpha)
                and numpy.allclose(gram, alpha * numpy.eye(3), rtol=0.0, atol=1e-12 * alpha)):
            R = M / numpy.sqrt(alpha)
            out = (R @ tens) @ R.T
            if not numpy.isfinite(out).all():
                raise ValueError('non-finite result during PPD tensor reorientation')
            return out

    gpu_harden, cuda_dev = _cuda_harden_module()
    if gpu_harden is not None and n >= 1024:
        return gpu_harden.ppd_reorient_torch(tens, jac_arr, device=cuda_dev)

    jac_all = numpy.broadcast_to(jac_arr, (n, 3, 3))
    out = numpy.empty((n, 3, 3), dtype=numpy.float64)
    for s in range(0, n, _PPD_SUBCHUNK):
        e = min(s + _PPD_SUBCHUNK, n)
        t_sub = tens[s:e]
        jac = jac_all[s:e]
        values, v3, v1 = _eigh3_ppd_chunk(t_sub)
        e1 = numpy.einsum('nij,nj->ni', jac, v1)
        e1_norm = numpy.sqrt(numpy.einsum('ni,ni->n', e1, e1))[:, None]
        if not numpy.isfinite(e1_norm).all() or numpy.any(e1_norm <= 0):
            raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
        e1 /= e1_norm
        c0, c1, c2 = jac[:, :, 0], jac[:, :, 1], jac[:, :, 2]
        cof_c0 = _cross3(c1, c2)
        cof_c1 = _cross3(c2, c0)
        cof_c2 = _cross3(c0, c1)
        e3 = cof_c0 * v3[:, 0:1] + cof_c1 * v3[:, 1:2] + cof_c2 * v3[:, 2:3]
        e3_norm = numpy.sqrt(numpy.einsum('ni,ni->n', e3, e3))[:, None]
        if not numpy.isfinite(e3_norm).all() or numpy.any(e3_norm <= 0):
            raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
        e3 /= e3_norm
        e3 -= numpy.einsum('ni,ni->n', e3, e1)[:, None] * e1
        e3_perp_norm = numpy.sqrt(numpy.einsum('ni,ni->n', e3, e3))[:, None]
        if not numpy.isfinite(e3_perp_norm).all() or numpy.any(e3_perp_norm <= 0):
            raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
        e3 /= e3_perp_norm
        e2 = _cross3(e3, e1)
        V = numpy.stack((e3, e2, e1), axis=2)
        chunk_out = numpy.einsum('nik,nk,njk->nij', V, values, V)
        if not numpy.isfinite(chunk_out).all():
            raise ValueError('non-finite result during PPD tensor reorientation')
        out[s:e] = chunk_out
    return out


def reorient_tensor_data(source, hardened, transform_or_matrix):
    """Write the tensor data of ``source``, reoriented by the transform, into ``hardened``.

    ``hardened`` is ``source`` with its points mapped by ``transform_or_matrix`` (a
    4x4 RAS matrix or a VTK transform). Each tensor array (``tensor_data_arrays``)
    is reoriented by PPD (``_ppd_reorient``) with the Jacobian of the transform at
    the input point, and replaces the array of the same name in ``hardened``; the
    eigenvalues (FA, MD, trace) are kept. Returns the names of the arrays.

    Raises ValueError, and changes nothing, for: a non-finite or non-symmetric
    tensor (beyond ``TENSOR_SYMMETRY_TOLERANCE``, relative), an unnamed
    non-active 9-component array, cell-data tensors under a nonlinear transform
    (no per-point Jacobian), or a Jacobian that is singular, not finite, or folds
    (its determinant has both signs in one file).
    """
    matrix = _extract_linear_matrix(transform_or_matrix)
    groups = [(kind, _tensor_arrays(src), dst) for kind, src, dst in (
        ('point', source.GetPointData(), hardened.GetPointData()),
        ('cell', source.GetCellData(), hardened.GetCellData()))]
    groups = [group for group in groups if group[1]]
    if not groups:
        return []
    for kind, arrays, _ in groups:
        for arr, active in arrays:
            if arr.GetNumberOfComponents() != 9:
                raise ValueError('tensor array %s has %d components; only 9-component tensors '
                                 'can be rotated; pass --drop-tensors'
                                 % (arr.GetName() or '(active tensors)', arr.GetNumberOfComponents()))
            if not arr.GetName() and not active:
                raise ValueError('an unnamed 9-component %s-data array cannot be matched in the '
                                 'output; name it, or pass --drop-tensors' % kind)
            if kind == 'cell' and matrix is None:
                raise ValueError('cell-data tensor arrays (%s) cannot be rotated by a nonlinear '
                                 'transform, which has no single Jacobian per cell; pass '
                                 '--drop-tensors' % ', '.join(a.GetName() or '(active tensors)'
                                                             for a, _ in arrays))
    points = None
    if matrix is None and source.GetPoints() is not None:
        points = vtk_to_numpy(source.GetPoints().GetData())
    signs = set()
    results = []
    for kind, arrays, dst in groups:
        named = [(arr, active, arr.GetName() or '(active tensors)', vtk_to_numpy(arr).reshape(-1, 3, 3))
                 for arr, active in arrays]
        outs = [numpy.empty(values.shape, dtype=values.dtype) for _, _, _, values in named]
        count = len(named[0][3])
        if count > 0 and matrix is None and points is None:
            raise ValueError('points are required when reorienting tensors with a nonlinear transform')
        for start in range(0, count, _REORIENT_CHUNK):
            stop = min(start + _REORIENT_CHUNK, count)
            if matrix is not None:
                jac = matrix[None, :3, :3]
            else:
                jac = _point_jacobians(points[start:stop], transform_or_matrix)
            det = _det3(jac)
            scale3 = (jac * jac).sum(axis=(1, 2)) ** 1.5
            broken = (
                ~numpy.isfinite(det)
                | ~numpy.isfinite(scale3)
                | (scale3 == 0)
                | (numpy.abs(det) <= 1e-12 * scale3)
            )
            if broken.any():
                raise ValueError('the transform has a singular or non-finite Jacobian at %d '
                                 'point(s), so tensors cannot be reoriented there'
                                 % (count if matrix is not None else int(numpy.count_nonzero(broken))))
            signs.update(numpy.unique(numpy.sign(det)).tolist())
            if len(signs) > 1:
                raise ValueError('the transform folds space (its Jacobian determinant has '
                                 'both signs), so tensors cannot be reoriented')
            for (_, _, name, values), out in zip(named, outs):
                tens = values[start:stop].astype(numpy.float64)
                if not numpy.isfinite(tens).all():
                    raise ValueError('tensor array %s has NaN or Inf values' % name)
                asym = numpy.abs(tens - numpy.swapaxes(tens, 1, 2)).max(axis=(1, 2))
                scale = numpy.abs(tens).max(axis=(1, 2))
                bad = int(numpy.count_nonzero(asym > TENSOR_SYMMETRY_TOLERANCE * scale))
                if bad:
                    raise ValueError('9-component array %s is not symmetric at %d tuple(s), so it '
                                     'is not a diffusion tensor that a rotation can map; pass '
                                     '--drop-tensors' % (name, bad))
                tens = 0.5 * (tens + numpy.swapaxes(tens, 1, 2))
                out[start:stop] = _ppd_reorient(tens, jac)
        results.extend((dst, arr, active, out) for (arr, active, _, _), out in zip(named, outs))
    names = []
    for dst, arr, active, out in results:
        new = numpy_to_vtk(out.reshape(-1, 9), deep=True, array_type=arr.GetDataType())
        new.SetName(arr.GetName())
        if arr.GetName():
            dst.AddArray(new)
        if active:
            dst.SetTensors(new)
        names.append(arr.GetName() or '(active tensors)')
    hardened.Modified()
    return names


def _parse_itk_text_blocks(text):
    """Parse ITK text transform blocks into [(tx_type, params_list, fixed_params_list), ...]."""
    blocks = []
    cur_type = None
    cur_params = None
    cur_fixed = None

    def _flush():
        nonlocal cur_type, cur_params, cur_fixed
        if cur_type is not None:
            blocks.append((cur_type, cur_params or [], cur_fixed or []))
        cur_type = None
        cur_params = None
        cur_fixed = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or ':' not in line:
            continue
        key, value = line.split(':', 1)
        key = key.strip()
        value = value.strip()
        if key == 'Transform':
            _flush()
            cur_type = value
        elif key == 'Parameters':
            try:
                cur_params = [float(tok) for tok in value.split()] if value else []
            except ValueError:
                return None
        elif key == 'FixedParameters':
            try:
                cur_fixed = [float(tok) for tok in value.split()] if value else []
            except ValueError:
                return None
    _flush()
    return blocks or None


def _parse_itk_h5_blocks(tfm_path):
    """Parse ITK HDF5 (.h5) transform groups if h5py is available, else return None."""
    try:
        import h5py
    except ImportError:
        return None
    try:
        with h5py.File(str(tfm_path), 'r') as h5f:
            if 'TransformGroup' not in h5f:
                return None
            grp = h5f['TransformGroup']
            blocks = []
            for key in sorted(grp.keys(), key=lambda k: int(k)):
                sub = grp[key]
                raw_type = sub['TransformType'][()]
                if isinstance(raw_type, numpy.ndarray):
                    raw_type = raw_type.flat[0]
                if isinstance(raw_type, (bytes, numpy.bytes_)):
                    tx_type = raw_type.decode('utf-8', errors='replace')
                else:
                    tx_type = str(raw_type)
                tx_type = tx_type.rstrip('\x00').strip()
                p_key = 'TransformParameters' if 'TransformParameters' in sub else (
                    'TranformParameters' if 'TranformParameters' in sub else None)
                f_key = 'TransformFixedParameters' if 'TransformFixedParameters' in sub else (
                    'TranformFixedParameters' if 'TranformFixedParameters' in sub else None)
                params = numpy.asarray(sub[p_key][()], dtype=numpy.float64).ravel().tolist() if p_key else []
                fixed = numpy.asarray(sub[f_key][()], dtype=numpy.float64).ravel().tolist() if f_key else []
                blocks.append((tx_type, params, fixed))
            return blocks or None
    except Exception:
        return None


def _lps_matrix_from_linear_block(tx_type, params, fixed_params):
    """Return 4x4 LPS matrix for an ITK AffineTransform / MatrixOffsetTransformBase block."""
    if not (tx_type.startswith('AffineTransform_')
            or tx_type.startswith('MatrixOffsetTransformBase_')):
        return None
    if len(params) != 12:
        return None
    if len(fixed_params) == 0:
        center = numpy.zeros(3, dtype=numpy.float64)
    elif len(fixed_params) == 3:
        center = numpy.asarray(fixed_params, dtype=numpy.float64)
    else:
        return None
    A = numpy.asarray(params[:9], dtype=numpy.float64).reshape(3, 3)
    t = numpy.asarray(params[9:12], dtype=numpy.float64)
    L = numpy.eye(4, dtype=numpy.float64)
    L[:3, :3] = A
    L[:3, 3] = t + center - A @ center
    return L


def _vtk_bspline_from_lps_block(tx_type, params, fixed_params):
    """Return vtkBSplineTransform in LPS from an ITK BSplineTransform_*_3_3 block, or None."""
    if not (tx_type.startswith('BSplineTransform_') and tx_type.endswith('_3_3')):
        return None
    if len(fixed_params) != 18:
        return None
    dims = []
    for v in fixed_params[:3]:
        iv = int(round(v))
        if abs(v - iv) > 1e-6 or iv < 4:
            return None
        dims.append(iv)
    nx, ny, nz = dims
    origin = tuple(float(v) for v in fixed_params[3:6])
    spacing = tuple(float(v) for v in fixed_params[6:9])
    if any(s <= 0.0 for s in spacing):
        return None
    direction = numpy.asarray(fixed_params[9:18], dtype=numpy.float64).reshape(3, 3)
    if not numpy.allclose(direction, numpy.eye(3, dtype=numpy.float64), atol=1e-6, rtol=0.0):
        return None
    n_grid = nx * ny * nz
    if len(params) != 3 * n_grid:
        return None

    from vtk.util.numpy_support import numpy_to_vtk
    coeffs = numpy.ascontiguousarray(
        numpy.asarray(params, dtype=numpy.float64).reshape(3, n_grid).T)
    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetOrigin(*origin)
    image.SetSpacing(*spacing)
    scalars = numpy_to_vtk(coeffs, deep=True)
    scalars.SetName('DisplacementField')
    image.GetPointData().SetScalars(scalars)

    bspline = vtk.vtkBSplineTransform()
    bspline.SetBorderModeToZero()
    if hasattr(bspline, 'SetCoefficientData'):
        bspline.SetCoefficientData(image)
    else:
        bspline.SetCoefficients(image)
    bspline._coefficients_image = image
    return bspline


def _matrix_to_vtk_transform(matrix):
    vtk_mat = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            vtk_mat.SetElement(i, j, float(matrix[i, j]))
    tx = vtk.vtkTransform()
    tx.SetMatrix(vtk_mat)
    return tx


_HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'


def slicer_transform_problem(tfm_path):
    """Why 3D Slicer cannot read this ITK transform file, or None.

    Measured with 3D Slicer 5.10.0 on Linux: a text CompositeTransform block with a
    ``FixedParameters:`` line does not load, and with a ``Parameters:`` line as well
    Slicer exits abnormally. Slicer writes a composite block without these lines.
    Pure-Python hardening reads both forms. HDF5 files are not checked.
    """
    path = Path(tfm_path)
    try:
        with open(path, 'rb') as handle:
            if handle.read(len(_HDF5_MAGIC)) == _HDF5_MAGIC:
                return None
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None
    in_composite = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith('#') or ':' not in line:
            continue
        key, value = (part.strip() for part in line.split(':', 1))
        if key == 'Transform':
            in_composite = value.startswith('CompositeTransform_')
        elif key == 'FixedParameters' and in_composite:
            return ('its CompositeTransform block has a FixedParameters line, and 3D Slicer '
                    '5.10.0 does not load such a file (with a Parameters line as well, it '
                    'exits). Delete both lines from that block; 3D Slicer writes a composite '
                    'block without them')
    return None


def read_itk_transform_blocks(tfm_path):
    """Parse an ITK transform file into blocks without building transforms.

    Returns ``(file_format, blocks, reason)``. ``file_format`` is ``text``,
    ``hdf5`` or ``binary``; ``blocks`` is ``[(tx_type, params, fixed_params), ...]``
    or None, and then ``reason`` says why.
    """
    path = Path(tfm_path)
    with open(path, 'rb') as handle:
        is_hdf5 = handle.read(len(_HDF5_MAGIC)) == _HDF5_MAGIC
    if is_hdf5:
        try:
            import h5py  # noqa: F401
        except ImportError:
            return 'hdf5', None, 'HDF5 transform needs h5py (pip install "whitematteranalysis[h5]")'
        blocks = _parse_itk_h5_blocks(path)
        return 'hdf5', blocks, None if blocks else 'no ITK TransformGroup could be read'
    try:
        text = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        text = None
    if text is None or '\x00' in text:
        return 'binary', None, 'not an ITK text or HDF5 transform (a binary ANTs .mat is not read)'
    blocks = _parse_itk_text_blocks(text)
    return 'text', blocks, None if blocks else 'no ITK transform blocks could be parsed'


def classify_itk_transform_block(tx_type, params, fixed_params):
    """Return ``(kind, reason)`` for one ITK block, as ``read_itk_transform_ras`` sees it.

    ``kind`` is ``composite``, ``linear``, ``bspline`` or ``other``; ``reason`` is
    None when the block is supported, else why it is not.
    """
    if tx_type.startswith('CompositeTransform_'):
        return 'composite', None
    if _lps_matrix_from_linear_block(tx_type, params, fixed_params) is not None:
        return 'linear', None
    if tx_type.startswith('BSplineTransform_'):
        identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
        if (tx_type.endswith('_3_3') and len(fixed_params) == 18
                and any(abs(v - e) > 1e-6 for v, e in zip(fixed_params[9:18], identity))):
            return 'bspline', 'BSpline grid direction is not the identity'
        if _vtk_bspline_from_lps_block(tx_type, params, fixed_params) is not None:
            return 'bspline', None
        return 'bspline', 'BSpline block is not a 3D cubic grid with matching parameter count'
    if tx_type.startswith(('AffineTransform_', 'MatrixOffsetTransformBase_')):
        return 'linear', 'linear block does not have 12 parameters and 0 or 3 fixed parameters'
    return 'other', (f'{tx_type} is not supported (pure-Python hardening reads AffineTransform, '
                     'MatrixOffsetTransformBase, BSplineTransform 3D and CompositeTransform)')


def read_itk_affine_matrix_ras(tfm_path, inverse=False):
    """Parse a linear ITK .tfm file into a 4x4 RAS homogeneous matrix.

    ITK stores linear transforms in LPS as the inverse (resampling) transform:
    ``L(p) = A @ (p - c) + c + t = A @ p + (t + c - A @ c)`` where
    ``L = C @ T_fwd^{-1} @ C`` and ``C = diag(-1, -1, 1, 1)``.

    Returns:
        numpy.ndarray | None:
            - ``inverse=True`` returns ``C @ L @ C`` (atlas -> subject, matching
              ``wm_harden_transform.py -i``).
            - ``inverse=False`` returns ``(C @ L @ C)^{-1}`` (subject -> atlas).
            - ``None`` for non-affine, BSpline, multi-transform, or binary/HDF5 files.
    """
    path = Path(tfm_path)
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None
    if '\x00' in text:
        return None

    blocks = _parse_itk_text_blocks(text)
    if blocks is None or len(blocks) != 1:
        return None
    L = _lps_matrix_from_linear_block(*blocks[0])
    if L is None:
        return None

    C = numpy.diag([-1.0, -1.0, 1.0, 1.0])
    ras_inv = C @ L @ C
    if inverse:
        return ras_inv
    try:
        return numpy.linalg.inv(ras_inv)
    except numpy.linalg.LinAlgError as exc:
        raise ValueError(f"Singular linear transform matrix in {tfm_path}") from exc


def read_itk_transform_ras(tfm_path, inverse=False):
    """Parse an ITK linear, BSpline, or Composite transform (.tfm/.h5) into RAS space.

    Returns:
        numpy.ndarray | vtk.vtkGeneralTransform | None:
            - ``(4, 4)`` float64 matrix when the transform is purely linear.
            - ``vtk.vtkGeneralTransform`` when a valid 3D cubic BSpline component
              is present (already conjugated from LPS to RAS).
            - ``None`` when the file is unreadable or contains unsupported types.
    """
    path = Path(tfm_path)
    blocks = None
    try:
        with open(path, 'rb') as fh:
            is_h5 = fh.read(8) == b'\x89HDF\r\n\x1a\n'
    except OSError:
        return None
    if is_h5 or path.suffix.lower() in ('.h5', '.hdf5'):
        blocks = _parse_itk_h5_blocks(path)
    if blocks is None and not is_h5:
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            blocks = _parse_itk_h5_blocks(path)
        else:
            if '\x00' in text:
                return None
            blocks = _parse_itk_text_blocks(text)
    if not blocks:
        return None

    if blocks[0][0].startswith('CompositeTransform_'):
        child_blocks = blocks[1:]
        if not child_blocks:
            return None
    else:
        child_blocks = blocks

    parsed_lps = []
    all_linear = True
    for tx_type, params, fixed_params in child_blocks:
        mat_lps = _lps_matrix_from_linear_block(tx_type, params, fixed_params)
        if mat_lps is not None:
            parsed_lps.append(('linear', mat_lps))
            continue
        bspline_lps = _vtk_bspline_from_lps_block(tx_type, params, fixed_params)
        if bspline_lps is not None:
            all_linear = False
            parsed_lps.append(('bspline', bspline_lps))
            continue
        return None

    C = numpy.diag([-1.0, -1.0, 1.0, 1.0])
    if all_linear:
        # ITK composite applies child_blocks[-1] first: L_comp = L_0 @ L_1 @ ...
        L_comp = numpy.eye(4, dtype=numpy.float64)
        for _, mat_lps in reversed(parsed_lps):
            L_comp = mat_lps @ L_comp
        ras_inv = C @ L_comp @ C
        if inverse:
            return ras_inv
        try:
            return numpy.linalg.inv(ras_inv)
        except numpy.linalg.LinAlgError as exc:
            raise ValueError(f"Singular linear transform matrix in {tfm_path}") from exc

    ras_to_lps = vtk.vtkTransform()
    ras_to_lps.Scale(-1.0, -1.0, 1.0)
    lps_to_ras = vtk.vtkTransform()
    lps_to_ras.Scale(-1.0, -1.0, 1.0)

    gt = vtk.vtkGeneralTransform()
    gt.Concatenate(lps_to_ras)
    if inverse:
        # PreMultiply evaluates last-concatenated first: p -> T_0(T_1(...T_k(p)))
        for kind, obj in parsed_lps:
            gt.Concatenate(_matrix_to_vtk_transform(obj) if kind == 'linear' else obj)
    else:
        # Inverse of T_0 o ... o T_k is T_k^{-1} o ... o T_0^{-1}
        for kind, obj in reversed(parsed_lps):
            if kind == 'linear':
                try:
                    inv_mat = numpy.linalg.inv(obj)
                except numpy.linalg.LinAlgError as exc:
                    raise ValueError(f"Singular linear transform matrix in {tfm_path}") from exc
                gt.Concatenate(_matrix_to_vtk_transform(inv_mat))
            else:
                inv_bs = vtk.vtkBSplineTransform()
                inv_bs.DeepCopy(obj)
                inv_bs.Inverse()
                gt.Concatenate(inv_bs)
    gt.Concatenate(ras_to_lps)
    return gt


def clone_transform(transform_or_matrix):
    """Return an independent transform instance for thread-safe VTK evaluation."""
    if transform_or_matrix is None or isinstance(transform_or_matrix, numpy.ndarray):
        return transform_or_matrix
    cloned = transform_or_matrix.MakeTransform()
    cloned.DeepCopy(transform_or_matrix)
    cloned.Update()
    return cloned


def compose_ras_transforms(transforms):
    """Compose RAS transforms given in application order [first, second, ...]."""
    active = [t for t in transforms if t is not None]
    if not active:
        return numpy.eye(4, dtype=numpy.float64)
    matrices = [_extract_linear_matrix(t) for t in active]
    if all(m is not None for m in matrices):
        combined = numpy.eye(4, dtype=numpy.float64)
        for mat in matrices:
            combined = mat @ combined
        return combined
    gt = vtk.vtkGeneralTransform()
    for tx in reversed(active):
        gt.Concatenate(_to_vtk_transform(tx))
    return gt


def apply_transform_to_polydata(polydata, transform_or_matrix, chunk_points=262144, points_only=False):
    """Apply a linear or VTK non-linear transform to polydata without Slicer.

    Linear transforms delegate to :func:`apply_affine_to_polydata`. Non-linear
    transforms on tensor-free polydatas shallow-copy cell/point attributes and
    call ``TransformPoints`` (or CUDA analytical evaluation) directly; tensor-bearing
    polydatas fall back to ``vtkTransformPolyDataFilter`` unless ``points_only=True``
    (when tensor reorientation is handled separately by :func:`reorient_tensor_data`).
    """
    if polydata is None:
        raise ValueError("polydata must not be None")
    matrix = _extract_linear_matrix(transform_or_matrix)
    if matrix is not None:
        return apply_affine_to_polydata(
            polydata, matrix, chunk_points=chunk_points, points_only=points_only)
    needs_vtk_filter = (
        has_vector_or_normal_arrays(polydata)
        if points_only else has_tensor_arrays(polydata)
    )
    if needs_vtk_filter or not isinstance(transform_or_matrix, vtk.vtkAbstractTransform):
        transformer = vtk.vtkTransformPolyDataFilter()
        if vtk.vtkVersion().GetVTKMajorVersion() >= 6.0:
            transformer.SetInputData(polydata)
        else:
            transformer.SetInput(polydata)
        transformer.SetTransform(_to_vtk_transform(transform_or_matrix))
        transformer.Update()
        return transformer.GetOutput()

    out = vtk.vtkPolyData()
    out.ShallowCopy(polydata)
    in_pts = polydata.GetPoints()
    n_pts = in_pts.GetNumberOfPoints() if in_pts is not None else 0
    out_pts = vtk.vtkPoints()
    if in_pts is not None:
        out_pts.SetDataType(in_pts.GetDataType())
    if in_pts is None or n_pts == 0:
        if in_pts is not None:
            out_pts.SetNumberOfPoints(0)
            out.SetPoints(out_pts)
        return out

    gpu_harden, cuda_dev = _cuda_harden_module()
    if gpu_harden is not None and n_pts >= 512:
        chain = _extract_analytic_chain(transform_or_matrix)
        if chain is not None:
            in_data = in_pts.GetData()
            mapped_pts = gpu_harden.eval_analytic_chain_torch(
                vtk_to_numpy(in_data), chain, need_jacobian=False, device=cuda_dev)
            out_dtype = vtk_to_numpy(in_data).dtype
            out_data = numpy_to_vtk(
                mapped_pts.astype(out_dtype, copy=False),
                deep=True, array_type=in_data.GetDataType(),
            )
            if in_data.GetName():
                out_data.SetName(in_data.GetName())
            out_pts.SetData(out_data)
            out.SetPoints(out_pts)
            return out

    transform_or_matrix.TransformPoints(in_pts, out_pts)
    in_name = in_pts.GetData().GetName()
    if in_name:
        out_pts.GetData().SetName(in_name)
    out.SetPoints(out_pts)
    return out


def _extract_linear_matrix(transform_or_matrix):
    """Return a (4, 4) float64 matrix for linear transforms, or None for non-linear VTK transforms."""
    if isinstance(transform_or_matrix, vtk.vtkMatrix4x4):
        m = transform_or_matrix
        return numpy.array(
            [[m.GetElement(i, j) for j in range(4)] for i in range(4)],
            dtype=numpy.float64)
    if isinstance(transform_or_matrix, vtk.vtkLinearTransform):
        m = transform_or_matrix.GetMatrix()
        return numpy.array(
            [[m.GetElement(i, j) for j in range(4)] for i in range(4)],
            dtype=numpy.float64)
    if isinstance(transform_or_matrix, vtk.vtkAbstractTransform):
        return None
    mat = numpy.asarray(transform_or_matrix, dtype=numpy.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 affine matrix, got shape {mat.shape}")
    return mat


def _to_vtk_transform(transform_or_matrix):
    if isinstance(transform_or_matrix, vtk.vtkAbstractTransform):
        return transform_or_matrix
    vtk_mat = vtk.vtkMatrix4x4()
    if isinstance(transform_or_matrix, vtk.vtkMatrix4x4):
        vtk_mat.DeepCopy(transform_or_matrix)
    else:
        mat = numpy.asarray(transform_or_matrix, dtype=numpy.float64)
        for i in range(4):
            for j in range(4):
                vtk_mat.SetElement(i, j, float(mat[i, j]))
    tx = vtk.vtkTransform()
    tx.SetMatrix(vtk_mat)
    return tx


def apply_affine_to_polydata(polydata, transform_or_matrix, chunk_points=262144, points_only=False):
    """Apply an affine transform to polydata points in bounded float64 chunks.

    Delegates to ``vtkTransformPolyDataFilter`` whenever ``has_tensor_arrays(polydata)``
    is ``True`` (unless ``points_only=True``, which checks only active vectors/normals)
    or the transform is non-linear.
    """
    if polydata is None:
        raise ValueError("polydata must not be None")

    matrix = _extract_linear_matrix(transform_or_matrix)
    needs_vtk_filter = (
        has_vector_or_normal_arrays(polydata)
        if points_only else has_tensor_arrays(polydata)
    )
    if matrix is None or needs_vtk_filter:
        transformer = vtk.vtkTransformPolyDataFilter()
        if vtk.vtkVersion().GetVTKMajorVersion() >= 6.0:
            transformer.SetInputData(polydata)
        else:
            transformer.SetInput(polydata)
        transformer.SetTransform(_to_vtk_transform(transform_or_matrix))
        transformer.Update()
        return transformer.GetOutput()

    out = vtk.vtkPolyData()
    out.ShallowCopy(polydata)

    in_pts = polydata.GetPoints()
    n_pts = in_pts.GetNumberOfPoints() if in_pts is not None else 0
    if in_pts is None or n_pts == 0:
        if in_pts is not None:
            empty_pts = vtk.vtkPoints()
            empty_pts.SetDataType(in_pts.GetDataType())
            empty_pts.SetNumberOfPoints(0)
            out.SetPoints(empty_pts)
        return out

    in_data = in_pts.GetData()
    in_arr = vtk_to_numpy(in_data)
    out_data = vtk.vtkDataArray.CreateDataArray(in_data.GetDataType())
    out_data.SetNumberOfComponents(3)
    out_data.SetNumberOfTuples(n_pts)
    if in_data.GetName():
        out_data.SetName(in_data.GetName())
    out_arr = vtk_to_numpy(out_data)
    out_dtype = out_arr.dtype

    m00, m01, m02, m03 = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2]), float(matrix[0, 3])
    m10, m11, m12, m13 = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2]), float(matrix[1, 3])
    m20, m21, m22, m23 = float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2]), float(matrix[2, 3])
    projective = bool(
        matrix[3, 0] != 0.0 or matrix[3, 1] != 0.0
        or matrix[3, 2] != 0.0 or matrix[3, 3] != 1.0
    )
    m30, m31, m32, m33 = float(matrix[3, 0]), float(matrix[3, 1]), float(matrix[3, 2]), float(matrix[3, 3])

    step = max(1, int(chunk_points))
    for first in range(0, n_pts, step):
        last = min(first + step, n_pts)
        pts = numpy.asarray(in_arr[first:last], dtype=numpy.float64)
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        ox = px * m00 + py * m01 + pz * m02 + m03
        oy = px * m10 + py * m11 + pz * m12 + m13
        oz = px * m20 + py * m21 + pz * m22 + m23
        if projective:
            ow = px * m30 + py * m31 + pz * m32 + m33
            ox = ox / ow
            oy = oy / ow
            oz = oz / ow
        out_arr[first:last] = numpy.column_stack((ox, oy, oz)).astype(out_dtype, copy=False)

    out_data.Modified()
    new_pts = vtk.vtkPoints()
    new_pts.SetData(out_data)
    out.SetPoints(new_pts)
    return out
