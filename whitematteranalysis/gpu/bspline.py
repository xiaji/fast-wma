"""Batched WMA B-spline transforms, matching VTK's cubic/Zero-border rules.

Coefficient filtering stays in VTK; fixed sampling geometry is prepared once.
Reference: Kitware/VTK v9.1.0 Filters/Hybrid/vtkBSplineTransform.cxx.
"""
import numpy

from .config import get_device, float32_enabled, strict_enabled
from . import registration, registration_kernel, _memory

try:
    import torch
except ImportError:
    torch = None

_PREFILTER_MATRIX_CACHE = {}


def transform_fiber_array_numpy(fibers, displacement):
    """Apply VTK's double-precision transform in C++, without Python point loops."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from ..register_two_subjects_nonrigid_bsplines import convert_transform_to_vtk

    coordinates = numpy.ascontiguousarray(fibers.transpose(1, 2, 0).reshape(-1, 3), dtype=numpy.float64)
    points, output = vtk.vtkPoints(), vtk.vtkPoints()
    points.SetData(numpy_to_vtk(coordinates))
    output.SetDataTypeToDouble()
    convert_transform_to_vtk(displacement).TransformPoints(points, output)
    return vtk_to_numpy(output.GetData()).reshape(fibers.shape[1], fibers.shape[2], 3).transpose(2, 0, 1).copy()


def _sampling_geometry(fibers, resolution):
    coordinates = numpy.ascontiguousarray(
        fibers.transpose(1, 2, 0).reshape(-1, 3), dtype=numpy.float64)
    grid = (coordinates + 100.) / (200. / (resolution - 1))
    integer = numpy.floor(grid).astype(numpy.int64)
    fraction = grid - integer
    square = fraction * fraction
    w3 = square * fraction * (1. / 6.)
    w0 = (square - fraction) * .5 - w3 + (1. / 6.)
    w2 = fraction + w0 - w3 * 2
    w1 = 1 - w0 - w2 - w3
    weights = numpy.stack((w0, w1, w2, w3), axis=-1)
    offsets = integer[..., None] + numpy.arange(-1, 3)
    weights[offsets < 0] = 0.
    weights[offsets >= resolution] = 0.
    invalid = numpy.any((integer < -2) | (integer > resolution), axis=1)
    offsets = offsets.clip(0, resolution - 1).astype(numpy.int32)
    return coordinates, offsets, weights, invalid


if registration_kernel.triton is not None:
    triton = registration_kernel.triton
    import triton.language as tl

    @triton.jit
    def _accum_x(Coefficients, row_base,
                 ix0, ix1, ix2, ix3,
                 wx0, wx1, wx2, wx3,
                 mask):
        DTYPE = Coefficients.dtype.element_ty
        c0 = (row_base + ix0) * 3
        c1 = (row_base + ix1) * 3
        c2 = (row_base + ix2) * 3
        c3 = (row_base + ix3) * 3
        vx = (tl.load(Coefficients + c0 + 0, mask, other=0.).to(DTYPE) * wx0
              + tl.load(Coefficients + c1 + 0, mask, other=0.).to(DTYPE) * wx1
              + tl.load(Coefficients + c2 + 0, mask, other=0.).to(DTYPE) * wx2
              + tl.load(Coefficients + c3 + 0, mask, other=0.).to(DTYPE) * wx3)
        vy = (tl.load(Coefficients + c0 + 1, mask, other=0.).to(DTYPE) * wx0
              + tl.load(Coefficients + c1 + 1, mask, other=0.).to(DTYPE) * wx1
              + tl.load(Coefficients + c2 + 1, mask, other=0.).to(DTYPE) * wx2
              + tl.load(Coefficients + c3 + 1, mask, other=0.).to(DTYPE) * wx3)
        vz = (tl.load(Coefficients + c0 + 2, mask, other=0.).to(DTYPE) * wx0
              + tl.load(Coefficients + c1 + 2, mask, other=0.).to(DTYPE) * wx1
              + tl.load(Coefficients + c2 + 2, mask, other=0.).to(DTYPE) * wx2
              + tl.load(Coefficients + c3 + 2, mask, other=0.).to(DTYPE) * wx3)
        return vx, vy, vz

    @triton.jit
    def _accum_xy(Coefficients, iz, wz, RES: tl.constexpr,
                  iy0, iy1, iy2, iy3, wy0, wy1, wy2, wy3,
                  ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3,
                  mask):
        vx0, vy0, vz0 = _accum_x(Coefficients, (iz * RES + iy0) * RES,
                                 ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        vx1, vy1, vz1 = _accum_x(Coefficients, (iz * RES + iy1) * RES,
                                 ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        vx2, vy2, vz2 = _accum_x(Coefficients, (iz * RES + iy2) * RES,
                                 ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        vx3, vy3, vz3 = _accum_x(Coefficients, (iz * RES + iy3) * RES,
                                 ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        vzx = vx0 * wy0 + vx1 * wy1 + vx2 * wy2 + vx3 * wy3
        vzy = vy0 * wy0 + vy1 * wy1 + vy2 * wy2 + vy3 * wy3
        vzz = vz0 * wy0 + vz1 * wy1 + vz2 * wy2 + vz3 * wy3
        return vzx * wz, vzy * wz, vzz * wz

    @triton.jit
    def _transform(Points, Indices, Weights, Invalid, Coefficients, Output,
                   N_POINTS, RES: tl.constexpr, BLOCK: tl.constexpr):
        point = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = point < N_POINTS
        invalid = tl.load(Invalid + point, mask, other=1)
        DTYPE = Points.dtype.element_ty

        idx_base = point * 12
        ix0 = tl.load(Indices + idx_base + 0, mask, other=0).to(tl.int64)
        ix1 = tl.load(Indices + idx_base + 1, mask, other=0).to(tl.int64)
        ix2 = tl.load(Indices + idx_base + 2, mask, other=0).to(tl.int64)
        ix3 = tl.load(Indices + idx_base + 3, mask, other=0).to(tl.int64)
        iy0 = tl.load(Indices + idx_base + 4, mask, other=0).to(tl.int64)
        iy1 = tl.load(Indices + idx_base + 5, mask, other=0).to(tl.int64)
        iy2 = tl.load(Indices + idx_base + 6, mask, other=0).to(tl.int64)
        iy3 = tl.load(Indices + idx_base + 7, mask, other=0).to(tl.int64)
        iz0 = tl.load(Indices + idx_base + 8, mask, other=0).to(tl.int64)
        iz1 = tl.load(Indices + idx_base + 9, mask, other=0).to(tl.int64)
        iz2 = tl.load(Indices + idx_base + 10, mask, other=0).to(tl.int64)
        iz3 = tl.load(Indices + idx_base + 11, mask, other=0).to(tl.int64)

        wx0 = tl.load(Weights + idx_base + 0, mask, other=0.).to(DTYPE)
        wx1 = tl.load(Weights + idx_base + 1, mask, other=0.).to(DTYPE)
        wx2 = tl.load(Weights + idx_base + 2, mask, other=0.).to(DTYPE)
        wx3 = tl.load(Weights + idx_base + 3, mask, other=0.).to(DTYPE)
        wy0 = tl.load(Weights + idx_base + 4, mask, other=0.).to(DTYPE)
        wy1 = tl.load(Weights + idx_base + 5, mask, other=0.).to(DTYPE)
        wy2 = tl.load(Weights + idx_base + 6, mask, other=0.).to(DTYPE)
        wy3 = tl.load(Weights + idx_base + 7, mask, other=0.).to(DTYPE)
        wz0 = tl.load(Weights + idx_base + 8, mask, other=0.).to(DTYPE)
        wz1 = tl.load(Weights + idx_base + 9, mask, other=0.).to(DTYPE)
        wz2 = tl.load(Weights + idx_base + 10, mask, other=0.).to(DTYPE)
        wz3 = tl.load(Weights + idx_base + 11, mask, other=0.).to(DTYPE)

        dx0, dy0, dz0 = _accum_xy(Coefficients, iz0, wz0, RES,
                                  iy0, iy1, iy2, iy3, wy0, wy1, wy2, wy3,
                                  ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        dx1, dy1, dz1 = _accum_xy(Coefficients, iz1, wz1, RES,
                                  iy0, iy1, iy2, iy3, wy0, wy1, wy2, wy3,
                                  ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        dx2, dy2, dz2 = _accum_xy(Coefficients, iz2, wz2, RES,
                                  iy0, iy1, iy2, iy3, wy0, wy1, wy2, wy3,
                                  ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        dx3, dy3, dz3 = _accum_xy(Coefficients, iz3, wz3, RES,
                                  iy0, iy1, iy2, iy3, wy0, wy1, wy2, wy3,
                                  ix0, ix1, ix2, ix3, wx0, wx1, wx2, wx3, mask)
        dx = dx0 + dx1 + dx2 + dx3
        dy = dy0 + dy1 + dy2 + dy3
        dz = dz0 + dz1 + dz2 + dz3

        p_base = point * 3
        zero = tl.full((BLOCK,), 0., DTYPE)
        ox = tl.load(Points + p_base + 0, mask, other=0.)
        oy = tl.load(Points + p_base + 1, mask, other=0.)
        oz = tl.load(Points + p_base + 2, mask, other=0.)
        tl.store(Output + p_base + 0, ox + tl.where(invalid, zero, dx), mask)
        tl.store(Output + p_base + 1, oy + tl.where(invalid, zero, dy), mask)
        tl.store(Output + p_base + 2, oz + tl.where(invalid, zero, dz), mask)


def _bspline_1d_prefilter_matrix(resolution):
    """Return the (R, R) 1D VTK cubic B-spline prefilter matrix as float64.

    The entries are float32 values: vtkImageBSplineCoefficients outputs float
    by default, and the VTK reference path (_CoefficientGrid) uses the same
    filter, so the GPU path matches it. Do not switch to double output.
    """
    cached = _PREFILTER_MATRIX_CACHE.get(resolution)
    if cached is not None:
        return cached
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    M = numpy.zeros((resolution, resolution), dtype=numpy.float64)
    for col in range(resolution):
        impulse = numpy.zeros(resolution, dtype=numpy.float64)
        impulse[col] = 1.0
        scalars = numpy_to_vtk(numpy.ascontiguousarray(impulse), deep=True)
        image = vtk.vtkImageData()
        image.SetDimensions(resolution, 1, 1)
        image.GetPointData().SetScalars(scalars)
        filt = vtk.vtkImageBSplineCoefficients()
        filt.SetInputData(image)
        filt.Update()
        filt.UpdateWholeExtent()
        M[:, col] = vtk_to_numpy(filt.GetOutput().GetPointData().GetScalars())
    M.setflags(write=False)
    _PREFILTER_MATRIX_CACHE[resolution] = M
    return M


def _apply_separable_3d(matrix_1d, grid_4d):
    """Apply separable 1D filter matrix along (x, y, z) of an (R, R, R, 3) grid."""
    x_filtered = torch.einsum('kc,zycp->zykp', matrix_1d, grid_4d)
    y_filtered = torch.einsum('jb,zbkp->zjkp', matrix_1d, x_filtered)
    return torch.einsum('ia,ajkp->ijkp', matrix_1d, y_filtered)


class _CoefficientGrid:
    """Reuse VTK's grid and coefficient filter for one optimization."""
    def __init__(self, resolution):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk

        self.displacement = numpy.zeros((resolution**3, 3), dtype=numpy.float32)
        self.scalars = numpy_to_vtk(self.displacement)
        self.scalars.SetName('DisplacementField')
        self.grid = vtk.vtkImageData()
        self.grid.SetOrigin(-100., -100., -100.)
        spacing = 200. / (resolution - 1)
        self.grid.SetSpacing(spacing, spacing, spacing)
        self.grid.SetDimensions(resolution, resolution, resolution)
        self.grid.GetPointData().SetScalars(self.scalars)
        self.filter = vtk.vtkImageBSplineCoefficients()
        self.filter.SetInputData(self.grid)

    def __call__(self, displacement):
        from vtk.util.numpy_support import vtk_to_numpy

        numpy.copyto(self.displacement, numpy.asarray(displacement).reshape(-1, 3))
        self.scalars.Modified()
        self.grid.Modified()
        self.filter.Update()
        self.filter.UpdateWholeExtent()
        return vtk_to_numpy(self.filter.GetOutput().GetPointData().GetScalars())


class NonrigidObjective:
    """Fixed geometry and GPU inputs owned by one nonrigid optimization."""
    def __init__(self, fixed, moving, resolution, device=None, gpu_float32=None):
        _memory.disable_tf32()
        self.device = (device if hasattr(device, 'type')
                       else (torch.device(device) if device is not None else get_device()))
        self._dtype = torch.float32 if (
            self.device.type == 'mps' or float32_enabled(gpu_float32)
        ) else torch.float64
        self.fixed = registration._prepare_fixed(fixed, self.device, self._dtype)
        self.resolution = int(resolution)
        self.shape = moving.shape
        self.moving = moving
        self._use_triton = (registration_kernel.triton is not None
                            and self.device.type == 'cuda')

        coordinates, indices, weights, invalid = _sampling_geometry(moving, self.resolution)
        self.points = torch.as_tensor(coordinates, dtype=self._dtype, device=self.device)
        self.indices = torch.as_tensor(indices, dtype=torch.int32, device=self.device)
        self.weights = torch.as_tensor(weights, dtype=self._dtype, device=self.device)
        self.invalid = torch.as_tensor(invalid, dtype=torch.bool, device=self.device)
        self.output = torch.empty_like(self.points)
        self._prefilter_matrix = torch.as_tensor(
            _bspline_1d_prefilter_matrix(self.resolution).copy(),
            dtype=self._dtype, device=self.device)

        if self._use_triton:
            self.coefficients = _CoefficientGrid(self.resolution)
            self._host_coefficients = torch.empty(
                (self.resolution ** 3, 3), dtype=torch.float32, pin_memory=True)
            self._coefficients_gpu = torch.empty(
                (self.resolution ** 3, 3), dtype=torch.float32, device=self.device)
        else:
            self.coefficients = None
            self._host_coefficients = None
            self._coefficients_gpu = None

        self._F_flat = None
        self._F_rev_flat = None
        self.workspace = (registration._ObjectiveWorkspace(self.fixed, moving.shape[1])
                          if self.fixed.device.type in ('cuda', 'mps') else None)

    def _compute_coefficients_tensor(self, displacement, allow_vtk_strict=True):
        if allow_vtk_strict and strict_enabled() and self._dtype == torch.float64 and self._use_triton:
            coeffs_np = self.coefficients(displacement)
            numpy.copyto(self._host_coefficients.numpy(), coeffs_np)
            self._coefficients_gpu.copy_(self._host_coefficients, non_blocking=True)
            return self._coefficients_gpu
        disp_grid = torch.as_tensor(
            numpy.ascontiguousarray(displacement, dtype=numpy.float64 if self._dtype == torch.float64 else numpy.float32),
            dtype=self._dtype, device=self.device,
        ).reshape(self.resolution, self.resolution, self.resolution, 3)
        return _apply_separable_3d(self._prefilter_matrix, disp_grid).reshape(self.resolution ** 3, 3).contiguous()

    def _transform_torch(self, coeffs_flat):
        """Pure-PyTorch vectorized B-spline interpolation using separable prefiltered coefficients."""
        n_pts = self.points.shape[0]
        if n_pts == 0:
            return self.output.reshape(self.shape[1], self.shape[2], 3)
        R = self.resolution
        ix = self.indices[:, 0, :].to(torch.int64)
        iy = self.indices[:, 1, :].to(torch.int64)
        iz = self.indices[:, 2, :].to(torch.int64)
        wx = self.weights[:, 0, :]
        wy = self.weights[:, 1, :]
        wz = self.weights[:, 2, :]

        # (N, 4, 4, 4) flat indices -> gather -> weighted tensor product reduction
        flat_idx = ((iz[:, :, None, None] * R + iy[:, None, :, None]) * R + ix[:, None, None, :]).reshape(-1)
        gathered = coeffs_flat[flat_idx].reshape(n_pts, 4, 4, 4, 3)
        vx = (gathered * wx[:, None, None, :, None]).sum(dim=3)
        vy = (vx * wy[:, None, :, None]).sum(dim=2)
        delta = (vy * wz[:, :, None]).sum(dim=1)
        delta = torch.where(self.invalid[:, None], torch.zeros_like(delta), delta)
        torch.add(self.points, delta, out=self.output)
        return self.output.reshape(self.shape[1], self.shape[2], 3)

    def transform(self, displacement):
        if strict_enabled() and not self._use_triton and self.device.type != 'mps':
            moved = transform_fiber_array_numpy(self.moving, displacement)
            return registration._prepare_fixed(moved, self.device, self._dtype)

        coeffs = self._compute_coefficients_tensor(displacement, allow_vtk_strict=True)
        if self._use_triton:
            n_points = self.points.shape[0]
            if n_points > 0:
                with torch.cuda.device(self.device):
                    _transform[(triton.cdiv(n_points, 128),)](
                        self.points, self.indices, self.weights, self.invalid, coeffs,
                        self.output, n_points, RES=self.resolution, BLOCK=128,
                        enable_fp_fusion=False)
            return self.output.reshape(self.shape[1], self.shape[2], 3)
        return self._transform_torch(coeffs)

    def value_and_gradient(self, displacement, sigma):
        """Return (objective_value, grad_displacement) analytically without finite differences."""
        R = self.resolution
        n_moving = self.shape[1]
        n_points_per_fiber = self.shape[2]
        n_fixed = self.fixed.shape[0]
        if n_moving == 0 or n_fixed == 0:
            return 0.0, numpy.zeros(R ** 3 * 3, dtype=numpy.float64)

        coeffs = self._compute_coefficients_tensor(displacement, allow_vtk_strict=False)
        if self._use_triton and self.points.shape[0] > 0:
            with torch.cuda.device(self.device):
                _transform[(triton.cdiv(self.points.shape[0], 128),)](
                    self.points, self.indices, self.weights, self.invalid, coeffs,
                    self.output, self.points.shape[0], RES=R, BLOCK=128,
                    enable_fp_fusion=False)
            moved = self.output.reshape(n_moving, n_points_per_fiber, 3)
        else:
            moved = self._transform_torch(coeffs)

        sigmasq = float(sigma) * float(sigma)
        points_f = float(n_points_per_fiber)
        grad_scale = 2.0 / (points_f * sigmasq)
        use_fused_triton = (
            self._use_triton
            and not strict_enabled()
            and 1 <= n_points_per_fiber <= 64
        )
        if not use_fused_triton and self._F_flat is None:
            self._F_flat = self.fixed.reshape(n_fixed, n_points_per_fiber * 3).contiguous()
            self._F_rev_flat = self.fixed.flip(1).reshape(n_fixed, n_points_per_fiber * 3).contiguous()

        grad_q = torch.empty_like(moved)
        if use_fused_triton:
            chunk_rows = min(n_moving, 2048)
        else:
            chunk_rows = (self.workspace.chunk_rows if self.workspace is not None
                          else max(1, min(n_moving, 256)))
        total_loss = 0.0
        s = 0
        while s < n_moving:
            e = min(s + chunk_rows, n_moving)
            q_c = moved[s:e]
            try:
                if use_fused_triton:
                    q_contig = q_c.contiguous()
                    sum_p, weighted_F = registration_kernel.pairwise_probability_sums_and_weighted_fixed(
                        self.fixed, q_contig, sigmasq)
                    denom = sum_p + 1e-20
                    chunk_loss = float(torch.neg(torch.log(denom / float(n_fixed))).sum())
                    grad_q[s:e] = (grad_scale / denom)[:, None, None] * (
                        sum_p[:, None, None] * q_contig - weighted_F
                    )
                    del q_contig, sum_p, weighted_F, denom
                else:
                    d_fwd = registration._squared_point_distances(self.fixed, q_c).sum(-1) / points_f
                    d_rev = registration._squared_point_distances(self.fixed, q_c.flip(1)).sum(-1) / points_f
                    mask_fwd = d_fwd <= d_rev
                    d_min = torch.where(mask_fwd, d_fwd, d_rev)
                    del d_fwd, d_rev
                    prob = torch.exp(d_min.neg_().div_(sigmasq))
                    sum_p = prob.sum(-1)
                    denom = sum_p + 1e-20
                    chunk_loss = float(torch.neg(torch.log(denom / float(n_fixed))).sum())
                    p_fwd = torch.where(mask_fwd, prob, torch.zeros_like(prob))
                    p_rev = prob - p_fwd
                    weighted_F = (
                        torch.matmul(p_fwd, self._F_flat) + torch.matmul(p_rev, self._F_rev_flat)
                    ).reshape(e - s, n_points_per_fiber, 3)
                    grad_q[s:e] = (grad_scale / denom)[:, None, None] * (
                        sum_p[:, None, None] * q_c - weighted_F
                    )
            except Exception as exc:
                if not _memory.is_gpu_oom(exc) or (e - s) == 1:
                    raise
                _memory.empty_cache(self.device)
                chunk_rows = max(1, (e - s) // 2)
                if self.workspace is not None and not use_fused_triton:
                    self.workspace.chunk_rows = chunk_rows
                continue
            total_loss += chunk_loss
            s = e

        g_pts = grad_q.reshape(self.points.shape[0], 3)
        g_pts = torch.where(self.invalid[:, None], torch.zeros_like(g_pts), g_pts)
        dC = torch.zeros((R ** 3, 3), dtype=self._dtype, device=self.device)
        n_pts = self.points.shape[0]
        if n_pts > 0:
            scatter_chunk = 8192
            for start in range(0, n_pts, scatter_chunk):
                end = min(start + scatter_chunk, n_pts)
                ix_c = self.indices[start:end, 0, :].to(torch.int64)
                iy_c = self.indices[start:end, 1, :].to(torch.int64)
                iz_c = self.indices[start:end, 2, :].to(torch.int64)
                wx_c = self.weights[start:end, 0, :]
                wy_c = self.weights[start:end, 1, :]
                wz_c = self.weights[start:end, 2, :]
                flat_idx = ((iz_c[:, :, None, None] * R + iy_c[:, None, :, None]) * R
                            + ix_c[:, None, None, :]).reshape(-1)
                w64 = (wz_c[:, :, None, None] * wy_c[:, None, :, None]
                       * wx_c[:, None, None, :])
                vals = (w64[..., None] * g_pts[start:end, None, None, None, :]).reshape(-1, 3)
                dC.index_add_(0, flat_idx, vals)

        dD = _apply_separable_3d(self._prefilter_matrix.t(), dC.reshape(R, R, R, 3))
        grad_np = dD.reshape(-1).detach().cpu().numpy().astype(numpy.float64)
        return float(total_loss), grad_np

    def __call__(self, displacement, sigma):
        moved = self.transform(displacement)
        return registration._inner_loop_objective(self.fixed, moved, sigma * sigma,
                                                  self.device, workspace=self.workspace)


def bspline_objective_and_gradient(fixed, moving, displacement, resolution, sigma,
                                   device=None, gpu_float32=None):
    """Convenience wrapper returning (objective, gradient) for one nonrigid state."""
    objective = NonrigidObjective(
        fixed, moving, resolution, device=device, gpu_float32=gpu_float32)
    return objective.value_and_gradient(displacement, sigma)
