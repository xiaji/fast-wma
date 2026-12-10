"""CUDA float64 analytical B-spline chain evaluation and closed-form 3x3 PPD tensor rotation."""

import numpy

from .config import get_device, use_gpu
from . import _memory

try:
    import torch
except ImportError:
    torch = None


def cuda_harden_device():
    """Return active CUDA torch.device for float64 hardening, or None."""
    if torch is None:
        return None
    try:
        if not use_gpu():
            return None
        dev = get_device()
    except Exception:
        return None
    return dev if getattr(dev, 'type', None) == 'cuda' else None


def _cross3_torch(a, b):
    return torch.stack((
        a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
        a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
    ), dim=1)


def _eigh3_ppd_torch(T):
    """Closed-form float64 3x3 symmetric eigensolver returning (vals, v0, v2) on torch device."""
    t00, t11, t22 = T[:, 0, 0], T[:, 1, 1], T[:, 2, 2]
    t01, t02, t12 = T[:, 0, 1], T[:, 0, 2], T[:, 1, 2]
    m = (t00 + t11 + t22) * (1.0 / 3.0)
    b00, b11, b22 = t00 - m, t11 - m, t22 - m
    p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (t01 * t01 + t02 * t02 + t12 * t12)) * (1.0 / 6.0)
    p = torch.sqrt(torch.clamp_min(p2, 0.0))
    ones = torch.ones_like(p)
    safe_p = torch.where(p > 0.0, p, ones)
    inv_p = 1.0 / safe_p

    c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
    c01, c02, c12 = t01 * inv_p, t02 * inv_p, t12 * inv_p
    half_det = 0.5 * (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = torch.clamp(half_det, -1.0, 1.0)
    phi = torch.atan2(torch.sqrt(torch.clamp_min(1.0 - r * r, 0.0)), r) * (1.0 / 3.0)
    lam2 = m + 2.0 * p * torch.cos(phi)
    lam0 = m + 2.0 * p * torch.cos(phi + (2.0 * numpy.pi / 3.0))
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
        vx = torch.where(m01, x01_0, torch.where(m02, x02_0, x12_0))
        vy = torch.where(m01, x01_1, torch.where(m02, x02_1, x12_1))
        vz = torch.where(m01, x01_2, torch.where(m02, x02_2, x12_2))
        n2 = torch.maximum(torch.maximum(n01, n02), n12)
        return torch.stack((vx, vy, vz), dim=1), n2

    v0, n2_0 = _eigvec(lam0)
    v2, n2_2 = _eigvec(lam2)

    scale4 = torch.clamp_min(p2 * p2, 1e-60)
    good = (
        (p > 0.0)
        & (n2_0 > 1e-8 * scale4)
        & (n2_2 > 1e-8 * scale4)
        & ((lam2 - lam1) > 1e-3 * safe_p)
        & ((lam1 - lam0) > 1e-3 * safe_p)
    )
    v0 = v0 / torch.sqrt(torch.where(good, n2_0, ones))[:, None]
    v2 = v2 / torch.sqrt(torch.where(good, n2_2, ones))[:, None]
    vals = torch.stack((lam0, lam1, lam2), dim=1)
    if not bool(good.all()):
        bad_idx = torch.nonzero(~good, as_tuple=False).squeeze(1)
        b_vals, b_vecs = torch.linalg.eigh(T[bad_idx])
        vals[bad_idx] = b_vals
        v0[bad_idx] = b_vecs[:, :, 0]
        v2[bad_idx] = b_vecs[:, :, 2]
    return vals, v0, v2


def ppd_reorient_torch(tensors, jacobians, device=None, chunk_points=131072):
    """Evaluate PPD tensor reorientation in float64 on ``device`` (CUDA or CPU torch)."""
    if torch is None:
        raise RuntimeError('torch is required for ppd_reorient_torch')
    _memory.disable_tf32()
    dev = (device if hasattr(device, 'type')
           else (torch.device(device) if device is not None else get_device()))
    n = int(tensors.shape[0])
    if n == 0:
        return numpy.empty((0, 3, 3), dtype=numpy.float64)

    jac_np = numpy.asarray(jacobians, dtype=numpy.float64)
    single_jac = (jac_np.ndim == 2) or (jac_np.shape[0] == 1)
    if single_jac:
        jac_const = torch.as_tensor(
            numpy.ascontiguousarray(jac_np.reshape(1, 3, 3)), dtype=torch.float64, device=dev)

    out = numpy.empty((n, 3, 3), dtype=numpy.float64)
    step = max(1, min(n, int(chunk_points)))
    s = 0
    while s < n:
        e = min(s + step, n)
        try:
            T = torch.as_tensor(
                numpy.ascontiguousarray(tensors[s:e], dtype=numpy.float64),
                dtype=torch.float64, device=dev)
            if single_jac:
                jac = jac_const.expand(e - s, 3, 3)
            else:
                jac = torch.as_tensor(
                    numpy.ascontiguousarray(jac_np[s:e], dtype=numpy.float64),
                    dtype=torch.float64, device=dev)
            values, v3, v1 = _eigh3_ppd_torch(T)
            e1 = torch.einsum('nij,nj->ni', jac, v1)
            e1_norm = torch.linalg.norm(e1, dim=1, keepdim=True)
            if not bool(torch.isfinite(e1_norm).all()) or bool((e1_norm <= 0).any()):
                raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
            e1 = e1 / e1_norm
            c0, c1, c2 = jac[:, :, 0], jac[:, :, 1], jac[:, :, 2]
            cof_c0 = _cross3_torch(c1, c2)
            cof_c1 = _cross3_torch(c2, c0)
            cof_c2 = _cross3_torch(c0, c1)
            e3 = cof_c0 * v3[:, 0:1] + cof_c1 * v3[:, 1:2] + cof_c2 * v3[:, 2:3]
            e3_norm = torch.linalg.norm(e3, dim=1, keepdim=True)
            if not bool(torch.isfinite(e3_norm).all()) or bool((e3_norm <= 0).any()):
                raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
            e3 = e3 / e3_norm
            e3 = e3 - (e3 * e1).sum(dim=1, keepdim=True) * e1
            e3_perp = torch.linalg.norm(e3, dim=1, keepdim=True)
            if not bool(torch.isfinite(e3_perp).all()) or bool((e3_perp <= 0).any()):
                raise ValueError('degenerate Jacobian or eigenvector during PPD tensor reorientation')
            e3 = e3 / e3_perp
            e2 = _cross3_torch(e3, e1)
            V = torch.stack((e3, e2, e1), dim=2)
            chunk_out = torch.einsum('nik,nk,njk->nij', V, values, V)
            if not bool(torch.isfinite(chunk_out).all()):
                raise ValueError('non-finite result during PPD tensor reorientation')
            out[s:e] = chunk_out.cpu().numpy()
            del T, jac, values, v3, v1, e1, e2, e3, V, chunk_out
        except Exception as exc:
            if not _memory.is_gpu_oom(exc) or (e - s) == 1:
                raise
            _memory.empty_cache(dev)
            step = max(1, (e - s) // 2)
            continue
        s = e
    return out


def eval_analytic_chain_torch(points, chain, need_jacobian=False, device=None, chunk_points=65536):
    """Evaluate a chain of ('linear', M_4x4) and ('bspline', spec) steps in float64 on torch."""
    if torch is None:
        raise RuntimeError('torch is required for eval_analytic_chain_torch')
    _memory.disable_tf32()
    dev = (device if hasattr(device, 'type')
           else (torch.device(device) if device is not None else get_device()))
    pts_np = numpy.ascontiguousarray(points, dtype=numpy.float64)
    n = int(pts_np.shape[0])
    if n == 0:
        empty_pts = numpy.empty((0, 3), dtype=numpy.float64)
        return (empty_pts, numpy.empty((0, 3, 3), dtype=numpy.float64)) if need_jacobian else empty_pts

    prepared = []
    for kind, spec in chain:
        if kind == 'linear':
            mat = torch.as_tensor(numpy.ascontiguousarray(spec, dtype=numpy.float64),
                                  dtype=torch.float64, device=dev)
            prepared.append(('linear', (mat[:3, :3].contiguous(), mat[:3, 3].contiguous())))
        else:
            dims, origin, spacing, scale, coeffs = spec
            prepared.append((
                'bspline',
                (
                    tuple(int(d) for d in dims),
                    torch.as_tensor(dims, dtype=torch.int64, device=dev),
                    torch.as_tensor(origin, dtype=torch.float64, device=dev),
                    torch.as_tensor(spacing, dtype=torch.float64, device=dev),
                    float(scale),
                    torch.as_tensor(numpy.ascontiguousarray(coeffs, dtype=numpy.float64),
                                    dtype=torch.float64, device=dev),
                ),
            ))

    offs_base = torch.arange(-1, 3, dtype=torch.int64, device=dev)[None, None, :]
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    out_pts = numpy.empty((n, 3), dtype=numpy.float64)
    out_jac = numpy.empty((n, 3, 3), dtype=numpy.float64) if need_jacobian else None

    step = max(1, min(n, int(chunk_points)))
    s = 0
    while s < n:
        e = min(s + step, n)
        m_cnt = e - s
        try:
            p = torch.as_tensor(pts_np[s:e], dtype=torch.float64, device=dev)
            J_acc = eye3.unsqueeze(0).expand(m_cnt, 3, 3).clone() if need_jacobian else None
            for kind, p_spec in prepared:
                if kind == 'linear':
                    A, t = p_spec
                    p = torch.matmul(p, A.t()) + t
                    if need_jacobian:
                        J_acc = torch.matmul(A.unsqueeze(0), J_acc)
                else:
                    (nx, ny, nz), dims_t, origin_t, spacing_t, scale, coeffs_t = p_spec
                    u = (p - origin_t) / spacing_t
                    ijk = torch.floor(u).to(torch.int64)
                    f = u - ijk.to(torch.float64)
                    f2 = f * f
                    w3 = f2 * f * (1.0 / 6.0)
                    w0 = (f2 - f) * 0.5 - w3 + (1.0 / 6.0)
                    w2 = f + w0 - 2.0 * w3
                    w1 = 1.0 - w0 - w2 - w3
                    W = torch.stack((w0, w1, w2, w3), dim=-1)
                    offs = ijk[:, :, None] + offs_base
                    oob = (offs < 0) | (offs >= dims_t[None, :, None])
                    invalid = ((ijk < -2) | (ijk > dims_t[None, :])).any(dim=1)
                    zero_mask = oob | invalid[:, None, None]
                    W = torch.where(zero_mask, torch.zeros_like(W), W)
                    offs_c = torch.minimum(torch.clamp_min(offs, 0), (dims_t - 1)[None, :, None])
                    flat = ((offs_c[:, 2, :, None, None] * ny + offs_c[:, 1, None, :, None]) * nx
                            + offs_c[:, 0, None, None, :]).reshape(-1)
                    C64 = coeffs_t[flat].reshape(m_cnt, 4, 4, 4, 3)
                    cx = (C64 * W[:, 0, None, None, :, None]).sum(dim=3)
                    cxy = (cx * W[:, 1, None, :, None]).sum(dim=2)
                    disp = (cxy * W[:, 2, :, None]).sum(dim=1)
                    if scale != 1.0:
                        disp = disp * scale
                    if need_jacobian:
                        dw0 = -0.5 + f - 0.5 * f2
                        dw1 = 1.5 * f2 - 2.0 * f
                        dw2 = -1.5 * f2 + f + 0.5
                        dw3 = 0.5 * f2
                        dW = torch.stack((dw0, dw1, dw2, dw3), dim=-1) * (
                            scale / spacing_t[None, :, None])
                        dW = torch.where(zero_mask, torch.zeros_like(dW), dW)
                        dc_dz = (cxy * dW[:, 2, :, None]).sum(dim=1)
                        dc_dy = ((cx * dW[:, 1, None, :, None]).sum(dim=2) * W[:, 2, :, None]).sum(dim=1)
                        dc_dx = (((C64 * dW[:, 0, None, None, :, None]).sum(dim=3)
                                  * W[:, 1, None, :, None]).sum(dim=2) * W[:, 2, :, None]).sum(dim=1)
                        J_step = eye3.unsqueeze(0) + torch.stack((dc_dx, dc_dy, dc_dz), dim=2)
                        J_acc = torch.matmul(J_step, J_acc)
                    p = p + disp
            out_pts[s:e] = p.cpu().numpy()
            if need_jacobian:
                out_jac[s:e] = J_acc.cpu().numpy()
            del p, J_acc
        except Exception as exc:
            if not _memory.is_gpu_oom(exc) or (e - s) == 1:
                raise
            _memory.empty_cache(dev)
            step = max(1, (e - s) // 2)
            continue
        s = e
    return (out_pts, out_jac) if need_jacobian else out_pts
