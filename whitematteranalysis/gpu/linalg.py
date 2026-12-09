# -*- coding: utf-8 -*-

""" gpu.linalg

GPU (torch) versions of the linear algebra steps that surround the
distance matrices in spectral clustering:

  * the Nystrom row-sum estimates and spectral embedding GEMMs
    (cluster.spectral and cluster.spectral_atlas_label), and
  * (optional, off by default) numpy.linalg.eigh on the GPU.

The GEMM results differ from CPU BLAS only in floating point
summation order (~1e-15 relative in float64), which validation shows
is far below the level that affects cluster labels.

"""

import os
import warnings

import numpy

from .config import get_device, float32_enabled, config
from . import embedding_kernel, _memory
from .._memory import SmallPages

try:
    import torch
except ImportError:
    torch = None


def eigh_enabled():
    """GPU eigendecomposition is opt-in (WMA_GPU_EIGH=1): eigh feeds the
    spectral embedding directly, so it stays on the CPU LAPACK path by
    default to keep atlas creation as close to the CPU results as
    possible."""

    return os.environ.get('WMA_GPU_EIGH', '0') in ('1', 'true', 'yes', 'on')


def eigh(M):
    """eigh for a symmetric (m, m) float64 matrix.

    Returns (e_val, e_vec) as float64 numpy arrays. Uses LAPACK unless
    the WMA_GPU_EIGH flag is set and a CUDA GPU is available.
    """

    if torch is not None and eigh_enabled() and config.cuda_available():
        dev = get_device()
        if dev.type == 'mps':
            return numpy.linalg.eigh(M)
        Mt = torch.as_tensor(M, dtype=torch.float64, device=dev)
        e_val, e_vec = torch.linalg.eigh(Mt)
        return e_val.cpu().numpy(), e_vec.cpu().numpy()
    return numpy.linalg.eigh(M)


def _resolve_device(device=None):
    if device is None:
        return get_device()
    return device if hasattr(device, 'type') else torch.device(device)


def _resolve_dtype(dtype=None, gpu_float32=None):
    if dtype is not None:
        return dtype
    return torch.float32 if float32_enabled(gpu_float32) else torch.float64


def _as_gpu(np_array, dev, dtype=None):
    dtype = _resolve_dtype(dtype)
    return torch.as_tensor(numpy.ascontiguousarray(np_array),
                           dtype=dtype, device=dev)


def nystrom_row_sum_2(B, row_sum_matrix):
    """GPU computation of cluster.spectral's B-part row sum estimate:

        row_sum_2 = B.sum(0) + row_sum_matrix @ B

    B: (m, n) float64. Returns numpy (n,).
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")

    dev = get_device()
    Bg = _as_gpu(B, dev)
    rm = _as_gpu(row_sum_matrix, dev)
    return (Bg.sum(0) + rm @ Bg).cpu().numpy()


def nystrom_embed_B(B, e_vec, e_val):
    """GPU computation of cluster.spectral's Nystrom embedding block:

        V2 = (B.T @ e_vec) @ diag(1/e_val)

    B: (m, n) float64. Returns V2 as numpy (n, m).
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")

    dev = get_device()
    Bg = _as_gpu(B, dev)
    Eg = _as_gpu(e_vec, dev)
    recip = numpy.divide(1.0, e_val)
    V2 = (Bg.t() @ Eg) * _as_gpu(recip, dev)[None, :]
    return V2.cpu().numpy()


def nystrom_normalize_and_embed_top(B, dhat_a, dhat_b, e_vec_top, e_val_top,
                                    gpu_float32=None, device=None):
    """Normalize B on GPU in column tiles and project only the top eigenvector columns.

    Computes ``V2_top = ((dhat_a[:, None] * B * dhat_b[None, :]).T @ e_vec_top) / e_val_top``
    without materializing a second full-sized normalized B matrix on the host or retaining B on GPU.
    Returns ``(V2_top, norm_sq_top)`` as float64 NumPy arrays.
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")

    _memory.disable_tf32()
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(gpu_float32=gpu_float32)

    m_rows, n_cols = B.shape
    count = e_vec_top.shape[1]
    e_sq_a = numpy.sum(numpy.multiply(e_vec_top, e_vec_top), axis=0, dtype=numpy.float64)
    if n_cols == 0:
        return numpy.zeros((0, count), dtype=numpy.float64), e_sq_a

    dhat_a_g = _as_gpu(dhat_a, dev, target_dtype)
    e_vec_g = _as_gpu(e_vec_top, dev, target_dtype)
    recip_g = _as_gpu(numpy.divide(1.0, e_val_top), dev, target_dtype)

    itemsize = 8 if target_dtype == torch.float64 else 4
    bytes_per_col = max(1, (m_rows + count) * itemsize * 3)
    free_bytes = _memory.effective_free_vram(dev)
    tile_cols = max(1, min(n_cols, int(free_bytes * 0.4) // bytes_per_col, 16384))

    V2_out = numpy.empty((n_cols, count), dtype=numpy.float64)
    v2_sq_sum = numpy.zeros(count, dtype=numpy.float64)
    s = 0
    while s < n_cols:
        e = min(s + tile_cols, n_cols)
        try:
            B_blk = _as_gpu(B[:, s:e], dev, target_dtype)
            db_blk = _as_gpu(dhat_b[s:e], dev, target_dtype)
            B_blk.mul_(dhat_a_g[:, None]).mul_(db_blk[None, :])
            V2_blk = torch.matmul(B_blk.t(), e_vec_g) * recip_g[None, :]
            V2_np = V2_blk.cpu().numpy().astype(numpy.float64, copy=False)
            del B_blk, db_blk, V2_blk
        except Exception as exc:
            if not _memory.is_gpu_oom(exc) or (e - s) == 1:
                raise
            _memory.empty_cache(dev)
            tile_cols = max(1, (e - s) // 2)
            continue
        V2_out[s:e] = V2_np
        v2_sq_sum += numpy.sum(numpy.multiply(V2_np, V2_np), axis=0, dtype=numpy.float64)
        s = e

    return V2_out, e_sq_a + v2_sq_sum


def prepare_atlas_gpu(atlas, nystrom_coords=None, gpu_float32=None, device=None):
    """Upload Nystrom reference fibers and spectral projection tensors once per GPU."""
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")
    _memory.disable_tf32()
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(gpu_float32=gpu_float32)
    coords = getattr(atlas, 'nystrom_coords', None) if nystrom_coords is None else nystrom_coords
    if coords is None:
        from . import fiber_tensors
        coords = fiber_tensors.polydata_to_numpy(atlas.nystrom_polydata, 15)
    fixed_g = torch.as_tensor(numpy.ascontiguousarray(coords), dtype=target_dtype, device=dev)
    prepared = _prepare_atlas(atlas, dtype=target_dtype, device=dev)
    return fixed_g, prepared


def atlas_label_embedding(B, atlas, gpu_float32=None, device=None):
    """GPU equivalent of cluster.spectral_atlas_label steps 2-5.

    B: (m, n) float similarity matrix (rows = atlas sample, columns =
    input fibers), as produced by _rectangular_similarity_matrix. May be
    a numpy array (uploaded here) or a float torch tensor already
    on the device (the fused path - avoids a round trip over PCIe).
    Returns (embed, cluster_idx, dist, row_sum, B_col_sums) where
    row_sum and B_col_sums feed _format_output_polydata.
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")
    _memory.disable_tf32()
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(gpu_float32=gpu_float32)
    prepared = _prepare_atlas(atlas, dtype=target_dtype, device=dev)
    embed, rows, columns, labels, distances = _atlas_embedding_block(
        B, atlas, prepared, device=dev, dtype=target_dtype)
    return embed, labels, distances, numpy.concatenate((atlas.row_sum_1, rows)), columns


def _prepare_atlas(atlas, dtype=None, device=None):
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(dtype=dtype)
    count = atlas.number_of_eigenvectors + 1
    if not numpy.isfinite(atlas.centroids).all():
        raise ValueError('array must not contain infs or NaNs')
    return tuple(_as_gpu(a, dev, target_dtype) for a in (
        atlas.row_sum_matrix, atlas.e_vec[:, -count:],
        numpy.divide(1., atlas.e_val[-count:]), atlas.e_vec_norm[-count:],
        numpy.sqrt(numpy.divide(1., atlas.row_sum_1)), atlas.centroids))


def _nearest_centroids(embed, centroids):
    from . import distance_kernel

    if (distance_kernel.triton is not None and embed.is_cuda and centroids.is_cuda
            and embed.device == centroids.device
            and embed.dtype == centroids.dtype
            and embed.dtype in (torch.float64, torch.float32)
            and centroids.ndim == 2 and centroids.shape[0] > 0
            and embed.shape[1] == centroids.shape[1]
            and 1 <= embed.shape[1] <= 32
            and embed.is_contiguous() and centroids.is_contiguous()):
        return distance_kernel.nearest_centroids(embed, centroids)
    distances = torch.cdist(embed, centroids, compute_mode='donot_use_mm_for_euclid_dist')
    return distances.min(1)


def _atlas_embedding_block_gpu(B, prepared, in_place=False, device=None, dtype=None):
    """Normalize, embed and label one block entirely on the target device."""
    rm, Eg, recip, norm, dhat_a, centroids = prepared
    dev = _resolve_device(device) if device is not None else rm.device
    target_dtype = dtype if dtype is not None else rm.dtype
    Bg = B.to(device=dev, dtype=target_dtype) if torch.is_tensor(B) else _as_gpu(B, dev, target_dtype)
    row_sum_2 = Bg.sum(0) + rm @ Bg
    dhat_b = torch.sqrt(torch.reciprocal(torch.where(row_sum_2 <= 0, .1, row_sum_2)))
    Bg, b_col_sums = embedding_kernel.normalized_similarities(
        Bg, dhat_a, dhat_b, in_place=in_place, return_col_sums=True)
    V = ((Bg.t() @ Eg) * recip[None, :]) / norm[None, :]
    embed = V[:, :-1].flip(1) / V[:, -1:]
    del Bg
    # Direct differences avoid cancellation from the squared-norm GEMM formula.
    # min chooses the first centroid on a tie, matching scipy.cluster.vq.vq.
    distances, labels = _nearest_centroids(embed, centroids)
    return embed, row_sum_2, b_col_sums, labels, distances


def _unpack_atlas_results(embed, row_sum_2, b_col_sums, labels, distances):
    """Compact device-to-host transfer for results, with host validation."""
    if embed.dtype == torch.float64 and embed.device.type != 'mps':
        host = torch.cat((embed, row_sum_2[:, None], b_col_sums[:, None],
                          labels[:, None].to(torch.float64), distances[:, None]), dim=1).cpu().numpy()
        embed_out = host[:, :-4].copy()
        rows = host[:, -4].copy()
        b_col_out = host[:, -3].copy()
        labels_out = host[:, -2].astype(numpy.int32)
        distances_out = host[:, -1].copy()
    else:
        host = torch.cat((embed, row_sum_2[:, None], b_col_sums[:, None],
                          distances[:, None]), dim=1).cpu().numpy()
        labels_out = labels.cpu().numpy().astype(numpy.int32)
        embed_out = host[:, :-3].copy()
        rows = host[:, -3].copy()
        b_col_out = host[:, -2].copy()
        distances_out = host[:, -1].copy()
    if numpy.any(rows <= 0):
        print(f"<{__name__}> Warning: negative row sum approximations:",
              numpy.count_nonzero(rows <= 0))
        rows[rows <= 0] = 0.1
    if not numpy.isfinite(embed_out).all():
        raise ValueError('array must not contain infs or NaNs')
    return embed_out, rows, b_col_out, labels_out, distances_out


def _atlas_embedding_block(B, atlas, prepared, device=None, dtype=None):
    """Normalize, embed and label on target device; copy only compact results to host."""
    return _unpack_atlas_results(
        *_atlas_embedding_block_gpu(B, prepared, in_place=False, device=device, dtype=dtype))


@SmallPages()
def atlas_label_embedding_blocks(blocks, atlas, number_fibers, gpu_float32=None, device=None, prepared=None):
    """Embed each input block without retaining the full similarity or V matrices."""
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")
    _memory.disable_tf32()
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(gpu_float32=gpu_float32)
    if prepared is None:
        prepared = _prepare_atlas(atlas, dtype=target_dtype, device=dev)
    embed_g = torch.empty((number_fibers, atlas.number_of_eigenvectors), dtype=target_dtype, device=dev)
    rows_g = torch.empty(number_fibers, dtype=target_dtype, device=dev)
    columns_g = torch.empty(number_fibers, dtype=target_dtype, device=dev)
    labels_g = torch.empty(number_fibers, dtype=torch.int64, device=dev)
    distances_g = torch.empty(number_fibers, dtype=target_dtype, device=dev)
    for start, block in blocks:
        end = start + block.shape[1]
        e, r, b, idx, dist = _atlas_embedding_block_gpu(
            block, prepared, in_place=True, device=dev, dtype=target_dtype)
        embed_g[start:end], rows_g[start:end], columns_g[start:end] = e, r, b
        labels_g[start:end], distances_g[start:end] = idx, dist
        del block
    embed, rows, columns, labels, distances = _unpack_atlas_results(
        embed_g, rows_g, columns_g, labels_g, distances_g)
    return embed, labels, distances, numpy.concatenate((atlas.row_sum_1, rows)), columns


def _kmeans_init_rng(seed):
    """Random source for k-means init, matching scipy's ``check_random_state``."""
    if seed is None:
        # Same object scipy.cluster.vq.kmeans2 uses when no seed is passed, so a
        # caller's numpy.random.seed(n) controls CPU and GPU init identically.
        return numpy.random.mtrand._rand
    if isinstance(seed, (numpy.random.RandomState, numpy.random.Generator)):
        return seed
    return numpy.random.RandomState(seed)


@SmallPages()
def kmeans2(data, k, n_iter=10, gpu_float32=None, device=None, init_centroids=None, seed=None):
    """GPU-accelerated K-means matching ``scipy.cluster.vq.kmeans2(..., minit='points')`` semantics.

    Initial points are drawn like scipy's ``minit='points'``: with ``seed=None``
    they come from NumPy's global ``RandomState``, so ``numpy.random.seed(n)``
    makes CPU and GPU runs pick the same initial centroids. An int ``seed`` uses
    ``numpy.random.RandomState(seed)``; a ``RandomState``/``Generator`` is used
    as is. Centroid sums are accumulated on the host in observation order
    (CUDA ``index_add_`` is nondeterministic), so seeded runs are reproducible.
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU linalg backend.")
    if int(n_iter) < 1:
        raise ValueError(f"Invalid n_iter ({n_iter}), must be a positive integer.")

    data_np = numpy.asarray(data)
    if data_np.ndim != 2:
        raise ValueError(f"Expected 2D input array for kmeans2, got shape {data_np.shape}")
    n_samples, n_dims = data_np.shape
    k_int = int(k)
    if k_int < 1 or n_samples < 1:
        raise ValueError("kmeans2 requires at least 1 sample and 1 cluster.")
    if init_centroids is None and k_int > n_samples:
        raise ValueError(f"Cannot sample {k_int} initial centroids from {n_samples} samples.")
    if not numpy.isfinite(data_np).all():
        raise ValueError("Input data to kmeans2 must not contain NaNs or Infs.")

    _memory.disable_tf32()
    dev = _resolve_device(device)
    target_dtype = _resolve_dtype(gpu_float32=gpu_float32)

    if init_centroids is not None:
        init_np = numpy.asarray(init_centroids)
        if init_np.shape != (k_int, n_dims):
            raise ValueError(f"Expected init_centroids shape {(k_int, n_dims)}, got {init_np.shape}")
    else:
        indices = _kmeans_init_rng(seed).choice(n_samples, size=k_int, replace=False)
        init_np = data_np[indices]

    data_g = _as_gpu(data_np, dev, target_dtype)
    centroids_g = _as_gpu(init_np, dev, target_dtype)
    labels_g = torch.empty(n_samples, dtype=torch.int64, device=dev)
    # Host copy of the exact device values (after any float32 cast), one
    # contiguous column per dimension for the deterministic centroid sums.
    data_cols = numpy.ascontiguousarray(data_g.cpu().numpy().astype(numpy.float64).T)

    tile_rows = n_samples
    for _ in range(int(n_iter)):
        s = 0
        while s < n_samples:
            e = min(s + tile_rows, n_samples)
            try:
                _, idx_blk = _nearest_centroids(data_g[s:e].contiguous(), centroids_g)
                labels_g[s:e] = idx_blk
                del idx_blk
            except Exception as exc:
                if not _memory.is_gpu_oom(exc) or (e - s) == 1:
                    raise
                _memory.empty_cache(dev)
                tile_rows = max(1, (e - s) // 2)
                continue
            s = e

        # Deterministic centroid update: sequential float64 sums in observation
        # order, like scipy's update_cluster_means.
        labels_np = labels_g.cpu().numpy()
        counts_np = numpy.bincount(labels_np, minlength=k_int)
        has_members_np = counts_np > 0
        sums_np = numpy.empty((k_int, n_dims), dtype=numpy.float64)
        for j in range(n_dims):
            sums_np[:, j] = numpy.bincount(labels_np, weights=data_cols[j], minlength=k_int)
        means_np = sums_np[has_members_np] / counts_np[has_members_np, None]
        has_members = torch.from_numpy(has_members_np).to(dev)
        new_centroids = centroids_g.clone()
        new_centroids[has_members] = _as_gpu(means_np, dev, target_dtype)
        if not bool(has_members_np.all()):
            warnings.warn(
                "One of the clusters is empty. Re-run kmeans with a different initialization.",
                UserWarning, stacklevel=2,
            )
        centroids_g = new_centroids

    return (
        centroids_g.cpu().numpy().astype(numpy.float64, copy=False),
        labels_g.cpu().numpy().astype(numpy.int32, copy=False),
    )
