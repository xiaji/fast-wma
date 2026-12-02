# -*- coding: utf-8 -*-

""" gpu.distance

GPU (torch) implementations of the whitematteranalysis fiber distance
and similarity matrices, numerically equivalent to the CPU code in
similarity.py and cluster.py.

The distance between one query fiber and all fibers of an array
(similarity.fiber_distance) is computed for a whole block of query
fibers at once as a broadcasted tensor operation:

    d2[b, j, p] = (fx_jp - qx_bp)^2 + (fy_jp - qy_bp)^2 + (fz_jp - qz_bp)^2

followed by the per-point threshold of similarity.py:115-119 and one of
the four point-axis reductions of similarity.py:121-147. The forward /
reversed fiber variants and the bilateral (x mirrored) variants are
combined with element-wise minimum (maximum for StrictSimilarity),
matching similarity.py:34-56.

With the default float64 precision the results match the CPU within
~1e-12 relative error (the only difference is floating point summation
order over the fiber points). float32 can be selected with
WMA_GPU_FLOAT32=1 as a fast, lower precision mode.

"""

import numpy

from .config import get_device, float32_enabled, config

try:
    import torch
except ImportError:  # allow import of this module without torch
    torch = None

from . import fiber_tensors, distance_kernel, _memory

# Methods with a GPU implementation. Landmarks/Frechet/Mean_shape stay
# on the CPU path (see gpu.distance_supported).
SUPPORTED_DISTANCE_METHODS = fiber_tensors.SUPPORTED_DISTANCE_METHODS
distance_supported = fiber_tensors.distance_supported


def _pointwise_squared_distance(q, f):
    """(b, P, 3) queries vs (m, P, 3) fixed -> (b, m, P) squared distances.

    Follows the component-wise operation order of
    similarity.py:_fiber_distance_internal_use so that float64 results
    agree bit-for-bit up to the reduction over points.
    """

    qx = q[:, :, 0].unsqueeze(1)
    qy = q[:, :, 1].unsqueeze(1)
    qz = q[:, :, 2].unsqueeze(1)
    fx = f[:, :, 0].unsqueeze(0)
    fy = f[:, :, 1].unsqueeze(0)
    fz = f[:, :, 2].unsqueeze(0)

    dx = fx - qx
    dx = dx.mul_(dx)
    dy = fy - qy
    dy = dy.mul_(dy)
    dx.add_(dy)
    torch.sub(fz, qz, out=dy)
    dy.square_()
    return dx.add_(dy)


def _reduce_points(d2, distance_method, threshold, sigmasq, points_per_fiber):
    """Reduce (b, m, P) squared pointwise distances to (b, m) fiber
    distances, exactly mirroring similarity.py:115-147."""

    if distance_method == 'Hausdorff':
        # Clipping is monotone; apply it to the reduced matrix.
        d = d2.amax(-1)
        if threshold:
            d.sub_(threshold * threshold).clamp_min_(0.0)
        return d

    if threshold:
        # threshold is applied to the squared pointwise distances,
        # before the reduction over points (similarity.py:115-119).
        d2.sub_(threshold * threshold).clamp_min_(0.0)

    if distance_method == 'Mean':
        # mean euclidean point distance, squared for consistency
        d = d2.sqrt_().sum(-1).div_(float(points_per_fiber)).square_()
    elif distance_method == 'MeanSquared':
        d = d2.sum(-1).div_(float(points_per_fiber))
    elif distance_method == 'StrictSimilarity':
        # product of per-point similarities (similarity.distance_to_similarity)
        d = d2.neg_().div_(sigmasq).exp_().prod(-1)
    else:
        raise ValueError(f"Unsupported distance method for GPU: {distance_method}")

    return d


def _resolve_device(device=None):
    if device is None:
        return get_device()
    return device if hasattr(device, 'type') else torch.device(device)


def _fiber_block_distances(q, f, threshold, distance_method, sigmasq, bilateral=False,
                           similarity_sigmasq=None):
    """One block of query fibers vs all fixed fibers, both directions,
    (b, m) result. Matches similarity.fiber_distance, including bilateral mode."""

    points_per_fiber = q.shape[1]
    if (distance_kernel.triton is not None and q.is_cuda
            and q.dtype == f.dtype and q.dtype in (torch.float64, torch.float32)
            and q.is_contiguous() and f.is_contiguous()
            and 1 <= points_per_fiber <= 64
            and distance_method in SUPPORTED_DISTANCE_METHODS
            and (distance_method != 'StrictSimilarity' or sigmasq > 0)
            and (similarity_sigmasq is None or similarity_sigmasq > 0)):
        return distance_kernel.fiber_distances(q, f, threshold, distance_method, bilateral, sigmasq,
                                               similarity_sigmasq)
    fwd = _reduce_points(_pointwise_squared_distance(q, f),
                         distance_method, threshold, sigmasq, points_per_fiber)
    rev = _reduce_points(_pointwise_squared_distance(q.flip(1), f),
                         distance_method, threshold, sigmasq, points_per_fiber)

    combine = torch.maximum if distance_method == 'StrictSimilarity' else torch.minimum
    distances = combine(fwd, rev)
    del fwd, rev
    if bilateral:
        reflected = q.clone()
        reflected[:, :, 0] = -reflected[:, :, 0]
        other = _fiber_block_distances(reflected, f, threshold, distance_method, sigmasq)
        distances = combine(distances, other)
    if similarity_sigmasq is not None:
        distances.neg_().div_(similarity_sigmasq).exp_()
    return distances


def _choose_tile_rows(n, m, points_per_fiber, dtype, device, override=None,
                      triton_2d=False):
    """Pick the number of query fibers per tile from the free VRAM."""

    if override:
        return max(1, int(override))
    override = config.tile_rows
    if override:
        return max(1, int(override))

    itemsize = 8 if dtype == torch.float64 else 4
    if triton_2d:
        # Fused 2D Triton kernel avoids (b, m, P) temporaries.
        bytes_per_query_fiber = m * itemsize * 3
    else:
        # a handful of (b, m, P) temporaries are alive at once
        bytes_per_query_fiber = m * points_per_fiber * itemsize * 6
    free_bytes = _memory.effective_free_vram(device)
    budget = max(256 << 20, int(free_bytes * 0.55))
    tile_rows = int(budget // max(1, bytes_per_query_fiber))
    return max(16, min(tile_rows, 16384, n))


def _cpu_fallback_batch_rows(m, points_per_fiber):
    return max(1, (16 << 20) // max(8, m * points_per_fiber * 8 * 12))


def _warn_cpu_fallback(api_name, start, total):
    print(f"<{__name__}> GPU out of memory at tile size 1 in {api_name}; "
          f"falling back to bounded CPU batches for rows {start}:{total}")


def _distance_matrix(Xn, Xm, threshold, distance_method='Hausdorff',
                     bilateral=False, sigmasq=6400, gpu_float32=None,
                     tile_rows=None, verbose=False, similarity_sigmasq=None):
    """(n, P, 3) queries x (m, P, 3) fixed -> (n, m) distance matrix.

    Row i holds the distances from query fiber i to all fixed fibers,
    identical in layout to stacking similarity.fiber_distance rows.
    Runs on a single CUDA device (device 0 of the visible set, or the
    device bound by WMA_GPU_DEVICES).
    """

    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU distance backend.")

    _memory.disable_tf32()
    device = get_device()
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64
    out_dtype = numpy.float32 if dtype == torch.float32 else numpy.float64

    f = torch.as_tensor(Xm, dtype=dtype, device=device)
    n = Xn.shape[0]
    m = Xm.shape[0]
    out = numpy.empty((n, m), dtype=out_dtype)

    tr = _choose_tile_rows(n, m, Xn.shape[1], dtype, device, override=tile_rows)
    if verbose:
        print(f"<{__name__}> GPU distance matrix {n} x {m}, "
              f"tile {tr}, dtype {dtype}, device {device}")

    s = 0
    while s < n:
        e = min(s + tr, n)
        oom = False
        try:
            q = torch.as_tensor(Xn[s:e], dtype=dtype, device=device)
            d = _fiber_block_distances(q, f, threshold, distance_method, sigmasq, bilateral,
                                       similarity_sigmasq=similarity_sigmasq)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            oom = True
        if oom:
            _memory.empty_cache(device)
            if e - s == 1:
                _warn_cpu_fallback('_distance_matrix', s, n)
                from .cpu_backend import _distance_matrix as cpu_distance_matrix
                batch_rows = _cpu_fallback_batch_rows(m, Xn.shape[1])
                cpu_dtype = numpy.float64 if out_dtype == numpy.float64 else out_dtype
                Xm_cpu = numpy.asarray(Xm, dtype=cpu_dtype)
                for b0 in range(s, n, batch_rows):
                    b1 = min(b0 + batch_rows, n)
                    dist = cpu_distance_matrix(
                        numpy.asarray(Xn[b0:b1], dtype=cpu_dtype), Xm_cpu,
                        threshold, distance_method=distance_method,
                        bilateral=bilateral, sigmasq=sigmasq,
                        number_of_jobs=1, tile_rows=batch_rows)
                    if similarity_sigmasq is not None:
                        dist = numpy.exp(-dist / similarity_sigmasq)
                    out[b0:b1] = dist
                break
            tr = max(1, (e - s) // 2)
            print(f"<{__name__}> GPU out of memory, retrying with tile size {tr}")
            continue

        out[s:e] = d.cpu().numpy()
        s = e

    del f
    return out


def pairwise_distance_matrix(input_polydata, threshold,
                             distance_method='Hausdorff', bilateral=False,
                             sigmasq=6400, points_per_fiber=15,
                             gpu_float32=None, tile_rows=None):
    """GPU equivalent of cluster._pairwise_distance_matrix (non-Frechet)."""

    X = fiber_tensors.polydata_to_numpy(input_polydata, points_per_fiber)
    return _distance_matrix(X, X, threshold, distance_method, bilateral,
                            sigmasq, gpu_float32, tile_rows)


def rectangular_distance_matrix(input_polydata_n, input_polydata_m, threshold,
                                distance_method='Hausdorff', bilateral=False,
                                sigmasq=6400, points_per_fiber=15,
                                gpu_float32=None, tile_rows=None):
    """GPU equivalent of cluster._rectangular_distance_matrix (non-Frechet).

    Returns the (n, m) matrix BEFORE the transpose that
    cluster._rectangular_distance_matrix applies to its result.
    """

    Xn = fiber_tensors.polydata_to_numpy(input_polydata_n, points_per_fiber)
    Xm = fiber_tensors.polydata_to_numpy(input_polydata_m, points_per_fiber)
    return _distance_matrix(Xn, Xm, threshold, distance_method, bilateral,
                            sigmasq, gpu_float32, tile_rows)


def pairwise_distance_matrix_from_fiber_array(fiber_array, threshold,
                                              distance_method='Hausdorff',
                                              bilateral=False, sigmasq=6400,
                                              gpu_float32=None, tile_rows=None):
    """Pairwise matrix from an already converted fibers.FiberArray
    (used by filter.smooth / anisotropic_smooth / laplacian_of_gaussian
    which need custom points_per_fiber)."""

    X = fiber_tensors.fiber_array_to_numpy(fiber_array)
    return _distance_matrix(X, X, threshold, distance_method, bilateral,
                            sigmasq, gpu_float32, tile_rows)


def distance_matrix_from_arrays(Xn, Xm, threshold, distance_method='Hausdorff',
                                bilateral=False, sigmasq=6400,
                                gpu_float32=None, tile_rows=None):
    """Pairwise matrix from raw (n, P, 3) float numpy arrays."""

    return _distance_matrix(Xn, Xm, threshold, distance_method, bilateral,
                            sigmasq, gpu_float32, tile_rows)


def nearest_neighbor_distances_from_fiber_array(fiber_array, k=3,
                                                distance_method='Mean',
                                                gpu_float32=None,
                                                tile_rows=None):
    """Mean distance to the *k* nearest non-self neighbors per fiber on GPU.

    Uses tiled GPU top-k reductions so the full (N, N) pairwise distance matrix
    is never materialized on host RAM. Matches filter._mean_nearest_neighbor_distance.
    """

    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU distance backend.")

    _memory.disable_tf32()
    X = fiber_tensors.fiber_array_to_numpy(fiber_array)
    n = X.shape[0]
    if n == 0:
        return numpy.empty(0, dtype=numpy.float64)
    if n == 1:
        return numpy.full(1, numpy.inf, dtype=numpy.float64)

    count = min(int(k), n - 1)
    topk_k = min(count + 1, n)
    device = get_device()
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64
    out = numpy.empty(n, dtype=numpy.float64)

    f = torch.as_tensor(X, dtype=dtype, device=device)
    tr = _choose_tile_rows(n, n, X.shape[1], dtype, device, override=tile_rows)
    s = 0
    while s < n:
        e = min(s + tr, n)
        oom = False
        try:
            q = torch.as_tensor(X[s:e], dtype=dtype, device=device)
            d = _fiber_block_distances(q, f, 0, distance_method, 6400)
            vals = torch.topk(d, k=topk_k, dim=1, largest=False, sorted=True).values
            neighbors = vals[:, 1:].cpu().numpy()
            if count == 3:
                # Finish in NumPy for exact IEEE division (PyTorch CUDA / 3.0 multiplies by reciprocal).
                row_means = numpy.asarray(
                    (neighbors[:, 0] + neighbors[:, 1]) + neighbors[:, 2],
                    dtype=numpy.float64) / 3.0
            else:
                row_means = neighbors.mean(axis=-1, dtype=numpy.float64)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            oom = True
        if oom:
            _memory.empty_cache(device)
            if e - s == 1:
                _warn_cpu_fallback('nearest_neighbor_distances_from_fiber_array', s, n)
                from .cpu_backend import _distance_matrix as cpu_distance_matrix
                batch_rows = _cpu_fallback_batch_rows(n, X.shape[1])
                X_cpu = numpy.asarray(X, dtype=numpy.float64 if dtype == torch.float64 else numpy.float32)
                for b0 in range(s, n, batch_rows):
                    b1 = min(b0 + batch_rows, n)
                    distances = cpu_distance_matrix(
                        X_cpu[b0:b1], X_cpu, 0, distance_method=distance_method,
                        number_of_jobs=1, tile_rows=batch_rows)
                    nearest = numpy.partition(distances, count, axis=-1)[..., :count + 1]
                    nearest.sort(axis=-1)
                    nb = nearest[..., 1:]
                    if count == 3:
                        out[b0:b1] = numpy.asarray(
                            (nb[:, 0] + nb[:, 1]) + nb[:, 2],
                            dtype=numpy.float64) / 3.0
                    else:
                        out[b0:b1] = nb.mean(axis=-1, dtype=numpy.float64)
                break
            tr = max(1, (e - s) // 2)
            continue

        out[s:e] = row_means
        s = e

    del f
    return out


def similarity_row_sums_from_arrays(X_queries, X_fixed, threshold,
                                    distance_method='Mean', bilateral=False,
                                    sigmasq=400., gpu_float32=None,
                                    tile_rows=None, sqrt_distance_sums=False,
                                    device=None):
    """Reduce query-to-reference similarities on the GPU, one query row at a time.

    This is for outlier scores, which need the sum across reference fibers but
    never need the full query-by-reference matrix. If requested, also return
    per-query sums of the square roots of the same Mean-distance values for the
    CLI's mean-distance log fields.
    """
    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU distance backend.")
    if sqrt_distance_sums and distance_method != 'Mean':
        raise ValueError("sqrt_distance_sums is only defined for Mean distance")

    X_queries = numpy.asarray(X_queries)
    X_fixed = numpy.asarray(X_fixed)
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64
    out_dtype = numpy.float32 if dtype == torch.float32 else numpy.float64
    similarity_sums = numpy.empty(X_queries.shape[0], dtype=out_dtype)
    distance_sums = (numpy.empty(X_queries.shape[0], dtype=out_dtype)
                     if sqrt_distance_sums else None)
    if X_queries.shape[0] == 0:
        return (similarity_sums, distance_sums) if sqrt_distance_sums else similarity_sums
    if X_fixed.shape[0] == 0:
        similarity_sums.fill(0.)
        if sqrt_distance_sums:
            distance_sums.fill(0.)
            return similarity_sums, distance_sums
        return similarity_sums

    if (not float32_enabled(gpu_float32) and config.cpu_fast_enabled()
            and X_queries.shape[0] * X_fixed.shape[0] < config.min_pair_work
            and tile_rows is None):
        from .cpu_backend import _distance_matrix as cpu_distance_matrix
        q_cpu = numpy.asarray(X_queries, dtype=numpy.float64)
        f_cpu = numpy.asarray(X_fixed, dtype=numpy.float64)
        distances = cpu_distance_matrix(
            q_cpu, f_cpu, threshold, distance_method=distance_method,
            bilateral=bilateral, sigmasq=sigmasq, number_of_jobs=1)
        similarity_sums = numpy.sum(numpy.exp(-distances / sigmasq), axis=1)
        if sqrt_distance_sums:
            distance_sums = numpy.sum(numpy.sqrt(distances), axis=1)
            return similarity_sums, distance_sums
        return similarity_sums

    _memory.disable_tf32()
    device = _resolve_device(device)
    fixed = torch.as_tensor(X_fixed, dtype=dtype, device=device)
    rows = _choose_tile_rows(X_queries.shape[0], X_fixed.shape[0],
                             X_queries.shape[1], dtype, device,
                             override=tile_rows)
    n_queries = X_queries.shape[0]
    start = 0
    while start < n_queries:
        end = min(start + rows, n_queries)
        oom = False
        try:
            queries = torch.as_tensor(X_queries[start:end], dtype=dtype, device=device)
            if (distance_kernel.triton is not None and queries.is_cuda and fixed.is_cuda
                    and dtype in (torch.float64, torch.float32)
                    and distance_method == 'Mean' and 1 <= queries.shape[1] <= 64
                    and sigmasq > 0 and queries.is_contiguous() and fixed.is_contiguous()):
                sim_sum, distance_sum = distance_kernel.similarity_row_sums(
                    queries, fixed, threshold, sigmasq,
                    bilateral=bilateral, sqrt_distance_sums=sqrt_distance_sums)
            elif not sqrt_distance_sums:
                similarities = _fiber_block_distances(
                    queries, fixed, threshold, distance_method, sigmasq, bilateral,
                    similarity_sigmasq=sigmasq)
                sim_sum = similarities.sum(dim=1)
            else:
                distances = _fiber_block_distances(
                    queries, fixed, threshold, distance_method, sigmasq, bilateral)
                similarities = torch.exp(-distances / sigmasq)
                sim_sum = similarities.sum(dim=1)
                distance_sum = distances.sqrt().sum(dim=1)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            oom = True
        if oom:
            _memory.empty_cache(device)
            if end - start == 1:
                _warn_cpu_fallback('similarity_row_sums_from_arrays', start, n_queries)
                from .cpu_backend import _distance_matrix as cpu_distance_matrix
                batch_rows = _cpu_fallback_batch_rows(X_fixed.shape[0], X_queries.shape[1])
                cpu_dtype = numpy.float64 if out_dtype == numpy.float64 else out_dtype
                f_cpu = numpy.asarray(X_fixed, dtype=cpu_dtype)
                for b0 in range(start, n_queries, batch_rows):
                    b1 = min(b0 + batch_rows, n_queries)
                    distances = cpu_distance_matrix(
                        numpy.asarray(X_queries[b0:b1], dtype=cpu_dtype), f_cpu,
                        threshold,
                        distance_method=distance_method,
                        bilateral=bilateral, sigmasq=sigmasq,
                        number_of_jobs=1, tile_rows=batch_rows)
                    similarity_sums[b0:b1] = numpy.sum(
                        numpy.exp(-distances / sigmasq), axis=1)
                    if sqrt_distance_sums:
                        distance_sums[b0:b1] = numpy.sum(numpy.sqrt(distances), axis=1)
                break
            rows = max(1, (end - start) // 2)
            continue

        similarity_sums[start:end] = sim_sum.cpu().numpy()
        if sqrt_distance_sums:
            distance_sums[start:end] = distance_sum.cpu().numpy()
        start = end

    del fixed
    return (similarity_sums, distance_sums) if sqrt_distance_sums else similarity_sums


def refine_outlier_probabilities_from_arrays(X_subject, X_atlas,
                                             total_subject, total_atlas,
                                             std_threshold, sigmasq=400.,
                                             bilateral=False, gpu_float32=None,
                                             tile_rows=None,
                                             distance_method='Mean'):
    """Recompute near-cutoff outlier probabilities with CPU/NumPy arithmetic.

    Float64 distance, exponential, and reduction operations can differ from
    NumPy by a few ULPs. Those tiny differences can flip a strict rejection
    when a subject score is at the atlas-derived cutoff. Keep the fast GPU
    values when every score is safely away from the cutoff; otherwise recompute
    atlas rows and only candidate subject rows with the selected CPU metric and
    NumPy reductions.

    Float32 is an explicitly approximate mode and intentionally skips this
    refinement. The returned boolean says whether CPU refinement ran.
    """
    total_subject = numpy.asarray(total_subject)
    total_atlas = numpy.asarray(total_atlas)
    if float32_enabled(gpu_float32):
        return total_subject, total_atlas, False

    mean_atlas = numpy.mean(total_atlas)
    std_atlas = numpy.std(total_atlas)
    cutoff = mean_atlas - std_threshold * std_atlas
    band = max(64. * numpy.finfo(numpy.float64).eps,
               4e-13 * max(1.0, abs(mean_atlas), abs(std_atlas))) * (1. + abs(std_threshold))
    candidates = numpy.flatnonzero(numpy.isfinite(total_subject) &
                                   (numpy.abs(total_subject - cutoff) <= band))
    if candidates.size == 0 or len(X_atlas) == 0:
        return total_subject, total_atlas, False

    from .cpu_backend import _distance_matrix as cpu_distance_matrix
    from ..similarity import distance_to_similarity

    n_atlas = len(X_atlas)
    # Bound CPU distance temporaries as well as the returned matrix.
    bytes_per_row = n_atlas * X_atlas.shape[1] * 8 * 12
    rows = max(1, min(len(X_atlas), (16 << 20) // max(8, bytes_per_row)))
    if tile_rows is not None:
        rows = max(1, min(rows, int(tile_rows)))

    exact_atlas = numpy.empty(n_atlas, dtype=numpy.float64)
    for start in range(0, n_atlas, rows):
        end = min(start + rows, n_atlas)
        distances = cpu_distance_matrix(
            X_atlas[start:end], X_atlas, 0., distance_method=distance_method,
            bilateral=bilateral, sigmasq=sigmasq,
            number_of_jobs=1, tile_rows=rows)
        similarities = distance_to_similarity(distances, sigmasq)
        exact_atlas[start:end] = (numpy.sum(similarities, axis=1) - 1.) / n_atlas

    exact_subject = total_subject.astype(numpy.float64, copy=True)
    for start in range(0, candidates.size, rows):
        selected = candidates[start:start + rows]
        distances = cpu_distance_matrix(
            X_subject[selected], X_atlas, 0., distance_method=distance_method,
            bilateral=bilateral, sigmasq=sigmasq,
            number_of_jobs=1, tile_rows=rows)
        # The old subject path transposes atlas x subject before summing.
        similarities = distance_to_similarity(distances.T, sigmasq)
        exact_subject[selected] = numpy.sum(similarities, axis=0) / n_atlas
    return exact_subject, exact_atlas, True


def pairwise_similarity_matrix(input_polydata, threshold, sigma,
                               distance_method='Hausdorff', bilateral=False,
                               sigmasq=6400, points_per_fiber=15,
                               gpu_float32=None, tile_rows=None):
    """GPU equivalent of cluster._pairwise_similarity_matrix (non-Frechet).

    For StrictSimilarity the "similarities" are the distances themselves,
    exactly as in the CPU implementation.
    """

    X = fiber_tensors.polydata_to_numpy(input_polydata, points_per_fiber)
    sim_sigmasq = sigma * sigma if distance_method != 'StrictSimilarity' else None
    return _distance_matrix(X, X, threshold, distance_method, bilateral,
                            sigmasq, gpu_float32, tile_rows,
                            similarity_sigmasq=sim_sigmasq)


def rectangular_similarity_matrix(input_polydata_n, input_polydata_m, threshold,
                                  sigma, distance_method='Hausdorff',
                                  bilateral=False, gpu_float32=None,
                                  tile_rows=None):
    """GPU equivalent of cluster._rectangular_similarity_matrix
    (non-Frechet). Returns the (n, m) matrix BEFORE the transpose that
    cluster._rectangular_similarity_matrix applies to its result.
    """

    Xn = fiber_tensors.polydata_to_numpy(input_polydata_n, 15)
    Xm = fiber_tensors.polydata_to_numpy(input_polydata_m, 15)
    sim_sigmasq = sigma * sigma if distance_method != 'StrictSimilarity' else None
    return _distance_matrix(Xn, Xm, threshold, distance_method, bilateral,
                            gpu_float32=gpu_float32, tile_rows=tile_rows,
                            similarity_sigmasq=sim_sigmasq)


def rectangular_similarity_tensor(input_polydata_n, input_polydata_m, threshold,
                                  sigma, distance_method='Hausdorff',
                                  bilateral=False, sigmasq=6400,
                                  points_per_fiber=15,
                                  gpu_float32=None, tile_rows=None):
    """(m, n) similarity matrix kept ON THE GPU as a float64 torch
    tensor (transposed view of the (n, m) kernel output). The Gaussian
    kernel exp(-d/sigma^2) is applied on the GPU, so the potentially
    large matrix never crosses PCIe. Used by the fused atlas-labeling
    path in gpu.linalg.atlas_label_embedding."""

    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU distance backend.")

    _memory.disable_tf32()
    device = get_device()
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64

    Xn = fiber_tensors.polydata_to_numpy(input_polydata_n, points_per_fiber)
    Xm = fiber_tensors.polydata_to_numpy(input_polydata_m, points_per_fiber)
    n = Xn.shape[0]

    f = torch.as_tensor(Xm, dtype=dtype, device=device)
    out = torch.empty((n, Xm.shape[0]), dtype=dtype, device=device)

    tr = _choose_tile_rows(n, Xm.shape[0], Xn.shape[1], dtype, device,
                           override=tile_rows)
    s = 0
    while s < n:
        e = min(s + tr, n)
        oom = False
        try:
            q = torch.as_tensor(Xn[s:e], dtype=dtype, device=device)
            d = _fiber_block_distances(q, f, threshold, distance_method, sigmasq, bilateral,
                similarity_sigmasq=sigma * sigma if distance_method != 'StrictSimilarity' else None)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            if e - s == 1:
                raise
            oom = True
        if oom:
            _memory.empty_cache(device)
            tr = max(1, (e - s) // 2)
            print(f"<{__name__}> GPU out of memory, retrying with tile size {tr}")
            continue
        out[s:e] = d
        s = e

    del f
    return out.t()


def _iter_rectangular_similarity_arrays(queries, fixed, threshold,
                                        sigma, distance_method='Hausdorff', bilateral=False,
                                        sigmasq=6400, gpu_float32=None, tile_rows=None,
                                        device=None):
    """Yield (start, (atlas_sample, input_block)) GPU similarity blocks from fiber arrays."""
    _memory.disable_tf32()
    device = _resolve_device(device)
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64
    points_per_fiber = queries.shape[1]
    if torch.is_tensor(fixed) and fixed.device == device and fixed.dtype == dtype:
        pass
    else:
        fixed = torch.as_tensor(fixed, dtype=dtype, device=device)
    triton_2d = (distance_kernel.triton is not None
                 and fixed.is_cuda
                 and dtype in (torch.float64, torch.float32)
                 and 1 <= points_per_fiber <= 64
                 and distance_method in SUPPORTED_DISTANCE_METHODS
                 and sigmasq > 0 and sigma > 0)
    rows = _choose_tile_rows(len(queries), len(fixed), points_per_fiber,
                             dtype, device, override=tile_rows,
                             triton_2d=triton_2d)
    queries_t = torch.from_numpy(numpy.ascontiguousarray(queries)).to(dtype=dtype)
    if queries_t.shape[0] > 0 and device.type == 'cuda':
        queries_t = queries_t.pin_memory()
    start = 0
    while start < len(queries_t):
        end = min(start + rows, len(queries_t))
        oom = False
        try:
            block = _similarity_tensor_block(queries_t[start:end], fixed, threshold,
                                             sigma, distance_method, bilateral, sigmasq)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            if end - start == 1:
                raise
            oom = True
        if oom:
            rows = max(1, (end - start) // 2)
            _memory.empty_cache(device)
            continue
        yield start, block.t()
        del block
        start = end


def iter_rectangular_similarity(input_polydata_n, input_polydata_m, threshold,
                                sigma, distance_method='Hausdorff', bilateral=False,
                                sigmasq=6400, points_per_fiber=15,
                                gpu_float32=None, tile_rows=None, device=None):
    """Yield (start, (atlas_sample, input_block)) GPU similarity blocks."""
    queries = fiber_tensors.polydata_to_numpy(input_polydata_n, points_per_fiber)
    fixed = fiber_tensors.polydata_to_numpy(input_polydata_m, points_per_fiber)
    yield from _iter_rectangular_similarity_arrays(
        queries, fixed, threshold, sigma, distance_method=distance_method,
        bilateral=bilateral, sigmasq=sigmasq, gpu_float32=gpu_float32,
        tile_rows=tile_rows, device=device)


def _similarity_tensor_block(queries, fixed, threshold, sigma, method, bilateral, sigmasq):
    if torch.is_tensor(queries):
        queries = queries.to(device=fixed.device, dtype=fixed.dtype,
                             non_blocking=(fixed.device.type == 'cuda'))
    else:
        queries = torch.as_tensor(queries, dtype=fixed.dtype, device=fixed.device)
    return _fiber_block_distances(queries, fixed, threshold, method, sigmasq, bilateral,
        similarity_sigmasq=sigma * sigma if method != 'StrictSimilarity' else None)


def total_similarity_matrix_strict(X_queries, X_fixed, reflect_mask, threshold,
                                   sigmasq, gpu_float32=None, tile_rows=None, row_sum=False):
    """StrictSimilarity matrix used by laterality.

    Row i is the StrictSimilarity of query fiber i (x-reflected first when
    reflect_mask[i] is True) to every fiber of X_fixed. Mirrors
    similarity.total_similarity_for_laterality.
    row_sum=True reduces each CPU-transferred tile immediately with NumPy,
    avoiding a full host matrix without changing the reduction order.
    """

    if torch is None:
        raise RuntimeError("torch is not available, cannot use the GPU distance backend.")

    _memory.disable_tf32()
    device = get_device()
    dtype = torch.float32 if float32_enabled(gpu_float32) else torch.float64
    out_dtype = numpy.float32 if dtype == torch.float32 else numpy.float64

    f = torch.as_tensor(X_fixed, dtype=dtype, device=device)
    q_all = torch.as_tensor(X_queries, dtype=dtype)
    reflect_mask = numpy.asarray(reflect_mask, dtype=bool)
    mask_gpu = torch.as_tensor(reflect_mask, dtype=torch.bool, device=device)

    out = numpy.empty(X_queries.shape[0] if row_sum else (X_queries.shape[0], X_fixed.shape[0]), dtype=out_dtype)
    n = X_queries.shape[0]
    m = X_fixed.shape[0]
    tr = _choose_tile_rows(n, m, X_queries.shape[1], dtype,
                           device, override=tile_rows)

    s = 0
    while s < n:
        e = min(s + tr, n)
        oom = False
        try:
            q = q_all[s:e].to(device=device, dtype=dtype)
            sign = torch.where(mask_gpu[s:e], -1.0, 1.0).to(dtype=dtype)
            if q.device.type == 'cpu':
                q = q.clone()
            q[:, :, 0] *= sign[:, None]
            sim = _fiber_block_distances(q, f, threshold, 'StrictSimilarity',
                                         sigmasq)
        except Exception as exc:
            if not _memory.is_gpu_oom(exc):
                raise
            oom = True
        if oom:
            _memory.empty_cache(device)
            if e - s == 1:
                _warn_cpu_fallback('total_similarity_matrix_strict', s, n)
                from .cpu_backend import _distance_matrix as cpu_distance_matrix
                batch_rows = _cpu_fallback_batch_rows(m, X_queries.shape[1])
                cpu_dtype = numpy.float64 if out_dtype == numpy.float64 else out_dtype
                f_cpu = numpy.asarray(X_fixed, dtype=cpu_dtype)
                for b0 in range(s, n, batch_rows):
                    b1 = min(b0 + batch_rows, n)
                    q_batch = numpy.asarray(X_queries[b0:b1], dtype=cpu_dtype)
                    batch_mask = reflect_mask[b0:b1]
                    if batch_mask.any():
                        q_batch = numpy.array(q_batch, dtype=cpu_dtype, copy=True)
                        q_batch[batch_mask, :, 0] *= -1.0
                    values = cpu_distance_matrix(
                        q_batch, f_cpu, threshold,
                        distance_method='StrictSimilarity',
                        sigmasq=sigmasq, number_of_jobs=1, tile_rows=batch_rows)
                    if out_dtype == numpy.float32:
                        values = values.astype(numpy.float32, copy=False)
                    out[b0:b1] = values.sum(1) if row_sum else values
                break
            tr = max(1, (e - s) // 2)
            continue
        values = sim.cpu().numpy()
        out[s:e] = values.sum(1) if row_sum else values
        s = e

    return out
