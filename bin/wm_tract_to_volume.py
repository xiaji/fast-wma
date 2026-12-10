#!/usr/bin/env python

import argparse
import os
import nibabel
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import numpy

try:
    import whitematteranalysis as wma
except Exception:
    print("Error importing white matter analysis package\n")
    raise


def _extract_line_vertex_ids(inpd):
    """Return flat int64 vertex indices visited across all polyline cells of ``inpd``."""
    if inpd is None or inpd.GetNumberOfLines() == 0 or inpd.GetPoints() is None:
        return numpy.empty(0, dtype=numpy.int64)
    lines = inpd.GetLines()
    if hasattr(lines, 'GetConnectivityArray') and lines.GetConnectivityArray() is not None:
        return numpy.asarray(vtk_to_numpy(lines.GetConnectivityArray()), dtype=numpy.int64)
    raw = numpy.asarray(vtk_to_numpy(lines.GetData()), dtype=numpy.int64)
    out = []
    pos = 0
    n_raw = raw.size
    while pos < n_raw:
        cnt = int(raw[pos])
        out.append(raw[pos + 1:pos + 1 + cnt])
        pos += 1 + cnt
    return numpy.concatenate(out) if out else numpy.empty(0, dtype=numpy.int64)


def _bin_points_to_volume(points_xyz, volume_shape, volume_inverse_affine,
                          weights=None, point_kind='points'):
    """Map (N, 3) RAS points to nearest voxel indices and accumulate counts or weighted mean."""
    sx, sy, sz = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))
    n_vox = sx * sy * sz
    if points_xyz.shape[0] == 0 or n_vox == 0:
        return numpy.zeros(volume_shape, dtype=numpy.float64)

    inv_aff = numpy.asarray(volume_inverse_affine, dtype=numpy.float64)
    pts = numpy.asarray(points_xyz, dtype=numpy.float64)
    ijk = numpy.rint(pts @ inv_aff[:3, :3].T + inv_aff[:3, 3]).astype(numpy.int64)
    valid = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < sx)
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < sy)
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < sz)
    )
    skipped_points = int(ijk.shape[0] - numpy.count_nonzero(valid))
    if skipped_points:
        print(
            '<wm_tract_to_volume> skipped',
            skipped_points,
            f'{point_kind} outside reference volume bounds',
            volume_shape,
        )

    if not numpy.any(valid):
        return numpy.zeros(volume_shape, dtype=numpy.float64)

    ijk_v = ijk[valid]
    lin_idx = (ijk_v[:, 0] * sy + ijk_v[:, 1]) * sz + ijk_v[:, 2]
    counts = numpy.bincount(lin_idx, minlength=n_vox).astype(numpy.float64)

    if weights is not None:
        w_valid = numpy.asarray(weights, dtype=numpy.float64)[valid]
        sums = numpy.bincount(lin_idx, weights=w_valid, minlength=n_vox)
        grid_3d = numpy.divide(
            sums, counts, out=numpy.zeros(n_vox, dtype=numpy.float64), where=counts > 0
        ).reshape((sx, sy, sz))
    else:
        grid_3d = counts.reshape((sx, sy, sz))

    if len(volume_shape) == 3:
        return grid_3d
    extra_ones = (1,) * (len(volume_shape) - 3)
    out = numpy.empty(volume_shape, dtype=numpy.float64)
    out[...] = grid_3d.reshape((sx, sy, sz) + extra_ones)
    return out


def convert_cluster_to_volume_with_sz(inpd, volume, sampling_size=0.5, volume_inverse_affine=None):
    volume_shape = tuple(volume.shape)
    if volume_inverse_affine is None:
        volume_inverse_affine = numpy.linalg.inv(volume.affine)
    if inpd is None or inpd.GetNumberOfLines() == 0 or inpd.GetPoints() is None:
        return numpy.zeros(volume_shape, dtype=numpy.float64)

    resampler = vtk.vtkPolyDataPointSampler()
    resampler.GenerateEdgePointsOn()
    resampler.GenerateVertexPointsOff()
    resampler.GenerateInteriorPointsOff()
    resampler.GenerateVerticesOff()
    resampler.SetDistance(sampling_size)
    if vtk.vtkVersion().GetVTKMajorVersion() >= 6.0:
        resampler.SetInputData(inpd)
    else:
        resampler.SetInput(inpd)
    resampler.Update()

    sampled_pts_vtk = resampler.GetOutput().GetPoints()
    if sampled_pts_vtk is None or sampled_pts_vtk.GetNumberOfPoints() == 0:
        return numpy.zeros(volume_shape, dtype=numpy.float64)
    sampled_pts = vtk_to_numpy(sampled_pts_vtk.GetData())
    return _bin_points_to_volume(
        sampled_pts, volume_shape, volume_inverse_affine,
        weights=None, point_kind='sampled points',
    )


def convert_cluster_to_volume(inpd, volume, measure=None, volume_inverse_affine=None):
    volume_shape = tuple(volume.shape)
    if volume_inverse_affine is None:
        volume_inverse_affine = numpy.linalg.inv(volume.affine)

    label_array = None
    if measure is not None:
        label_array = inpd.GetPointData().GetArray(measure) if inpd is not None else None
        if label_array is None:
            print("Error: Check if the input measure (-m) is stored in the vtk file.")
            exit()

    vert_ids = _extract_line_vertex_ids(inpd)
    if vert_ids.size == 0:
        return numpy.zeros(volume_shape, dtype=numpy.float64)

    all_pts = vtk_to_numpy(inpd.GetPoints().GetData())
    line_pts = all_pts[vert_ids]
    weights = None
    if label_array is not None:
        raw_vals = vtk_to_numpy(label_array)
        if raw_vals.ndim > 1:
            raw_vals = raw_vals[:, 0]
        weights = raw_vals[vert_ids]

    return _bin_points_to_volume(
        line_pts, volume_shape, volume_inverse_affine,
        weights=weights, point_kind='points',
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert a fiber tract or cluster (vtk) to a voxel-wise fiber density image (nii.gz). ",
        epilog="Written by Fan Zhang")

    parser.add_argument(
        "-v", "--version",
        action="version", default=argparse.SUPPRESS,
        version='1.0',
        help="Show program's version number and exit")

    parser.add_argument(
        'inputVTK',
        help='Input VTK/VTP file that is going to be converted.')
    parser.add_argument(
        'refvolume',
        help='A volume image that the cluster will be converted on.')
    parser.add_argument(
        'outputVol',
        help='Output volume image, where the value of each voxel represents the number of fibers passing though the voxel.')
    parser.add_argument(
        '-m', action="store", dest="measure", type=str,
        help="diffusion measure; if not provided, the output will be density map")

    args = parser.parse_args()

    if not os.path.exists(args.inputVTK):
        print("Error: Input directory", args.inputVTK, "does not exist.")
        exit()

    volume = nibabel.load(args.refvolume)
    volume_inverse_affine = numpy.linalg.inv(volume.affine)
    print('<wm_tract_to_volume>', args.refvolume, ', input volume shape: ', volume.shape)

    inpd = wma.io.read_polydata(args.inputVTK)

    new_voxel_data = convert_cluster_to_volume(
        inpd, volume, measure=args.measure, volume_inverse_affine=volume_inverse_affine)

    volume_new = nibabel.Nifti1Image(new_voxel_data, volume.affine, volume.header)

    nibabel.save(volume_new, args.outputVol)

    print('Done: save tract map to', args.outputVol)


if __name__ == '__main__':
    main()
