# -*- coding: utf-8 -*-

""" congeal_multisubject.py

re-implementation of fiber tractography registration (group)

class MultiSubjectRegistration


"""

import os
import numpy
import vtk
import whitematteranalysis as wma
from ._memory import SmallPages

class SubjectToAtlasRegistration:

    def __init__(self):
        # parameters that can be set by user
        self.output_directory = "."
        self.random_seed = 1000
        self.input_polydata_filename = None
        
        # performance options set by user
        self.verbose = False
        self.save_iteration_transforms = True
        self.points_per_fiber = 15
        
        # optimizer parameters set by user
        self.maxfun = 300
        self.sigma = 20
        self.initial_step = 10
        self.final_step = 5
        self.mean_brain_size = 4000
        # A different sample of 1000 is taken every iteration, so we really
        # see more fibers than this over the course of the registration
        self.subject_brain_size = 1000
        # options are Affine, Rigid, Nonrigid
        self.mode = "Affine"

        self.fiber_length = 40
        self.fiber_length_max = 260

        # internal stuff
        self.subject_polydata = None
        self.atlas_polydata = None
        self._preprocessed = {}
        self.transform = None
        self.transform_as_array = None
        self.objectives = list()
        self.total_iterations = 0
        self.subject_id = None

        self.target_landmarks = list()
        self.nonrigid_grid_resolution = 6
        self.nonrigid_analytic_grad = None
                    
    def update_nonrigid_grid(self):
        """This updates the nonrigid grid. Subject data must be added first.
        
        """
        
        # create the bspline transform from this displacement field
        vtktrans = wma.register_two_subjects_nonrigid_bsplines.convert_transform_to_vtk(self.transform_as_array)
        # now compute a new displacement field from the transform, using the new grid resolution
        # This code always uses a grid of 200mm x 200mm x 200mm
        size_mm = 200.0
        dims = self.nonrigid_grid_resolution
        spacing = size_mm / (dims - 1)
        origin = -size_mm / 2.0
        grid = vtk.vtkTransformToGrid()
        grid.SetGridOrigin(origin, origin, origin)
        grid.SetGridSpacing(spacing, spacing, spacing)
        grid.SetGridExtent(0, dims-1, 0, dims-1, 0, dims-1)
        grid.SetGridScalarTypeToFloat()
        grid.SetInput(vtktrans)
        grid.Update()
        # convert the vtkImageData displacement field back to a numpy object
        displacement_field_vtk = grid.GetOutput()
        #print displacement_field_vtk.GetPointData().GetArray(0)
        newtrans = vtk.util.numpy_support.vtk_to_numpy(displacement_field_vtk.GetPointData().GetArray(0)).ravel()
        #print newtrans.shape
        print("UPDATE NONRIGID GRID: ", self.nonrigid_grid_resolution, len(self.transform_as_array), "==>", len(newtrans), end=' ')        
        self.transform_as_array = newtrans
        
    def set_subject(self, polydata, subject_id):
        self.subject_polydata = polydata
        if self.mode == "Nonrigid":
            # This sets up identity transform to initialize.
            res = self.nonrigid_grid_resolution
            trans = numpy.zeros(res*res*res*3)
            vtktrans = wma.register_two_subjects_nonrigid_bsplines.convert_transform_to_vtk(trans)
            self.transform = vtktrans
            self.transform_as_array = trans
            print("ADD PD:", trans)
        else:
            trans = vtk.vtkTransform()
            self.transform = trans
            self.transform_as_array =  numpy.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]).astype(float)
        self.subject_id = subject_id

    def set_atlas(self, polydata, atlas_id):
        self.atlas_polydata = polydata
        self.atlas_id = atlas_id

    def _preprocessed_indices(self, polydata, role):
        """Reuse length-filter indices until input geometry or limits change."""
        points = polydata.GetPoints()
        lines = polydata.GetLines()
        offsets = (lines.GetOffsetsArray() if lines is not None and
                   hasattr(lines, 'GetOffsetsArray') else None)
        connectivity = (lines.GetConnectivityArray() if lines is not None and
                        hasattr(lines, 'GetConnectivityArray') else None)
        key = (polydata, polydata.GetMTime(),
               points.GetMTime() if points is not None else None,
               points.GetData().GetMTime() if points is not None else None,
               lines.GetMTime() if lines is not None else None,
               offsets.GetMTime() if offsets is not None else None,
               connectivity.GetMTime() if connectivity is not None else None,
               self.fiber_length, self.fiber_length_max)
        cached = self._preprocessed.get(role)
        if cached is None or cached[0] != key:
            indices, _, _ = wma.filter._preprocess_indices(
                polydata, self.fiber_length, max_length_mm=self.fiber_length_max,
                verbose=False)
            geometry = wma.filter._lines_offsets_connectivity(polydata)
            geom_valid = self._validate_geometry(geometry, polydata.GetNumberOfLines())
            cached = self._preprocessed[role] = (key, indices, geometry, geom_valid)
        return cached[1]

    @staticmethod
    def _validate_geometry(geometry, num_lines):
        if geometry is None:
            return False
        offsets, conn, points = geometry
        if len(offsets) - 1 != num_lines:
            return False
        if points.ndim != 2 or points.shape[1] < 3:
            return False
        if num_lines == 0:
            return True
        if offsets[0] < 0 or offsets[-1] > len(conn):
            return False
        line_lengths = offsets[1:] - offsets[:-1]
        if not bool(numpy.all(line_lengths >= 1)):
            return False
        if len(conn) > 0 and (int(conn.min()) < 0 or int(conn.max()) >= len(points)):
            return False
        return True

    @SmallPages()
    def _sample_preprocessed_polydata(self, polydata, role, sample_count, seed):
        eligible = self._preprocessed_indices(polydata, role)
        if polydata.GetNumberOfLines() == 0 or polydata.GetNumberOfPoints() == 0:
            return polydata
        if eligible.size < sample_count:
            selected = eligible
        else:
            numpy.random.seed(seed)
            selected = eligible[numpy.random.permutation(eligible.size)[:sample_count]]
        geometry = self._preprocessed[role][2]
        if geometry is not None:
            # mask() historically emits kept fibers in input order, even
            # though the sampled indices above are in RNG order.
            return wma.filter.mask(
                polydata, None, preserve_point_data=False,
                preserve_cell_data=False, verbose=False,
                _geometry=geometry, _line_indices=numpy.sort(selected))
        fiber_mask = numpy.zeros(polydata.GetNumberOfLines())
        fiber_mask[selected] = 1
        return wma.filter.mask(
            polydata, fiber_mask, preserve_point_data=False,
            preserve_cell_data=False, verbose=False)

    @SmallPages()
    def _sample_preprocessed_fiber_array(self, polydata, role, sample_count, seed):
        """Sample preprocessed fibers directly into a (3, K, P) float64 array."""
        eligible = self._preprocessed_indices(polydata, role)
        num_lines = polydata.GetNumberOfLines()
        num_points = polydata.GetNumberOfPoints()
        points_per_fiber = int(self.points_per_fiber)
        if num_lines == 0 or num_points == 0:
            return numpy.zeros((3, 0, points_per_fiber), dtype=numpy.float64)

        cached = self._preprocessed[role]
        geometry = cached[2]
        geom_valid = cached[3] if len(cached) > 3 else self._validate_geometry(geometry, num_lines)
        if geometry is None or not geom_valid or points_per_fiber < 2:
            sampled = self._sample_preprocessed_polydata(polydata, role, sample_count, seed)
            fibers = wma.fibers.FiberArray()
            fibers.convert_from_polydata(sampled, points_per_fiber)
            return numpy.array([fibers.fiber_array_r, fibers.fiber_array_a, fibers.fiber_array_s])

        if eligible.size < sample_count:
            selected = eligible
        else:
            numpy.random.seed(seed)
            selected = eligible[numpy.random.permutation(eligible.size)[:sample_count]]

        keep = numpy.sort(selected)
        if keep.size == 0:
            return numpy.zeros((3, 0, points_per_fiber), dtype=numpy.float64)

        offsets, conn, points = geometry
        starts = offsets[:-1][keep]
        chunk_lengths = offsets[1:][keep] - starts
        steps = (chunk_lengths.astype(numpy.float64) - 1.0) / (points_per_fiber - 1.0)
        positions = numpy.arange(points_per_fiber, dtype=numpy.float64) * steps[:, numpy.newaxis]
        local_ids = numpy.rint(positions).astype(numpy.int64)
        global_ids = conn[starts[:, numpy.newaxis] + local_ids]

        # Match filter.mask's float32 point storage rounding before FiberArray float64 upcast.
        pts = points[global_ids].astype(numpy.float32, copy=False)
        out = numpy.empty((3, keep.size, points_per_fiber), dtype=numpy.float64)
        out[0] = pts[:, :, 0]
        out[1] = pts[:, :, 1]
        out[2] = pts[:, :, 2]
        return out

    def iterate(self):
        self.total_iterations += 1

        # make a directory for the current iteration
        dirname = "iteration_%05d_sigma_%05d" % (self.total_iterations, self.sigma)
        outdir = os.path.join(self.output_directory, dirname)
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        print("filtering and downsampling atlas")
        fixed = self._sample_preprocessed_fiber_array(
            self.atlas_polydata, 'atlas', self.mean_brain_size,
            self.random_seed + self.total_iterations)

        print("filtering and downsampling subject")
        moving = self._sample_preprocessed_fiber_array(
            self.subject_polydata, 'subject', self.subject_brain_size,
            self.random_seed + self.total_iterations)

        subject_idx = 1
        iteration_count = self.total_iterations
        output_directory = self.output_directory
        step_size = numpy.array([self.initial_step, self.final_step])
        render = False
        
        (self.transform_as_array, objectives, diff) = wma.congeal_multisubject.congeal_multisubject_inner_loop(
            fixed, moving, self.transform_as_array, self.mode, self.sigma,
            subject_idx, iteration_count, self.output_directory, step_size,
            self.maxfun, render, self.nonrigid_grid_resolution,
            use_gpu=wma.gpu.use_gpu(),
            nonrigid_analytic_grad=self.nonrigid_analytic_grad,
        )

        if self.mode == "Nonrigid":
            vtktrans = wma.register_two_subjects_nonrigid_bsplines.convert_transform_to_vtk(self.transform_as_array)
            print(vtktrans)
        else:
            vtktrans = wma.register_two_subjects.convert_transform_to_vtk(self.transform_as_array)
            print(vtktrans.GetMatrix())
        self.transform = vtktrans

        # get the subject's objectives as computed so far
        # also get the total objective right now (future. now just printed to screen)
        # if requested, render all (future)

        # save the current transforms to disk
        tx_list = list()
        tx_list.append(self.transform)
        id_list = list()
        id_list.append(self.subject_id)
        if self.save_iteration_transforms:
            wma.io.write_transforms_to_itk_format(tx_list, outdir, id_list)

        
    def save_transformed_polydata(self, intermediate_save=False):

        print("SAVING POLYDATA")

        if intermediate_save:
            # make a directory for the current iteration
            dirname = "iteration_%05d_sigma_%05d" % (self.total_iterations, self.sigma)
            outdir = os.path.join(self.output_directory, dirname)
            if not os.path.exists(outdir):
                os.makedirs(outdir)
            
            # make a directory for output
            outdir_pds = os.path.join(outdir, 'transformed_output')
            if not os.path.exists(outdir_pds):
                os.makedirs(outdir_pds)
            self.save_transformed_polydata_to_disk(outdir_pds)
            
        else:
            # make a directory for the final output
            outdir = os.path.join(self.output_directory, 'output_tractography')
            if not os.path.exists(outdir):
                os.makedirs(outdir)

            print("______________ FINAL__________________")
            if self.mode == "Nonrigid":
                print(self.transform)
            else:
                print(self.transform.GetMatrix())

            self.save_transformed_polydata_to_disk(outdir)

            # save the transform to text files
            tx_list = list()
            tx_list.append(self.transform)
            id_list = list()
            id_list.append(self.subject_id)
            wma.io.write_transforms_to_itk_format(tx_list, outdir, id_list)
 
    def save_transformed_polydata_to_disk(self, outdir):
        out_fname = os.path.join(outdir, self.subject_id + '_reg.vtk')
        print(self.subject_id, " Transforming ", self.input_polydata_filename, "->", out_fname, "...")

        # set_subject retains the full input, before registration-only filtering.
        pd = self.subject_polydata

        if self.mode == "Nonrigid":
            transformer = vtk.vtkTransformPolyDataFilter()
            if (vtk.vtkVersion().GetVTKMajorVersion() >= 6.0):
                transformer.SetInputData(pd)
            else:
                transformer.SetInput(pd)
            transformer.SetTransform(self.transform)
            transformer.Update()
            pd2 = transformer.GetOutput()
        else:
            pd2 = wma.transform.apply_affine_to_polydata(pd, self.transform)
        wma.io.write_polydata(pd2, out_fname)

