"""Protocol-independent MCP tool logic (no ``mcp`` SDK, no ``torch`` import).

Implements the read-only tools of ``doc/mcp-design.md`` §4 and the path
policy of §6.2. Every function is synchronous and may touch the disk; the
server runs them in a worker thread.
"""

import fnmatch
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

TRACTOGRAPHY_SUFFIXES = ('.vtp', '.vtk')
LIST_LIMIT_MAX = 1000
HEADER_READ_MAX_BYTES = 16 * 1024 * 1024
_HEADER_CHUNK_BYTES = 1024 * 1024
_APPENDED_MARKER = b'<AppendedData'
_QC_FILENAMES = ('qc_summary.json', 'batch_qc_summary.json')


class PathPolicyError(PermissionError):
    """A tool argument names a path outside the allowed roots."""


class PathPolicy(object):
    """Allow-list of root directories for every path a tool receives (§6.2).

    With no roots the policy is unrestricted (local ``stdio`` semantics);
    the server decides when an empty list is acceptable. Paths are
    normalized with ``expanduser().resolve()``, so ``..`` segments and
    symbolic links are judged by where they really point.
    """

    def __init__(self, allowed_roots=()):
        roots = []
        for root in allowed_roots or ():
            resolved = Path(root).expanduser().resolve()
            if resolved not in roots:
                roots.append(resolved)
        self._roots = tuple(roots)

    @property
    def allowed_roots(self):
        return self._roots

    @property
    def restricted(self):
        return bool(self._roots)

    def allows(self, path):
        """Return True if the already-resolved ``path`` lies inside a root."""
        if not self._roots:
            return True
        for root in self._roots:
            try:
                path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def resolve(self, path, what='path'):
        """Return the normalized absolute path, or raise PathPolicyError."""
        if path is None or str(path).strip() == '':
            raise ValueError(f'{what} must be a non-empty path')
        resolved = Path(str(path)).expanduser().resolve()
        if not self.allows(resolved):
            raise PathPolicyError(
                f'{what} {resolved} is outside the allowed roots: '
                f"{', '.join(str(r) for r in self._roots)}")
        return resolved


def doctor(server_info=None):
    """Return ``wma doctor --json`` data, plus ``mcp_server`` metadata if given."""
    from ..cli import collect_doctor_info

    info = collect_doctor_info()
    if server_info is not None:
        info['mcp_server'] = dict(server_info)
    return info


def detect_atlas(policy, atlas_dir, atlas_family='auto', validate_mrml=True):
    """Validate an atlas checkout and report its family and expected outputs."""
    from ..atlases import resolve_atlas
    # The output-file rule (standard tracts plus any extra T_*.mrml, such as
    # ORG's T_FalsePositive) lives in the pipeline; reuse it, do not copy it.
    from ..pipelines.org import _collect_tract_tasks

    root = policy.resolve(atlas_dir, 'atlas_dir')
    resolved = resolve_atlas(root, family=atlas_family, validate_mrml=bool(validate_mrml))
    tasks = _collect_tract_tasks(
        resolved.fc_dir, resolved.cluster_names, resolved.location_data,
        hemispheric_tracts=resolved.hemispheric_tracts,
        commissural_tracts=resolved.commissural_tracts)
    return {
        'valid': True,
        'atlas_family': resolved.family,
        'base_dir': str(resolved.base_dir),
        'reg_dir': str(resolved.reg_dir),
        'reg_atlas_path': str(resolved.reg_atlas_path),
        'fc_dir': str(resolved.fc_dir),
        'cluster_count': len(resolved.cluster_names),
        'hemispheric_tract_groups': len(resolved.hemispheric_tracts),
        'commissural_tracts': len(resolved.commissural_tracts),
        'expected_anatomical_tracts': (2 * len(resolved.hemispheric_tracts)
                                       + len(resolved.commissural_tracts)),
        'expected_tract_files': len(tasks),
    }


def infer_case_id(path):
    """Case id the ORG pipeline derives from an input file name."""
    return os.path.splitext(Path(path).name)[0]


def list_tractograms(policy, directory, recursive=False, pattern=None, limit=200):
    """List ``.vtp`` / ``.vtk`` files under an allowed directory (Tool 3).

    Hidden entries (names starting with ``.``, which covers ``.staging_*``)
    are skipped. Symbolic links to directories are not followed, and a
    linked file whose target is outside the allowed roots is left out.
    """
    limit = int(limit)
    if not 1 <= limit <= LIST_LIMIT_MAX:
        raise ValueError(f'limit must be between 1 and {LIST_LIMIT_MAX}, got {limit}')
    base = policy.resolve(directory, 'directory')
    if not base.is_dir():
        raise NotADirectoryError(f'Not a directory: {base}')

    def candidates():
        if recursive:
            for dirpath, dirnames, filenames in os.walk(str(base), followlinks=False):
                dirnames[:] = [d for d in dirnames if not d.startswith('.')]
                for name in filenames:
                    yield Path(dirpath) / name
        else:
            for entry in base.iterdir():
                yield entry

    matched = []
    for path in candidates():
        name = path.name
        if name.startswith('.') or path.suffix.lower() not in TRACTOGRAPHY_SUFFIXES:
            continue
        if pattern and not fnmatch.fnmatchcase(name, pattern):
            continue
        try:
            if not path.is_file():
                continue
            if path.is_symlink() and not policy.allows(path.resolve()):
                continue
            size = path.stat().st_size
        except OSError:
            continue
        matched.append((str(path), name, size))

    matched.sort()
    files = [{
        'path': p,
        'filename': name,
        'format': Path(name).suffix.lower(),
        'inferred_case_id': infer_case_id(name),
        'file_size_bytes': size,
    } for p, name, size in matched[:limit]]
    return {
        'directory': str(base),
        'recursive': bool(recursive),
        'total_matched': len(matched),
        'truncated': len(matched) > limit,
        'files': files,
    }


def _read_vtp_header(path):
    """Return the XML text before ``<AppendedData``, or None if there is none.

    None means the arrays are inline (ascii/binary data mode) or the header
    is larger than HEADER_READ_MAX_BYTES; the caller then reads the file.
    """
    buf = b''
    with open(path, 'rb') as handle:
        while len(buf) < HEADER_READ_MAX_BYTES:
            chunk = handle.read(_HEADER_CHUNK_BYTES)
            if not chunk:
                return None
            # Search across the chunk boundary as well.
            start = max(0, len(buf) - len(_APPENDED_MARKER))
            buf += chunk
            pos = buf.find(_APPENDED_MARKER, start)
            if pos >= 0:
                return buf[:pos].decode('utf-8', errors='replace')
    return None


def _parse_vtp_header(text):
    """Parse counts and array metadata from a truncated VTK XML PolyData header."""
    parser = ET.XMLPullParser(events=('start', 'end'))
    parser.feed(text)
    stack = []
    fibers = points = 0
    pieces = 0
    groups = {'PointData': [], 'CellData': [], 'FieldData': []}
    active = {'PointData': {}, 'CellData': {}}
    for event, elem in parser.read_events():
        tag = elem.tag
        if event == 'end':
            if stack:
                stack.pop()
            continue
        if not stack and (tag != 'VTKFile' or elem.get('type') != 'PolyData'):
            raise ValueError('not a VTK XML PolyData file')
        if tag == 'Piece':
            pieces += 1
            fibers += int(elem.get('NumberOfLines', 0))
            points += int(elem.get('NumberOfPoints', 0))
        elif tag in active and pieces <= 1:
            active[tag] = {k: elem.get(k) for k in ('Tensors', 'Vectors', 'Normals') if elem.get(k)}
        elif tag in ('DataArray', 'Array') and stack and stack[-1] in groups:
            # VTK writes numeric arrays as <DataArray> and string arrays as <Array>.
            # Arrays of the first piece describe the file (writers repeat them per piece).
            if stack[-1] == 'FieldData' or pieces <= 1:
                groups[stack[-1]].append({
                    'name': elem.get('Name'),
                    'components': int(elem.get('NumberOfComponents', 1)),
                    'dtype': elem.get('type'),
                })
        stack.append(tag)
    if pieces == 0:
        raise ValueError('no <Piece> element before the appended data')
    has_tensor = any(active[g] for g in active) or any(
        a['components'] == 9 and a['dtype'] != 'String'
        for g in ('PointData', 'CellData') for a in groups[g])
    return fibers, points, groups, has_tensor


# Legacy VTK type name -> (bytes per value, XML type name); None = cannot be sized.
_LEGACY_TYPES = {
    'unsigned_char': (1, 'UInt8'), 'char': (1, 'Int8'), 'signed_char': (1, 'Int8'),
    'short': (2, 'Int16'), 'unsigned_short': (2, 'UInt16'),
    'int': (4, 'Int32'), 'unsigned_int': (4, 'UInt32'),
    'long': (8, 'Int64'), 'unsigned_long': (8, 'UInt64'),
    'vtktypeint64': (8, 'Int64'), 'vtktypeuint64': (8, 'UInt64'),
    # vtkDataWriter writes vtkIdType values as 32-bit ints; the reader widens them.
    'vtkidtype': (4, 'Int64'),
    'float': (4, 'Float32'), 'double': (8, 'Float64'),
    'string': 'String', 'utf8_string': 'String',
}
_LEGACY_CELLS = ('VERTICES', 'LINES', 'POLYGONS', 'TRIANGLE_STRIPS')
_LEGACY_LINE_MAX = 4096


def _parse_legacy_vtk_header(path, file_size):
    """Read counts and arrays of a BINARY legacy ``.vtk`` without reading its data.

    Every section header is a text line and every data block has a size
    that follows from the counts and the value type, so the parser reads the
    text lines and seeks over the blocks. Any keyword, type or layout it
    does not know raises ValueError; the caller then reads the whole file.
    """
    from urllib.parse import unquote

    groups = {'PointData': [], 'CellData': [], 'FieldData': []}
    state = {'fibers': 0, 'points': 0, 'tensor': False}
    with open(path, 'rb') as fh:
        def raw_line():
            raw = fh.readline(_LEGACY_LINE_MAX)
            if len(raw) == _LEGACY_LINE_MAX and not raw.endswith(b'\n'):
                raise ValueError('header line too long')
            return raw

        def line():
            while True:
                raw = raw_line()
                if not raw:
                    return None
                text = raw.decode('ascii').strip()  # UnicodeDecodeError is a ValueError
                if text:
                    return text

        def skip(n_bytes):
            target = fh.tell() + n_bytes
            if n_bytes < 0 or target > file_size:
                raise ValueError('data block runs past the end of the file')
            fh.seek(target)

        def skip_strings(count):
            # vtkDataWriter prefixes each binary string with its length; the top
            # two bits of the first byte give the prefix size (11: 1, 10: 2,
            # 01: 4, 00: 8 bytes).
            for _ in range(count):
                lead = fh.read(1)
                if not lead:
                    raise ValueError('truncated string array')
                extra = {3: 0, 2: 1, 1: 3, 0: 7}[lead[0] >> 6]
                rest = fh.read(extra)
                if len(rest) != extra:
                    raise ValueError('truncated string array')
                skip(int.from_bytes(bytes([lead[0] & 0x3F]) + rest, 'big'))

        def skip_values(type_name, count):
            spec = _LEGACY_TYPES.get(type_name.lower())
            if spec is None:
                raise ValueError(f'cannot size legacy type {type_name!r}')
            if spec == 'String':
                skip_strings(count)
                return 'String'
            size, dtype = spec
            skip(size * count)
            return dtype

        def add(group, name, components, dtype):
            groups[group].append({'name': unquote(name), 'components': components, 'dtype': dtype})
            if group != 'FieldData' and components == 9 and dtype != 'String':
                state['tensor'] = True

        def skip_metadata():
            while True:
                raw = raw_line()
                if not raw or not raw.strip():
                    return

        first = raw_line().decode('ascii').strip()
        if not first.startswith('# vtk DataFile Version'):
            raise ValueError('not a legacy VTK file')
        major = int(first.split()[-1].split('.')[0])
        raw_line()  # title (may be empty)
        if (line() or '').upper() != 'BINARY':
            raise ValueError('ASCII legacy file')
        if (line() or '').upper().split() != ['DATASET', 'POLYDATA']:
            raise ValueError('not POLYDATA')

        group = None
        n_tuples = 0
        while True:
            text = line()
            if text is None:
                break
            parts = text.split()
            key = parts[0].upper()
            if key == 'METADATA':
                skip_metadata()
            elif key == 'FIELD':
                target = group or 'FieldData'
                remaining = int(parts[2])
                while remaining:
                    entry = line()
                    if entry is None:
                        raise ValueError('truncated FIELD block')
                    if entry.upper() == 'METADATA':
                        skip_metadata()
                        continue
                    remaining -= 1
                    if entry.upper() == 'NULL_ARRAY':
                        continue
                    name, comps, tuples, type_name = entry.split()
                    dtype = skip_values(type_name, int(comps) * int(tuples))
                    add(target, name, int(comps), dtype)
            elif key == 'POINTS':
                state['points'] = int(parts[1])
                skip_values(parts[2], 3 * state['points'])
            elif key in _LEGACY_CELLS:
                first_count, second_count = int(parts[1]), int(parts[2])
                if major >= 5:  # OFFSETS (cells + 1) and CONNECTIVITY blocks
                    for label, count in (('OFFSETS', first_count), ('CONNECTIVITY', second_count)):
                        sub = (line() or '').split()
                        if len(sub) != 2 or sub[0].upper() != label:
                            raise ValueError(f'expected {label} after {key}')
                        skip_values(sub[1], count)
                    cells = max(first_count - 1, 0)
                else:  # cell count, then `size` int32 values
                    skip(4 * second_count)
                    cells = first_count
                if key == 'LINES':
                    state['fibers'] = cells
            elif key in ('POINT_DATA', 'CELL_DATA'):
                group = 'PointData' if key == 'POINT_DATA' else 'CellData'
                n_tuples = int(parts[1])
            elif key == 'LOOKUP_TABLE':  # a named table: size RGBA unsigned chars
                skip(4 * int(parts[2]))
            elif group is None:
                raise ValueError(f'{key} before POINT_DATA / CELL_DATA')
            elif key == 'SCALARS':
                comps = int(parts[3]) if len(parts) > 3 else 1
                table = (line() or '').split()
                if not table or table[0].upper() != 'LOOKUP_TABLE':
                    raise ValueError('SCALARS without LOOKUP_TABLE')
                add(group, parts[1], comps, skip_values(parts[2], comps * n_tuples))
            elif key in ('VECTORS', 'NORMALS', 'TENSORS'):
                comps = 9 if key == 'TENSORS' else 3
                add(group, parts[1], comps, skip_values(parts[2], comps * n_tuples))
                state['tensor'] = True  # active vectors / normals / tensors
            elif key == 'TEXTURE_COORDINATES':
                comps = int(parts[2])
                add(group, parts[1], comps, skip_values(parts[3], comps * n_tuples))
            elif key in ('GLOBAL_IDS', 'PEDIGREE_IDS'):
                add(group, parts[1], 1, skip_values(parts[2], n_tuples))
            elif key == 'COLOR_SCALARS':
                comps = int(parts[2])
                add(group, parts[1], comps, skip_values('unsigned_char', comps * n_tuples))
            else:
                raise ValueError(f'unsupported legacy keyword {key!r}')
    return state['fibers'], state['points'], groups, state['tensor']


_VTK_UNSIGNED = ('VTK_UNSIGNED_CHAR', 'VTK_UNSIGNED_SHORT', 'VTK_UNSIGNED_INT',
                 'VTK_UNSIGNED_LONG', 'VTK_UNSIGNED_LONG_LONG')


def _vtk_array_dtype(vtk, arr):
    """XML ``type`` name (Float32, Int64, ...) for a VTK array."""
    if not isinstance(arr, vtk.vtkDataArray):
        return 'String' if isinstance(arr, vtk.vtkStringArray) else arr.GetClassName()
    kind = arr.GetDataType()
    if kind == vtk.VTK_BIT:
        return 'Bit'
    if kind in (vtk.VTK_FLOAT, vtk.VTK_DOUBLE):
        base = 'Float'
    elif kind in tuple(getattr(vtk, n) for n in _VTK_UNSIGNED):
        base = 'UInt'
    else:
        base = 'Int'
    return f'{base}{8 * arr.GetDataTypeSize()}'


def _arrays_from_vtk(vtk, data):
    out = []
    if data is None:
        return out
    for idx in range(data.GetNumberOfArrays()):
        arr = data.GetAbstractArray(idx)
        if arr is None:
            continue
        out.append({'name': arr.GetName(), 'components': int(arr.GetNumberOfComponents()),
                    'dtype': _vtk_array_dtype(vtk, arr)})
    return out


def inspect_tractogram(policy, path, full_read=False):
    """Report size, counts and arrays of a tractogram (Tool 4).

    Header mode reads only the file's metadata: the XML header of an
    appended-data ``.vtp``, or the section lines of a BINARY legacy ``.vtk``
    (seeking over the data blocks). Inline-data ``.vtp``, ASCII ``.vtk``,
    layouts the header parsers do not know, and ``full_read=True`` read
    the whole file and also report ``bounds_ras``.
    """
    target = policy.resolve(path, 'path')
    suffix = target.suffix.lower()
    if suffix not in TRACTOGRAPHY_SUFFIXES:
        raise ValueError(f'Unsupported tractography format {suffix!r}; expected .vtp or .vtk')
    if not target.is_file():
        raise FileNotFoundError(f'Tractography file does not exist: {target}')

    result = {
        'path': str(target),
        'format': suffix,
        'inspection_mode': 'header',
        'file_size_bytes': target.stat().st_size,
        'num_fibers': None,
        'num_points': None,
        'bounds_ras': None,
        'point_arrays': [],
        'cell_arrays': [],
        'field_arrays': [],
        'has_tensor_arrays': None,
        'slicer_required_for_arrays': None,
    }

    parsed = None
    if suffix == '.vtp' and not full_read:
        header = _read_vtp_header(target)
        if header is not None:
            try:
                parsed = _parse_vtp_header(header)
            except (ET.ParseError, ValueError):
                parsed = None  # fall back to a full read
    elif suffix == '.vtk' and not full_read:
        try:
            parsed = _parse_legacy_vtk_header(target, result['file_size_bytes'])
        except (ValueError, IndexError):
            parsed = None  # ASCII or unrecognized layout: fall back to a full read
    if parsed is not None:
        fibers, points, groups, has_tensor = parsed
        result.update(
            num_fibers=fibers,
            num_points=points,
            point_arrays=groups['PointData'],
            cell_arrays=groups['CellData'],
            field_arrays=[a['name'] for a in groups['FieldData']],
            has_tensor_arrays=has_tensor,
        )
    else:
        import vtk
        from ..io import read_polydata
        from ..transform import has_tensor_arrays

        polydata = read_polydata(str(target), geometry_only=False)
        has_tensor = bool(has_tensor_arrays(polydata))
        field = polydata.GetFieldData()
        field_names = []
        if field is not None:
            field_names = [field.GetAbstractArray(i).GetName()
                           for i in range(field.GetNumberOfArrays())
                           if field.GetAbstractArray(i) is not None]
        n_points = int(polydata.GetNumberOfPoints())
        result.update(
            inspection_mode='full',
            num_fibers=int(polydata.GetNumberOfLines()),
            num_points=n_points,
            bounds_ras=[float(v) for v in polydata.GetBounds()] if n_points else None,
            point_arrays=_arrays_from_vtk(vtk, polydata.GetPointData()),
            cell_arrays=_arrays_from_vtk(vtk, polydata.GetCellData()),
            field_arrays=field_names,
            has_tensor_arrays=has_tensor,
        )
    result['slicer_required_for_arrays'] = result['has_tensor_arrays']
    return result


def _qc_file(policy, path):
    if path.is_dir():
        for name in _QC_FILENAMES:
            if (path / name).is_file():
                # Resolve again: the file may be a symlink out of the roots.
                return policy.resolve(path / name, 'path')
        raise FileNotFoundError(f'No qc_summary.json or batch_qc_summary.json in {path}')
    if path.name not in _QC_FILENAMES:
        raise ValueError(f'Expected qc_summary.json or batch_qc_summary.json, got {path.name}')
    if not path.is_file():
        raise FileNotFoundError(f'QC summary does not exist: {path}')
    return path


def filter_tracts(tracts, tract_filter=None, nonempty_only=False):
    """Return the ``{name: {fibers, points}}`` entries that pass both filters."""
    needle = tract_filter.lower() if tract_filter else None
    out = {}
    for name, entry in (tracts or {}).items():
        if needle is not None and needle not in name.lower():
            continue
        if nonempty_only and not (isinstance(entry, dict) and (entry.get('fibers') or 0) > 0):
            continue
        out[name] = entry
    return out


def read_qc(policy, path, tract_filter=None, nonempty_only=False, include_tracts=True):
    """Read a subject or batch QC summary, filtering the tract table (Tool 8).

    Returns every top-level field of the file, plus ``qc_summary_path``,
    ``kind`` (``subject`` or ``batch``) and ``matched_tracts_count``. The
    ``tracts`` field holds the filtered table, or is dropped when
    ``include_tracts`` is false. A batch summary has no tract table, so
    its ``matched_tracts_count`` is None.
    """
    qc_path = _qc_file(policy, policy.resolve(path, 'path'))
    with open(qc_path, 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f'{qc_path} does not hold a JSON object')

    result = {k: v for k, v in data.items() if k != 'tracts'}
    result['qc_summary_path'] = str(qc_path)
    result['kind'] = 'batch' if qc_path.name == 'batch_qc_summary.json' else 'subject'
    if 'tracts' in data:
        matched = filter_tracts(data['tracts'], tract_filter, nonempty_only)
        result['matched_tracts_count'] = len(matched)
        if include_tracts:
            result['tracts'] = matched
    else:
        result['matched_tracts_count'] = None
    return result
