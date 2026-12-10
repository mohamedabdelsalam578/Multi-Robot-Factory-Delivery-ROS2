"""NumPy buffers and ownership for the native C mapping library."""
import ctypes as ct
from functools import lru_cache
import os
import sys
from pathlib import Path
import weakref

import numpy as np


class Scan(ct.Structure):
    _fields_ = [('ranges', ct.POINTER(ct.c_double)), ('size', ct.c_size_t),
                ('angle', ct.c_double), ('increment', ct.c_double),
                ('minimum', ct.c_double), ('maximum', ct.c_double)]


def _candidate_libraries():
    suffixes = ('dylib', 'so') if sys.platform == 'darwin' else ('so', 'dylib')
    names = tuple('libfactory_mapping_c.' + suffix for suffix in suffixes)
    env = os.environ.get('FACTORY_MAPPING_LIB')
    if env:
        yield Path(env)
    root = Path(__file__).resolve().parents[2] / 'factory_mapping_c' / 'build'
    for name in names:
        yield root / name
    try:
        from ament_index_python.packages import get_package_prefix
        prefix = Path(get_package_prefix('factory_mapping_c')) / 'lib'
        for name in names:
            yield prefix / name
    except (ImportError, LookupError):
        return


@lru_cache(maxsize=1)
def library():
    env = os.environ.get('FACTORY_MAPPING_LIB')
    if env:
        path = Path(env)
        if not path.is_file():
            raise FileNotFoundError(f'FACTORY_MAPPING_LIB={path} does not exist')
        lib = ct.CDLL(str(path))
    else:
        searched, errors = [], []
        for path in _candidate_libraries():
            searched.append(str(path))
            if not path.is_file():
                continue
            try:
                lib = ct.CDLL(str(path))
                break
            except OSError as error:
                errors.append(f'{path}: {error}')
        else:
            hint = ('Run make -C src/factory_mapping_c or set FACTORY_MAPPING_LIB. '
                    'Searched: ' + ', '.join(searched))
            if errors:
                raise OSError('Could not load native mapping library: ' + '; '.join(errors) + '. ' + hint)
            raise FileNotFoundError('Native mapping library not found. ' + hint)
    handle = ct.c_void_p
    pose = ct.POINTER(ct.c_double)
    scan = ct.POINTER(Scan)
    out = ct.POINTER(ct.c_int8)
    dimensions = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double]
    signatures = {
        'grid_create': (handle, dimensions + [ct.c_double]*2 + [ct.c_float]*4),
        'grid_scan': (None, [handle, pose, scan]),
        'grid_read': (None, [handle, out]),
        'grid_save_pgm': (ct.c_int, [handle, ct.c_char_p]),
        'grid_destroy': (None, [handle]),
        'slam_create': (handle, dimensions),
        'slam_scan': (ct.c_int, [handle, pose, scan, pose]),
        'slam_read': (None, [handle, out]),
        'slam_destroy': (None, [handle]),
        'walls_create': (handle, [ct.POINTER(ct.c_uint8), ct.c_int, ct.c_int,
                                  ct.c_double, ct.c_double, ct.c_double, ct.c_double]),
        'walls_destroy': (None, [handle]),
        'icp_scan_to_points': (ct.c_size_t, [scan, ct.c_double, ct.c_int, pose, ct.c_size_t]),
        'icp_localize': (ct.c_int, [ct.POINTER(ct.c_double), ct.c_size_t, pose, handle,
                                    ct.c_int, ct.c_double, pose,
                                    ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
                                    ct.POINTER(ct.c_int)]),
        'icp_relocalize': (ct.c_int, [ct.POINTER(ct.c_double), ct.c_size_t, pose, handle,
                                      ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
                                      pose, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
                                      ct.POINTER(ct.c_int)]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


def scan_buffer(ranges, angle, increment, minimum, maximum):
    data = np.ascontiguousarray(ranges, dtype=np.float64)
    scan = Scan(data.ctypes.data_as(ct.POINTER(ct.c_double)), data.size,
                angle, increment, minimum, maximum)
    return scan


class NativeMap:
    def __init__(self, width, height, resolution, origin, *, slam, options=()):
        size = (round(width/resolution), round(height/resolution))
        self.shape = size[::-1]
        kind = 'slam' if slam else 'grid'
        lib = library()
        self.handle = getattr(lib, kind+'_create')(*size, resolution, *origin, *options)
        if not self.handle:
            raise ValueError('Could not allocate the native mapping grid')
        self.read = getattr(lib, kind+'_read')
        self.add = getattr(lib, kind+'_scan')
        self.release = weakref.finalize(self, getattr(lib, kind+'_destroy'), self.handle)
        self._lib = lib

    def to_occupancy(self):
        out = np.empty(self.shape, dtype=np.int8)
        self.read(self.handle, out.ctypes.data_as(ct.POINTER(ct.c_int8)))
        return out


class NativeOccupancyGrid(NativeMap):
    def __init__(self, width_m=13., height_m=13., resolution=.05, origin=(-1.5, -1.5),
                 max_range=10., sensor_offset=.10):
        super().__init__(width_m, height_m, resolution, origin, slam=False,
                         options=(max_range, sensor_offset, .85, -.4, -5., 5.))

    def update(self, x, y, yaw, *scan):
        self.add(self.handle, (ct.c_double*3)(x, y, yaw), ct.byref(scan_buffer(*scan)))

    def save_pgm(self, path):
        return bool(self._lib.grid_save_pgm(self.handle, str(path).encode()))


class NativeSlam(NativeMap):
    def __init__(self, width, height, resolution, origin):
        super().__init__(width, height, resolution, origin, slam=True)

    def update(self, prior, scan):
        pose = (ct.c_double*3)()
        integrated = self.add(self.handle, (ct.c_double*3)(*prior),
                              ct.byref(scan_buffer(*scan)), pose)
        return tuple(pose), bool(integrated)


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, laser_x=0.10, step=2):
    """Convert lidar beams in C with the same filtering as icp.scan_to_points."""
    if step < 1:
        raise ValueError('step must be positive')
    scan = scan_buffer(ranges, angle_min, angle_increment, range_min, range_max)
    points = np.empty(((scan.size + step - 1)//step, 2), dtype=np.float64)
    count = library().icp_scan_to_points(ct.byref(scan), laser_x, step,
        points.ctypes.data_as(ct.POINTER(ct.c_double)), len(points))
    return points[:count]


class NativeIcp:
    """Wall lookup table + ICP / relocalize matching factory_bot.icp."""

    def __init__(self, occupied, resolution, origin, max_distance=0.5):
        lib = library()
        grid = np.ascontiguousarray(np.asarray(occupied, dtype=bool).astype(np.uint8))
        if grid.ndim != 2:
            raise ValueError('occupied map must be 2-D')
        height, width = grid.shape
        self.handle = lib.walls_create(
            grid.ctypes.data_as(ct.POINTER(ct.c_uint8)), height, width,
            float(resolution), float(origin[0]), float(origin[1]), float(max_distance))
        if not self.handle:
            raise ValueError('Could not create native wall table: invalid map or allocation failed')
        self.release = weakref.finalize(self, lib.walls_destroy, self.handle)
        self._lib = lib

    def localize(self, scan_points, guess, iterations=20, max_distance=0.3):
        return icp_localize(scan_points, guess, self, iterations=iterations,
                            max_distance=max_distance)

    def relocalize(self, scan_points, guess, xy_range=3.0, xy_step=0.25,
                   yaw_range=1.0, yaw_step=0.1, keep=10):
        return relocalize(scan_points, guess, self, xy_range=xy_range, xy_step=xy_step,
                          yaw_range=yaw_range, yaw_step=yaw_step, keep=keep)


def _points_buffer(scan_points):
    data = np.ascontiguousarray(scan_points, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError('scan_points must be (N, 2)')
    return data, data.ctypes.data_as(ct.POINTER(ct.c_double)), data.shape[0]


def icp_localize(scan_points, guess, walls, iterations=20, max_distance=0.3):
    """Same call shape as factory_bot.icp.icp_localize; walls is a NativeIcp."""
    data, ptr, n = _points_buffer(scan_points)
    pose = (ct.c_double * 3)()
    rms, matched, iters = ct.c_double(), ct.c_double(), ct.c_int()
    ok = library().icp_localize(
        ptr, n, (ct.c_double * 3)(*guess), walls.handle, int(iterations), float(max_distance),
        pose, ct.byref(rms), ct.byref(matched), ct.byref(iters))
    if not ok:
        raise RuntimeError('native icp_localize failed')
    return (float(pose[0]), float(pose[1]), float(pose[2])), {
        'rms': float(rms.value), 'matched': float(matched.value), 'iterations': int(iters.value)}


def relocalize(scan_points, guess, walls, xy_range=3.0, xy_step=0.25,
               yaw_range=1.0, yaw_step=0.1, keep=10):
    """Same call shape as factory_bot.icp.relocalize; walls is a NativeIcp."""
    data, ptr, n = _points_buffer(scan_points)
    pose = (ct.c_double * 3)()
    rms, matched, iters = ct.c_double(), ct.c_double(), ct.c_int()
    ok = library().icp_relocalize(
        ptr, n, (ct.c_double * 3)(*guess), walls.handle,
        float(xy_range), float(xy_step), float(yaw_range), float(yaw_step), int(keep),
        pose, ct.byref(rms), ct.byref(matched), ct.byref(iters))
    if not ok:
        raise RuntimeError('native icp_relocalize failed')
    return (float(pose[0]), float(pose[1]), float(pose[2])), {
        'rms': float(rms.value), 'matched': float(matched.value), 'iterations': int(iters.value)}
