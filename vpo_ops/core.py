"""Exact set reference and host side of the compressed projection kernel."""
from collections import defaultdict
from operator import index
from typing import Iterable
import numpy as np

Point = tuple[int, int, int]
Points = Iterable[Iterable[int]]
_MAX_WORDS = 64 * 1024 * 1024  # 256 MiB per packed buffer
_MAX_GHOSTS = 2_000_000


def _integer(v):
    if isinstance(v, (bool, np.bool_)):
        raise TypeError("boolean coordinates are ambiguous")
    return index(v)


def _check_array(points):
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected a matrix of shape (n, 3)")
    if points.dtype.kind not in "iu":
        raise TypeError("expected an integer array")


def _points(points: Points) -> set[Point]:
    if isinstance(points, np.ndarray):
        _check_array(points)
        return set(map(tuple, points.tolist()))
    return {(_integer(x), _integer(y), _integer(z)) for x, y, z in points}


def _reference(pts):
    xy, xz, yz = set(), defaultdict(set), defaultdict(set)
    for x, y, z in pts:
        xy.add((x, y))
        xz[x].add(z)
        yz[y].add(z)
    ghosts = []
    for x, y in xy:
        for z in xz[x] & yz[y]:
            if (x, y, z) not in pts:
                if len(ghosts) >= _MAX_GHOSTS:
                    raise MemoryError("too many ghosts to materialize")
                ghosts.append((x, y, z))
    return tuple(sorted(ghosts))


def _pack(pts):
    # Python integers act as temporary bit vectors. Each axis is compressed
    # independently so the size is unaffected by coordinate magnitude.
    xy = sorted({(x, y) for x, y, z in pts})
    zs = sorted({z for x, y, z in pts})
    words = (len(zs) + 31) // 32
    rows = len(xy)
    xs = {x for x, y in xy}
    ys = {y for x, y in xy}
    first = 2 * rows + (len(xs) + len(ys)) * words
    size = first + rows * words
    if size > _MAX_WORDS:
        raise MemoryError("compressed projection exceeds 256 MiB per buffer")
    xi = {x: i for i, x in enumerate(xs)}
    yi = {y: len(xs) + i for i, y in enumerate(ys)}
    zi = {z: i for i, z in enumerate(zs)}
    ti = {pair: len(xs) + len(ys) + i for i, pair in enumerate(xy)}
    masks = [0] * (len(xs) + len(ys) + rows)
    for x, y, z in pts:
        bit = 1 << zi[z]
        masks[xi[x]] |= bit
        masks[yi[y]] |= bit
        masks[ti[x, y]] |= bit
    buf = np.empty(size, dtype="<u4")
    for i, (x, y) in enumerate(xy):
        buf[2*i] = 2*rows + xi[x]*words
        buf[2*i+1] = 2*rows + yi[y]*words
    # Write each row independently to bound transient memory.
    raw = memoryview(buf).cast("B")[8*rows:]
    stride = words * 4
    for i, mask in enumerate(masks):
        raw[i*stride:(i+1)*stride] = mask.to_bytes(stride, "little")
    return buf, first, words, xy, zs


def _compress(column):
    """Sorted dictionary encoding. Bound the dense histogram for sparse axes."""
    lo, hi = int(column.min()), int(column.max())
    if hi - lo < min(4_000_000, 4 * len(column) + 256):
        # Promote narrow types without changing the range of uint64 values.
        dtype = np.uint64 if column.dtype.kind == "u" else np.int64
        base = dtype(lo)
        keys = (column.astype(dtype, copy=False) - base).astype(np.intp)
        used = np.bincount(keys) > 0
        values = np.flatnonzero(used).astype(dtype) + base
        return values, (np.cumsum(used) - 1)[keys]
    values, ranks = np.unique(column, return_inverse=True)
    return values, ranks.reshape(-1)


def _pack_array(points):
    (xs, x), (ys, y), (zs, z) = map(_compress, points.T)
    pairs, row = _compress(x * len(ys) + y)
    px, py = divmod(pairs, len(ys))
    buf, first, words = _mask_buffer(len(xs), len(ys), x, y, z, row, px, py, zs)
    xy = list(zip(xs[px].tolist(), ys[py].tolist()))
    return buf, first, words, xy, zs.tolist()


def _mask_buffer(nx, ny, x, y, z, row, px, py, zs):
    words = (len(zs) + 31) // 32
    start = 2 * len(px)
    ybase = start + nx * words
    first = ybase + ny * words
    size = first + len(px) * words
    if size > _MAX_WORDS:
        raise MemoryError("compressed projection exceeds 256 MiB per buffer")
    buf = np.zeros(size, dtype="<u4")
    buf[:start:2] = start + px * words
    buf[1:start:2] = ybase + py * words
    word = z >> 5
    bit = np.left_shift(np.uint32(1), (z & 31).astype(np.uint32))
    for offset, ids in ((start, x), (ybase, y), (first, row)):
        np.bitwise_or.at(buf, offset + ids * words + word, bit)
    return buf, first, words


def _batch_input(points, offsets):
    arr = np.asarray(points)
    _check_array(arr)
    cuts = np.asarray(offsets)
    if cuts.ndim != 1 or cuts.dtype.kind not in "iu" or len(cuts) < 2:
        raise ValueError("offsets must be an integer vector with at least two entries")
    if cuts[0] != 0 or cuts[-1] != len(arr) or np.any(cuts[1:] < cuts[:-1]):
        raise ValueError("offsets must increase from zero to the point count")
    return arr, cuts.astype(np.intp, copy=False)


def _pack_batch(points, cuts):
    # Prefix both axes by exposure id. XY rows can only read XZ and YZ
    # words from the same exposure, even if the coordinates coincide.
    (xs, x), (ys, y), (zs, z) = map(_compress, points.T)
    group = np.repeat(np.arange(len(cuts) - 1, dtype=np.int64), np.diff(cuts))
    nx, ny = len(xs), len(ys)
    groups = len(cuts)-1
    # A compact Cartesian domain admits a much cheaper index than the square
    # of the group count. For sparse coordinates compress occupied pairs only.
    if (groups*(nx+ny) <= 2*len(points) and
            (groups*(nx+ny)+len(points))*((len(zs)+31)//32) + 2*len(points) <= _MAX_WORDS):
        gx, gy = np.arange(groups*nx), np.arange(groups*ny)
        x = group*nx + x
        pairs, row = _compress(x*ny + y)
        y = group*ny + y
        px, py = divmod(pairs, ny)
        py += (px // nx)*ny
    else:
        gx, x = _compress(group * nx + x)
        gy, y = _compress(group * ny + y)
        if len(gx) * len(gy) > np.iinfo(np.int64).max:
            raise MemoryError("too many axis pairs")
        pairs, row = _compress(x * len(gy) + y)
        px, py = divmod(pairs, len(gy))
    buf, first, words = _mask_buffer(len(gx), len(gy), x, y, z, row, px, py, zs)
    return buf, first, words, (gx[px], gy[py], xs, ys, zs, len(cuts)-1)


def _decode_batch(out, words, axes):
    gx, gy, xs, ys, zs, groups = axes
    result = [[] for _ in range(groups)]
    total = 0
    for i in np.flatnonzero(out):
        row, w = divmod(int(i), words)
        h, a = divmod(int(gx[row]), len(xs))
        x, y = int(xs[a]), int(ys[int(gy[row]) % len(ys)])
        bits = int(out[i])
        while bits:
            total += 1
            if total > _MAX_GHOSTS:
                raise MemoryError("too many ghosts to materialize")
            z = int(zs[w*32 + (bits & -bits).bit_length() - 1])
            result[h].append((x, y, z))
            bits &= bits - 1
    return tuple(map(tuple, result))


def _decode(out, words, xy, zs):
    found = []
    for i in np.flatnonzero(out):
        row, w = divmod(int(i), words)
        bits = int(out[i])
        while bits:
            if len(found) >= _MAX_GHOSTS:
                raise MemoryError("too many ghosts to materialize")
            z = zs[w*32 + (bits & -bits).bit_length() - 1]
            found.append((*xy[row], z))
            bits &= bits - 1
    return tuple(found)


class Detector:
    """Reuse a device module across calls on the same thread. Use as a context manager."""

    def __init__(self, backend="cpu"):
        if backend not in ("cpu", "cuda", "hip"):
            raise ValueError("backend must be cpu, cuda or hip")
        self.backend = backend
        self._device = None
        self._open = False

    def __enter__(self):
        if self._open:
            raise RuntimeError("detector already open")
        if self.backend != "cpu":
            from ._device import Device
            self._device = Device(self.backend)
        self._open = True
        return self

    def detect(self, points: Points) -> tuple[Point, ...]:
        """Return all unintended XYZ intersections sorted lexicographically."""
        if not self._open:
            raise RuntimeError("use 'with Detector(...) as detector:'")
        if self._device is None:
            return _reference(_points(points))
        if isinstance(points, np.ndarray):
            _check_array(points)
            if len(points) == 0:
                return ()
            buf, first, words, xy, zs = _pack_array(np.asarray(points))
        else:
            pts = _points(points)
            if not pts:
                return ()
            buf, first, words, xy, zs = _pack(pts)
        self._device.launch(buf, first, words)
        return _decode(buf[first:], words, xy, zs)

    def detect_batch(self, points, offsets) -> tuple[tuple[Point, ...], ...]:
        """Detect independent exposures in one launch, preserving empty groups."""
        if not self._open:
            raise RuntimeError("use a Detector context")
        arr, cuts = _batch_input(points, offsets)
        if not len(arr):
            return ((),) * (len(cuts) - 1)
        if self._device is None:
            result, size = [], 0
            for lo, hi in zip(cuts, cuts[1:]):
                found = _reference(_points(arr[lo:hi]))
                size += len(found)
                if size > _MAX_GHOSTS:
                    raise MemoryError("too many ghosts to materialize")
                result.append(found)
            return tuple(result)
        buf, first, words, axes = _pack_batch(arr, cuts)
        self._device.launch(buf, first, words)
        return _decode_batch(buf[first:], words, axes)

    def __exit__(self, *exc):
        self._open = False
        if self._device is not None:
            device, self._device = self._device, None
            device.close()


def detect_ghosts(points: Points, *, backend="cpu") -> tuple[Point, ...]:
    """Detect ghosts for a single exposure. Duplicate coordinates are idempotent."""
    with Detector(backend) as detector:
        return detector.detect(points)
