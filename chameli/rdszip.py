"""Read ``.rds`` files that were packed into a sibling per-folder zip.

A folder ``<dir>/`` of loose ``.rds`` files may be replaced by ``<dir>.zip``
(STORED, no recompression; see ``utilities/pack_rds_days.py``). These helpers map
``<dir>/<name>.rds`` to member ``<name>.rds`` of ``<dir>.zip`` so callers keep
using plain paths. A loose file, when present, always wins over the zip.
"""

from __future__ import annotations

import os
import tempfile
import threading
import zipfile
from pathlib import Path

import pyreadr

_SHM = Path("/dev/shm")
_MAX_OPEN = 64
_lock = threading.Lock()
# zip path -> (mtime_ns, size, ZipFile); re-opened when the zip on disk changes.
_open: dict[str, tuple[int, int, zipfile.ZipFile]] = {}


def zip_path_for_dir(directory: str | os.PathLike) -> Path:
    d = Path(directory)
    return d.with_name(d.name + ".zip")


def zip_member_for(path: str | os.PathLike) -> tuple[Path, str] | None:
    """Return (zip_path, member_name) for ``<dir>/<name>`` if ``<dir>.zip`` exists."""
    p = Path(path)
    z = zip_path_for_dir(p.parent)
    if not z.is_file():
        return None
    return z, p.name


def _zipfile(z: Path) -> zipfile.ZipFile:
    st = z.stat()
    key = str(z)
    with _lock:
        cur = _open.get(key)
        if cur is not None and cur[0] == st.st_mtime_ns and cur[1] == st.st_size:
            return cur[2]
        if cur is not None:
            _open.pop(key)  # stale handle; dropped (not closed) so in-flight reads finish
        if len(_open) >= _MAX_OPEN:
            _open.pop(next(iter(_open)))
        zf = zipfile.ZipFile(z)
        _open[key] = (st.st_mtime_ns, st.st_size, zf)
        return zf


def read_bytes(path: str | os.PathLike) -> bytes | None:
    """Bytes of the packed member for ``path``; None if not packed. CRC is checked."""
    hit = zip_member_for(path)
    if hit is None:
        return None
    z, name = hit
    try:
        return _zipfile(z).read(name)
    except KeyError:
        return None


def exists(path: str | os.PathLike) -> bool:
    """True if ``path`` exists loose or inside its sibling zip."""
    if os.path.exists(path):
        return True
    hit = zip_member_for(path)
    if hit is None:
        return False
    z, name = hit
    try:
        _zipfile(z).getinfo(name)
        return True
    except KeyError:
        return False


def listdir(directory: str | os.PathLike) -> list[str]:
    """Sorted file names from the loose folder plus its sibling zip."""
    d = Path(directory)
    names: set[str] = set(os.listdir(d)) if d.is_dir() else set()
    z = zip_path_for_dir(d)
    if z.is_file():
        names.update(i.filename for i in _zipfile(z).infolist() if not i.is_dir())
    return sorted(names)


def list_subdirs(root: str | os.PathLike) -> list[str]:
    """Sorted names of day/expiry folders under ``root``: real folders plus ``<name>.zip`` stems."""
    r = Path(root)
    if not r.is_dir():
        return []
    names: set[str] = set()
    for p in r.iterdir():
        if p.is_dir():
            names.add(p.name)
        elif p.suffix == ".zip" and p.is_file():
            names.add(p.stem)
    return sorted(names)


def has_day(root: str | os.PathLike, name: str) -> bool:
    """True if ``root/name`` exists as a folder or as ``root/name.zip``."""
    r = Path(root)
    return (r / name).is_dir() or (r / f"{name}.zip").is_file()


def _tmp_dir() -> str:
    if _SHM.is_dir() and os.access(_SHM, os.W_OK):
        return str(_SHM)
    return tempfile.gettempdir()


def read_r_from_zip(path: str | os.PathLike):
    """``pyreadr.read_r`` result for a packed ``.rds``; None if ``path`` is not packed."""
    raw = read_bytes(path)
    if raw is None:
        return None
    fd, tmp = tempfile.mkstemp(suffix=".rds", dir=_tmp_dir())
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        return pyreadr.read_r(tmp)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
