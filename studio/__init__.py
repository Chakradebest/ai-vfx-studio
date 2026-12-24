import sys as _sys

__version__ = "0.1.4"


def _share_openmp() -> None:
    """macOS, run from source: let COLMAP and PyTorch use one OpenMP library.

    Each package brings its own libomp.dylib, and OpenMP ends the process when a second copy starts. So COLMAP's copy becomes a
    link to PyTorch's. The packaged app needs nothing: PyInstaller already keeps only one.
    """
    import importlib.util
    from pathlib import Path
    found = []
    for name in ("torch", "pycolmap"):
        spec = importlib.util.find_spec(name)
        root = Path(spec.origin).parent if spec and spec.origin else None
        found.append(next(iter(sorted(root.rglob("libomp.dylib"))), None) if root else None)
    keep, other = found
    if keep and other and keep.resolve() != other.resolve():
        link = other.with_name(".libomp.link")
        link.unlink(missing_ok=True)
        link.symlink_to(keep.resolve())
        link.replace(other)


if _sys.platform == "darwin" and not getattr(_sys, "frozen", False):
    try:
        _share_openmp()
    except OSError:  # read-only install: the packages stay as they are, and only using both at once fails
        pass
