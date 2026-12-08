"""One lock for direct ``netCDF4`` reads, shared with xarray's own.

The HDF5 library in the runtime is not thread-safe. xarray serializes its own
netCDF4 access behind ``NETCDF4_PYTHON_LOCK``, but a direct ``netCDF4.Dataset``
bypasses it. Snakemake runs ``run:`` blocks as threads of one process, so two
such jobs reading netCDF files at once can corrupt each other's reads: on
2026-12-08 the two WF4 indicator sets of a Gabon-Ntoum run (rule 4.08) saw a
grid's variable list wrong, then the process died with an access violation
(0xC0000005) and left its Snakemake lock behind. Validating the same grids from
two threads reproduced the crash; from one thread it never occurred.

Hold :func:`netcdf4_lock` around every direct ``netCDF4.Dataset`` use. It is
xarray's lock, so direct reads and xarray reads in other threads also exclude
each other. It is not reentrant: open no xarray dataset while holding it.
"""

from __future__ import annotations

import threading

_FALLBACK = threading.Lock()


def netcdf4_lock():
    """The process-wide lock for netCDF4/HDF5 calls (xarray's, when installed)."""
    try:
        from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK
    except ImportError:  # pragma: no cover -- xarray ships with the toolbox
        return _FALLBACK
    return NETCDF4_PYTHON_LOCK
