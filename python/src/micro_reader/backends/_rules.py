"""Every backend's own rules in Rust (Workplan MR19 / MR56): ``@rule`` on a backend's
``sniff``, ``may_index``, ``may_own`` or ``owner`` asks micro-reader-core
(``formats::rules``) on the format's Rust route, and runs the function itself -- the
reference -- on the Python route (``__wrapped__`` is the function).  A format read only in
Rust (DICOM, MIRAX, VMS, PTU, NRRD) asks Rust whenever micro-reader-core is there.
"""
from __future__ import annotations

import functools
import sys
import warnings

from .. import _parts, _routes
from .._errors import CompositeWarning, MicroReaderError

#: backend -> its route's switch (``MICRO_READER_<SWITCH>``); None: read in Rust only
SWITCHES = {
    "vsi": "VSI", "flex": "FLEX", "dicom": None, "mrxs": None, "vms": None, "ptu": None, "nrrd": None,
    "tiff": "TIFF", "czi": "CZI", "luxendo": "HDF5", "bdv": "BDV", "oir": "OIR", "omp2info": "OIR",
    "oif": "OIF", "harmony": "HARMONY", "columbus": "HARMONY", "scanr": "SCANR", "cellomics": "CELLOMICS",
    "jdce": "JDCE", "metaxpress": "METAXPRESS", "metamorph": "METAMORPH", "micromanager": "MICROMANAGER",
    "incell": "INCELL", "cv7000": "CV7000", "companion": "COMPANION", "ndpis": "NDPIS", "ics": "ICS",
    "raster": "RASTER", "klb": "KLB", "dv": "DV", "mrc": "MRC",
}
#: what the Rust owner rules warn, by kind
WARNINGS = {"composite": CompositeWarning}


def _core(backend: str):
    """micro-reader-core when *backend*'s rules run in Rust, else None."""
    switch = SWITCHES.get(backend, "")
    if switch == "" or (switch is not None and not _routes.rust(switch)):
        return None
    try:
        import micro_reader_core as core
    except ImportError:
        return None
    return core if hasattr(core, "rules_sniff") else None


def _owner(core, backend: str, path: str, head):
    answer = core.owner_part(backend, path, None if head is None else bytes(head))
    for kind, text in answer["warnings"]:
        warnings.warn(WARNINGS.get(kind, UserWarning)(text), stacklevel=4)
    if answer["error"] is not None:
        raise MicroReaderError(answer["error"])
    part = answer["part"]
    return None if part is None else _parts.Part(*part)


def rule(fn):
    """The backend's rule *fn* (``sniff``, ``may_index``, ``may_own``, ``owner``) in Rust on
    its format's Rust route."""
    kind = fn.__name__
    backend = sys.modules[fn.__module__].NAME

    @functools.wraps(fn)
    def ruled(*args):
        core = _core(backend)
        if core is None:
            return fn(*args)
        if kind == "sniff":
            head, path = args
            found = core.rules_sniff(backend, bytes(head), str(path))
        elif kind == "may_index":
            found = core.rules_may_index(backend, args[0])
        elif kind == "may_own":
            folder, name, folders = args
            got = core.rules_may_own(backend, folder, name)
            found = None if got is None else (got[0] or (bool(got[1]) and any(
                n in folders.names(folder) for n in got[1])))
        else:                                       # owner
            return _owner(core, backend, *args)
        return fn(*args) if found is None else found

    return ruled
