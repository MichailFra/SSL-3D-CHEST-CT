"""Checks the pylidc compatibility layer and nodule grouping.

Uses only pylidc's bundled annotation database, so no DICOM download is needed.
"""

import pytest

pytest.importorskip("pylidc")

from ssl3dct import lidc  # noqa: E402


def test_nodules_of_first_patient():
    pl = lidc.import_pylidc()
    scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == "LIDC-IDRI-0001").first()
    nodules = lidc.find_nodules(scan)
    assert len(nodules) >= 1
    for nod in nodules:
        assert 1 <= nod["n_readers"] <= 4
        assert all(1 <= r <= 5 for r in nod["ratings"])
        assert len(nod["centroid"]) == 3
