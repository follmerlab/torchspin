"""B189: the EasySpin comparisons moved by the centered bins (B85) are strict xfail, so
they only had to fail: an error of any size passed.  ``_b85.bound_problem`` compares the
numbers of the failing assertion with the stored ones; conftest turns a comparison that
got worse by more than ``_b85.BOUND_FACTOR`` into a failure."""
import pytest

from torchspin.tests import _b85

RESIDUAL = ("vs centered EasySpin: ('lw_0', 0.03918690295022552) (vs stored EasySpin: "
            "('lw_0', 0.13883535139714628)); the tolerance was calibrated to EasySpin box binning")
MOVED = "0.9.35: cupc_grid19: cosine 0.98611; 0.9.34 passed; also vs centered EasySpin: cupc_grid19: cosine 0.99991"
RATIO = "0.9.35: assert (4.688116650752188e-06 / 0.0003118499097152112) < 1e-09; 0.9.34 passed"


def test_every_registry_entry_carries_a_number():
    for table in (_b85.MOVED, _b85.CENTERED_RESIDUAL):
        for nid, detail in table.items():
            msg = _b85.measured_message(detail)
            assert msg is not None and _b85._FLOAT.search(msg), nid


@pytest.mark.parametrize('detail,message', [
    (RESIDUAL, "('lw_0', 0.03918690295022552)"),
    (RESIDUAL, "('lw_0', np.float64(0.0391869029502))\nassert np.float64(0.039) < 1e-3"),
    (RESIDUAL, "('lw_0', 0.045)"),               # 1.15 x
    (RESIDUAL, "('lw_0', 0.001)"),               # better
    (MOVED, "cupc_grid19: cosine 0.98611"),
    (MOVED, "cupc_grid19: cosine 0.98400"),      # 1 - cos: 1.15 x
    (RATIO, "assert (np.float64(4.688116650729962e-06) / np.float64(0.0003118499097152112)) < 1e-09"),
])
def test_within_bound(detail, message):
    assert _b85.bound_problem(detail, message) is None


@pytest.mark.parametrize('detail,message', [
    (RESIDUAL, "('lw_0', 0.05)"),                # 1.28 x
    (RESIDUAL, "('lw_0', 0.39)"),                # 10 x
    (RESIDUAL, "('lw_0', -0.039)"),              # sign
    (MOVED, "cupc_grid19: cosine 0.98000"),      # 1 - cos: 1.44 x
    (MOVED, "cupc_grid19: cosine -0.98611"),     # sign
    (MOVED, "cupc_grid19: amplitude ratio 0.98611"),      # another assertion
    (MOVED, ""),
    (RATIO, "assert (7.03e-06 / 0.0003118499097152112) < 1e-09"),        # residual x 1.5
    (RATIO, "assert (7.03e-06 / 0.00046777) < 1e-09"),                   # spectrum x 1.5
    ("no measured numbers here", "('lw_0', 0.039)"),
])
def test_outside_bound(detail, message):
    assert _b85.bound_problem(detail, message) is not None
