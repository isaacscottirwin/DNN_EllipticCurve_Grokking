"""Order tests: tiny-field enumeration and published 256-bit test vectors."""
import json
import os
import shutil
import subprocess
from unittest.mock import patch

import pytest
from ecc import EllipticCurve


def require_sage():
    if shutil.which(os.environ.get("SAGE_EXECUTABLE", "sage")) is None:
        pytest.skip("Install SageMath or set SAGE_EXECUTABLE for integration tests")


@pytest.mark.sage
def test_curve_order_against_small_field_enumeration():
    require_sage()
    for A, B, p in [(2, 2, 17), (2, 3, 97), (1, 0, 5), (0, 1, 7)]:
        curve = EllipticCurve(A, B, p)
        expected = 1 + sum(
            y * y % p == (x**3 + A * x + B) % p
            for x in range(p) for y in range(p)
        )
        order = curve.curve_order()
        assert type(order) is int
        assert order == expected


@pytest.mark.sage
def test_point_orders_against_fixed_values():
    require_sage()
    for A, B, p, P, expected in [
        (2, 2, 17, (5, 1), 19),
        (2, 3, 97, (3, 6), 5),
        (1, 0, 5, (0, 0), 2),
        (0, 1, 7, (0, 1), 3),
        (0, 1, 7, (1, 3), 6),
    ]:
        assert EllipticCurve(A, B, p).point_order(P) == expected


@pytest.mark.sage
def test_point_order_reduces_coordinates():
    require_sage()
    curve = EllipticCurve(19, -15, 17)
    assert curve.curve_order() == 19
    assert curve.point_order((22, -16)) == 19


@pytest.mark.sage
def test_orders_secp256k1():
    require_sage()
    # SEC 2 v2, section 2.4.1: https://www.secg.org/sec2-v2.pdf
    curve = EllipticCurve(0, 7, 2**256 - 2**32 - 977)
    generator = (
        0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
        0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
    )
    expected = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    assert curve.curve_order() == expected
    assert curve.point_order(generator) == expected


@pytest.mark.sage
def test_orders_p256():
    require_sage()
    # SEC 2 v2, section 2.4.2: generic j-invariant, cofactor 1.
    p = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
    B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
    curve = EllipticCurve(-3, B, p)
    generator = (
        0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
        0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
    )
    expected = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
    assert curve.curve_order() == expected
    assert curve.point_order(generator) == expected


def test_point_order_infinity_needs_no_sage():
    with patch("ecc.subprocess.run") as run:
        assert EllipticCurve(2, 2, 17).point_order(None) == 1
        run.assert_not_called()


def test_point_order_rejects_invalid_points():
    curve = EllipticCurve(2, 2, 17)
    with patch("ecc.subprocess.run") as run:
        for point in [(0, 0), (5,), (5, 1, 2), (5.5, 1), "51"]:
            with pytest.raises(ValueError):
                curve.point_order(point)
        run.assert_not_called()


def test_missing_sage_error():
    with patch("ecc.subprocess.run", side_effect=FileNotFoundError):  # noqa: SIM117
        with pytest.raises(RuntimeError, match="SageMath was not found"):
            EllipticCurve(2, 2, 17).curve_order()


def test_sage_timeout_error():
    with patch("ecc.subprocess.run", side_effect=subprocess.TimeoutExpired("sage", 300)):  # noqa: SIM117
        with pytest.raises(TimeoutError, match="increase SAGE_TIMEOUT"):
            EllipticCurve(2, 2, 17).curve_order()


def test_sage_failure_error():
    failure = subprocess.CalledProcessError(1, "sage", stderr="calculation failed")
    with patch("ecc.subprocess.run", side_effect=failure):  # noqa: SIM117
        with pytest.raises(RuntimeError, match="calculation failed"):
            EllipticCurve(2, 2, 17).curve_order()


def test_sage_invalid_response():
    for output in ["not json", '{}', '{"order": "bad"}', '{"order": "0"}']:
        with patch("ecc.subprocess.run", return_value=subprocess.CompletedProcess([], 0, output)):  # noqa: SIM117
            with pytest.raises(RuntimeError, match="Invalid order response"):
                EllipticCurve(2, 2, 17).curve_order()


def test_sage_transport_preserves_large_integers(monkeypatch):
    monkeypatch.setenv("SAGE_EXECUTABLE", "/path with spaces/sage")
    monkeypatch.setenv("SAGE_TIMEOUT", "600")
    monkeypatch.setenv("PYTHONPATH", "/venv/path")
    p = 2**256 - 2**32 - 977
    expected = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    response = subprocess.CompletedProcess([], 0, json.dumps({"order": str(expected)}))
    with patch("ecc.subprocess.run", return_value=response) as run:
        assert EllipticCurve(0, 7, p).curve_order() == expected
        args, kwargs = run.call_args
        assert args[0][:3] == ["/path with spaces/sage", "-python", "-c"]
        assert json.loads(kwargs["input"])["p"] == str(p)
        assert kwargs["timeout"] == 600
        assert "PYTHONPATH" not in kwargs["env"]
        assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert not kwargs.get("shell", False)


def test_invalid_sage_timeout(monkeypatch):
    for value in ["0", "-1", "nan", "inf", "invalid"]:
        monkeypatch.setenv("SAGE_TIMEOUT", value)
        with pytest.raises(ValueError):
            EllipticCurve(2, 2, 17).curve_order()


def test_small_order_transport(monkeypatch):
    def respond(args, **kwargs):
        payload = json.loads(kwargs["input"])
        assert (payload["A"], payload["B"], payload["p"]) == ("2", "2", "17")
        assert payload["point"] in (None, ["5", "1"])
        return subprocess.CompletedProcess(args, 0, '{"order": "19"}')
    monkeypatch.setattr("ecc.subprocess.run", respond)
    curve = EllipticCurve(2, 2, 17)
    assert curve.curve_order() == 19
    assert curve.point_order((22, -16)) == 19
