"""Basic arithmetic tests on y² = x³ + 2x + 2 over F17."""

from ecc import EllipticCurve, mod_divsion, mod_inverse, reduce_coordinate


def test_mod_inverse():
    cases = [
        (1, 17, 1),
        (2, 17, 9),
        (3, 17, 6),
        (16, 17, 16),
    ]
    for a, p, expected in cases:
        assert mod_inverse(a, p) == expected


def test_mod_divsion():
    cases = [
        (6, 3, 17, 2),
        (5, 2, 17, 11),
        (0, 3, 17, 0),
        (6, 20, 17, 2),
    ]
    for a, b, p, expected in cases:
        assert mod_divsion(a, b, p) == expected


def test_reduce_coordinate():
    cases = [
        (0, 17, 0),
        (5, 17, 5),
        (17, 17, 0),
        (22, 17, 5),
        (-1, 17, 16),
    ]
    for x, p, expected in cases:
        assert reduce_coordinate(x, p) == expected


def test_init():
    curve = EllipticCurve(2, 2, 17)
    assert curve.A == 2
    assert curve.B == 2
    assert curve.p == 17
    assert curve.O is None


def test_reduce_P_coordinates():
    curve = EllipticCurve(2, 2, 17)
    cases = [
        ((5, 1), (5, 1)),
        ((22, 18), (5, 1)),
        ((-12, -16), (5, 1)),
    ]
    for point, expected in cases:
        value = curve._reduce_P_coordinates(point)
        assert value == expected


def test_is_point_on_curve():
    curve = EllipticCurve(2, 2, 17)
    cases = [
        (None, True),
        ((5, 1), True),
        ((6, 3), True),
        ((0, 0), False),
    ]
    for point, expected in cases:
        assert curve.is_point_on_curve(point) == expected


def test_negate():
    curve = EllipticCurve(2, 2, 17)
    cases = [
        (None, None),
        ((5, 1), (5, 16)),
        ((5, 16), (5, 1)),
    ]
    for point, expected in cases:
        assert curve.negate(point) == expected


def test_addition():
    curve = EllipticCurve(2, 2, 17)
    cases = [
        (None, None, None),
        ((5, 1), None, (5, 1)),
        (None, (5, 1), (5, 1)),
        ((5, 1), (5, 16), None),
        ((5, 1), (5, 1), (6, 3)),
        ((5, 1), (6, 3), (10, 6)),
        ((6, 3), (5, 1), (10, 6)),
    ]
    for point, other, expected in cases:
        assert curve.addition(point, other) == expected


def test_scalar_multiplication():
    curve = EllipticCurve(2, 2, 17)
    cases = [
        (0, (5, 1), None),
        (1, (5, 1), (5, 1)),
        (2, (5, 1), (6, 3)),
        (3, (5, 1), (10, 6)),
        (19, (5, 1), None),
    ]
    for k, point, expected in cases:
        assert curve.scalar_multiplication(k, point) == expected
