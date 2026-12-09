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


# The complete small group needs only 19 scalar cases and 361 additions.
def test_fixed_group_table(curve):
    from conftest import MULTIPLES
    for i, P in enumerate(MULTIPLES):
        assert curve.is_point_on_curve(P)
        assert curve.negate(P) == MULTIPLES[-i % 19]
        assert curve.scalar_multiplication(i, (5, 1)) == P
        assert curve.scalar_multiplication(i + 19, (5, 1)) == P
        for j, Q in enumerate(MULTIPLES):
            assert curve.addition(P, Q) == MULTIPLES[(i + j) % 19]
    # Independently count solutions of the defining equation.
    points = {None} | {(x, y) for x in range(17) for y in range(17)
                       if y*y % 17 == (x*x*x + 2*x + 2) % 17}
    assert points == set(MULTIPLES)


def test_edges_and_identities(curve):
    import pytest
    P, Q, R = (5, 1), (6, 3), (10, 6)
    assert curve.addition(curve.addition(P, Q), R) == (16, 13)
    assert curve.addition(P, curve.addition(Q, R)) == (16, 13)
    assert curve.scalar_multiplication(7, None) is None
    assert curve.addition((22, 18), Q) == (10, 6)
    assert curve.is_point_on_curve((22, 18))
    assert curve.negate((22, 18)) == (5, 16)
    assert curve.scalar_multiplication(10**12, P) == (0, 6)  # 10**12 % 19 = 7
    with pytest.raises(ValueError):
        curve.scalar_multiplication(-1, P)
    two_torsion = EllipticCurve(1, 0, 5)
    assert two_torsion.addition((0, 0), (0, 0)) is None
    assert two_torsion.negate((0, 0)) == (0, 0)


def test_invalid_curves():
    import pytest
    for A, B, p in [(2, 2, 3), (2, 2, 15), (0, 0, 17)]:
        with pytest.raises(ValueError):
            EllipticCurve(A, B, p)


def test_noninvertible_zero():
    import pytest
    for zero in [0, 17, -17]:
        with pytest.raises(ZeroDivisionError):
            mod_inverse(zero, 17)
        with pytest.raises(ZeroDivisionError):
            mod_divsion(3, zero, 17)
    assert mod_inverse(-3, 17) == 11
    assert mod_divsion(-6, 3, 17) == 15
