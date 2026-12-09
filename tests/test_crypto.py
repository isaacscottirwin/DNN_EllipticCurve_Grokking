"""Fixed ElGamal vectors and small proper subgroups."""
import pytest
from conftest import MULTIPLES
from crypto import EllipticCurveElGamal
from ecc import EllipticCurve


def test_keys_and_ciphertext(crypto, monkeypatch):
    draws = iter([6, 2])  # private key 7, nonce 3
    monkeypatch.setattr("crypto.secrets.randbelow", lambda n: next(draws))
    k, Q = crypto.generate_keys()
    assert (k, Q) == (7, (0, 6))
    # M=4G; C1=3G; C2=(4+3*7)G=6G.
    C1, C2 = crypto.encrypt((3, 1), Q)
    assert (C1, C2) == ((10, 6), (16, 13))
    assert crypto.decrypt(C1, C2, k) == (3, 1)
    for draw, expected in [(0, (1, (5, 1))), (17, (18, (5, 16)))]:
        monkeypatch.setattr("crypto.secrets.randbelow", lambda n: draw)  # noqa: B023
        assert crypto.generate_keys() == expected


def test_all_messages_and_infinity(crypto, monkeypatch):
    monkeypatch.setattr("crypto.secrets.randbelow", lambda n: 2)
    for i, M in enumerate(MULTIPLES):
        C1, C2 = crypto.encrypt(M, (0, 6))
        assert C1 == (10, 6)
        assert C2 == MULTIPLES[(i + 21) % 19]
        assert crypto.decrypt(C1, C2, 7) == M
    assert crypto.is_in_subgroup(None)
    assert not crypto.is_in_subgroup((0, 0))
    for Q in [None, (0, 0)]:
        with pytest.raises(ValueError, match="public key"):
            crypto.encrypt((5, 1), Q)
    with pytest.raises(ValueError, match="subgroup"):
        crypto.encrypt((0, 0), (5, 1))


def test_proper_subgroup_and_generator_validation(monkeypatch, curve):
    for G in [None, (0, 0)]:
        with pytest.raises(ValueError):
            EllipticCurveElGamal(curve, G)
    small = EllipticCurve(0, 1, 7)  # #E=12, ord((0,1))=3, ord((1,3))=6.
    monkeypatch.setattr(small, "_sage_order", lambda P=None: 12 if P is None else 3 if P == (0, 1) else 6)
    crypto = EllipticCurveElGamal(small, (0, 1))
    assert all(crypto.is_in_subgroup(P) for P in [None, (0, 1), (0, 6)])
    assert not crypto.is_in_subgroup((1, 3))
    with pytest.raises(ValueError, match="subgroup"):
        crypto.encrypt((1, 3), (0, 1))
    with pytest.raises(ValueError, match="public key"):
        crypto.encrypt(None, (1, 3))
    with pytest.raises(ValueError, match="prime"):
        EllipticCurveElGamal(small, (1, 3))
    torsion = EllipticCurve(1, 0, 5)  # E = {O,(0,0),(2,0),(3,0)}.
    monkeypatch.setattr(torsion, "_sage_order", lambda P=None: 4 if P is None else 2)
    with pytest.raises(ValueError, match="squared"):
        EllipticCurveElGamal(torsion, (0, 0))
    for operation, value in [(crypto.encode, "A"), (crypto.decode, [])]:
        with pytest.raises(ValueError, match="16"):
            operation(value)


def test_encoding_and_text_recovery(crypto, monkeypatch):
    # UTF-8 A=0x41, é=0xc3a9, NUL=0x00.
    expected = [(3, 1), (5, 1), (0, 11), (10, 6), (7, 11), (7, 6), None, None]
    assert crypto.encode("Aé\0") == expected
    assert crypto.decode(expected) == "Aé\0"
    monkeypatch.setattr("crypto.secrets.randbelow", lambda n: 2)
    for message in ["", "Hello!", "é🙂\n\0"]:
        recovered = [crypto.decrypt(*crypto.encrypt(P, (0, 6)), 7)
                     for P in crypto.encode(message)]
        assert crypto.decode(recovered) == message
    with pytest.raises(ValueError):
        crypto.decode([(5, 1)])
    with pytest.raises(KeyError):
        crypto.decode([(10, 11), None])  # 16G is not a nibble.
    with pytest.raises(UnicodeDecodeError):
        crypto.decode([(3, 16), (3, 16)])  # byte 0xff
