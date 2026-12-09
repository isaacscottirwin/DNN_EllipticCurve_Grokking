"""Elliptic curve arithmetic and group operations."""
import json
import math
import operator
import os
import subprocess

import gmpy2

_SAGE_ORDER_SCRIPT = """
import json
import sys
from sage.all import EllipticCurve, GF, Integer

data = json.load(sys.stdin)
curve = EllipticCurve(GF(Integer(data['p'])),
                      [Integer(data['A']), Integer(data['B'])])
point = data['point']
order = curve.cardinality() if point is None else curve(
    [Integer(coordinate) for coordinate in point]).order()
print(json.dumps({'order': str(order)}))
"""


def mod_inverse(a, p):
    """
    Using Fermat's little Thm:
    b = a^(p-2) mod p
    where b = a^-1 defined as ab = 1 mod p 
    where p is prime
    """
    if a % p == 0:
        raise ZeroDivisionError("Zero has no modular inverse")
    return a**(p-2) % p

def mod_divsion(a, b, p):
    b_mod_p_inv = mod_inverse(b % p, p)
    return (a * b_mod_p_inv) % p

def reduce_coordinate(x, p):
    return x % p

class EllipticCurve:
    def __init__(self, A, B, p):
        if p <= 3 or not gmpy2.is_prime(p):
            raise ValueError(f"p: {p} is either not prime or is less than (or equal) to 3")

        discriminant = 4*A**3 + 27*B**2
        if discriminant % p == 0:
            raise ValueError(f"discriminant: {discriminant} mod p = 0, please choose different combination of A and B")

        self.A = A % p
        self.B = B % p
        self.p = p
        self.E = lambda x: (x**3 + A*x + B) % p
        self.O = None

    def _reduce_P_coordinates(self, P):
        x, y = P
        return reduce_coordinate(x, self.p), reduce_coordinate(y, self.p)
    
    def is_point_on_curve(self, P):
        if P == self.O:
            return True
        x, y = self._reduce_P_coordinates(P)
        return y**2 % self.p == self.E(x)

    def negate(self,P):
        if P == self.O:
            return self.O
        x, y = self._reduce_P_coordinates(P)
        return (x, -y % self.p)

    def addition(self, P, Q):
        if P == self.O:
            return Q
        elif Q == self.O:
            return P

        x_1, y_1 = self._reduce_P_coordinates(P)
        x_2, y_2 = self._reduce_P_coordinates(Q)

        if x_1 == x_2 and y_1 == (-y_2) % self.p:
            return self.O

        if (x_1, y_1) == (x_2, y_2):
            lamb = mod_divsion(3 * x_1**2 + self.A, 2 * y_1, self.p)
        else:
            lamb = mod_divsion(y_2 - y_1, x_2 - x_1, self.p)

        x_3 = (lamb**2 - x_1 - x_2) % self.p
        y_3 = (lamb * (x_1 - x_3) - y_1) % self.p

        return (x_3, y_3)

    def scalar_multiplication(self, k, P):
        if k < 0:
            raise ValueError(f"k: {k} must be nonnegative")

        R = self.O
        Q = P

        while k > 0:
            if k % 2 != 0:
                R = self.addition(R, Q)
            Q = self.addition(Q, Q)
            k //= 2

        return R
    
    # sage stuff is written with codex this goes over my head
    def curve_order(self):
        """Return #E(F_p), including infinity, using an external SageMath."""
        return self._sage_order()

    def point_order(self, P):
        """Return the additive order of P; infinity has order 1.

        Coordinates must be integers and are reduced modulo p. Off-curve
        points raise ValueError. Finite point orders are computed by SageMath.
        """
        if P is self.O:
            return 1
        try:
            x, y = P
            P = (operator.index(x) % self.p, operator.index(y) % self.p)
        except (TypeError, ValueError) as exc:
            raise ValueError("P must be a pair of integer coordinates or None") from exc
        if not self.is_point_on_curve(P):
            raise ValueError("P is not on this elliptic curve")
        return self._sage_order(P)

    def _sage_order(self, P=None):
        """Run Sage's Python separately; never import Sage into this venv."""
        executable = os.environ.get("SAGE_EXECUTABLE", "sage")
        timeout = float(os.environ.get("SAGE_TIMEOUT", "300"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("SAGE_TIMEOUT must be a positive finite number of seconds")
        payload = {
            "A": str(operator.index(self.A)),
            "B": str(operator.index(self.B)),
            "p": str(operator.index(self.p)),
            "point": None if P is None else [str(operator.index(c)) for c in P],
        }
        # Avoid injecting the active virtual environment into Sage's Python.
        env = os.environ.copy()
        for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(name, None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"  # Preserve signed macOS app bundles.
        try:
            result = subprocess.run(
                [executable, "-python", "-c", _SAGE_ORDER_SCRIPT],
                input=json.dumps(payload), capture_output=True, text=True,
                check=True, timeout=timeout, env=env,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "SageMath was not found. Install it separately and put sage on "
                "PATH, or set SAGE_EXECUTABLE to its executable path."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"SageMath order calculation exceeded {timeout:g} seconds; "
                "increase SAGE_TIMEOUT for expensive curves."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"SageMath order calculation failed: {exc.stderr.strip()}") from exc
        try:
            order = int(json.loads(result.stdout)["order"])
            if order < 1:
                raise ValueError("nonpositive order")
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Invalid order response from SageMath: {result.stdout!r}") from exc
        return order
