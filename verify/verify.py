#!/usr/bin/env python3
r"""Local checks for "Unoriented Identity Rigidity for Complex Planar Billiards
and Resolution of Glutsyuk's Conjectures on k-Reflective Billiards".

Exact calculations with SymPy:
  §9   Type 4 conjugacy and lifted confocal commutation. Type 5 advance,
       graph substitution, resultants, degree drop and pencil involution.
  §10  Caustic translations and roots, X JX, the output norm of X and
       the square N_m(x+y). Leading conic equations, the labeled minor,
       both signs of the equal-square kernel and both v0=0 kernels.
       Two finite Laurent support residues over F_2.
  §8   Twelve flag calculations with two free higher jets, including
       orders, limiting rows, G_t, odd factors, sextics, discriminants
       and pairwise resultants. Triple-point tangent calculation.
  §6   Flat commutators, integration in exchanged null coordinates,
       fixed-mirror multiplier and switched differential ratio.

Numerical samples with mpmath:
  All marked paths for four conic words and a rotated cut at one
  starting line, and both real exponential branches in a four-step sample.
These checks do not prove the general parity, field or induction arguments.
"""

from itertools import combinations, product

import sympy as sp
from mpmath import mp


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def equal(lhs, rhs, msg):
    """Exact rational identity, also used for polynomial coefficients."""
    difference = sp.cancel(lhs - rhs)
    if difference != 0:
        raise AssertionError(f"{msg}: difference = {difference}")


def degrees(expr, p):
    numerator, denominator = sp.fraction(sp.cancel(expr))
    return sp.degree(numerator, p), sp.degree(denominator, p)


def advance(p, q, j):
    t, s = (p + q) / 2, (q - p) / 2
    return (t + (j - 1)*s)*(t + j*s)/t


def type_four():
    p, q, x, y = sp.symbols("p q x y")
    slope = -(p*q + 1)/(p*q)
    tangent = -(1 + q**2)/q**2
    r = sp.factor(-1/(q*(1 + tangent**2/slope)))
    equal(r, q**2*(p*q + 1)/(2*p*q**2 + p - q**3), "type 4 next point")
    level = -(p - q)**2/(p*q*(p*q + 1))
    equal(level.xreplace({p: q, q: r}), level, "type 4 invariant")
    change = {p: 1/(2*x), q: 1/(2*y)}
    k = 2*(1 + 2*x**2 + 2*y**2)/(1 + 4*x*y)
    equal((2 - level).subs(change), k, "parabola parameter")
    equal(x*x + y*y - k*x*y, (k - 2)/4, "parabola level")
    equal(1/(2*r.subs(change)), k*y - x, "parabola recurrence")

    # Family v = H/u - u/H. On a lifted level b^2+4=ell^2*m,
    # take m=z^2, b=x-1/x and y^2=ell^2+4H. The sign of y marks
    # the root of the incidence equation. Verify the lift by reflection.
    ell, y2 = sp.symbols("ell y2")
    H = (y**2 - ell**2)/4

    def line(t):
        return (t + 1/t)/ell, t - 1/t

    def step(t, root):
        return t*(ell + root)/(ell - root)

    z, b = line(x)
    equal(b*b + 4, ell**2*z*z, "type 4 lifted level")
    u = 2*H/(b + z*y)
    equal((z*z + 1/H)*u**2 + b*u, H, "type 4 marked incidence")
    equal(2*(z*z + 1/H)*u + b, z*y, "type 4 signed root")
    s = -H/u**2 - 1/H
    new_z, new_b = line(step(x, y))
    equal(new_z, s/z, "type 4 reflected square root of slope")
    equal(new_b, b + (z**2 - new_z**2)*u, "type 4 reflected intercept")
    equal(step(step(x, y), -y), x, "inverse marked step")
    for i, j in product((-1, 1), repeat=2):
        equal(step(step(x, i*y), j*y2), step(step(x, j*y2), i*y),
              "type 4 confocal commutation on the lift")
    print("§9  Type 4 conjugacy and signed confocal commutation passed.")


def type_five():
    p, q, j, a, b, c, d = sp.symbols("p q j a b c d")
    f = lambda k: advance(p, q, k)
    equal(f(0), p, "initial p")
    equal(f(1), q, "initial q")
    equal(f(2) + q, (2*q)**2/(p + q), "reflected slope")
    equal(f(j+1)*(f(j) + f(j-1)), f(j)*(3*f(j) - f(j-1)), "advance recurrence")
    equal(f(j).xreplace({p: q, q: p}), f(1-j), "exchange of indices")
    h, r = sp.symbols("h r")
    equal(f(j).subs({p: h*r*(r-1), q: h*r*(r+1)}),
          h*(r+j-1)*(r+j), "translation in r")

    L, U, determinant = c*p + d, a*p + b, a*d - b*c
    D = p*L + U
    N = lambda k: (1-k)*D + 2*k*U
    graph = N(j-1)*N(j)/(2*D*L)
    equal(f(j).subs(q, U/L), graph, "graph substitution into p_j")
    # Compute before specialization, keeping the nominal degrees (2,2) and (1,2).
    equal(sp.resultant(N(j), D, p), -4*b*c*j**2*determinant, "Res(N_j,D)")
    equal(sp.resultant(L, N(j), p), -c*(j+1)*determinant, "Res(L,N_j)")
    equal(sp.LC(sp.Poly(N(j-1)*N(j), p)), (2-j)*(1-j)*c**2, "quartic term")
    equal(sp.resultant(N(j).subs({c: 0, d: 1}), D.subs({c: 0, d: 1}), p),
          -2*b*j, "affine graph resultant")
    num, den = N(1)*N(2), 2*D*L
    equal(graph.subs(j, 2), num/den, "j=2 numerator and denominator")
    # For a=0 the following specialized resultant is nonzero for all b*c != 0.
    n0, d0 = num.subs(a, 0), den.subs(a, 0)
    check(degrees(n0/d0, p) == (2, 3), "a=0 reduced bidegrees")
    equal(sp.resultant(n0, d0, p), 1536*b**6*c**4, "a=0 coprimality")
    equal((n0/d0).subs({b: 1, c: 1, d: 1}),
          (3-p*(p+1))/((p+1)*(p**2+p+1)), "degree-drop example")
    # At b=0 the only common root is p=0. D must vanish twice there.
    equal(D.subs(b, 0), p*(c*p + a + d), "double-zero condition")
    equal(num.subs(b, 0), 2*a*p**2*(3*a-d-c*p), "numerator at b=0")
    check(degrees((num/den).subs(b, 0), p) == (2, 2), "generic single cancellation")
    pencil = -d*p/L
    equal(pencil.subs(p, pencil), p, "pencil involution")
    equal(p + pencil, -(c/d)*p*pencil, "pencil chord relation")
    for index, target in [(2, d*(c*p+4*d)/(c*L)), (-1, (3*c*p+4*d)/c)]:
        value = graph.subs({j: index, b: 0, a: -d})
        equal(value, target, f"pencil p_{index}")
        check(max(degrees(value, p)) == 1, f"pencil return p_{index}")
    inverse = (d*q-b)/(-c*q+a)
    equal(inverse.subs(q, U/L), p, "inverse graph")
    equal(advance(q, inverse, 2).subs(q, U/L), graph.subs(j, -1), "exchange at j=-1")
    print("§9  Type 5 advance, graph resultants, degree drop and pencil passed.")


def caustic_and_norms():
    c, mu, v0, W, delta, m = sp.symbols("c mu v0 W delta m")
    shift = mu + delta**2/2

    def line(w):
        return 2*c*w**2, v0 - c*w**4 - 2*c*mu*w**2

    M, B = line(W)
    equal(M**2 + 4*c*(B + M*shift - v0), 4*c**2*delta**2*W**2, "caustic sign")
    for sign in (-1, 1):
        Z = W + sign*delta
        u = shift + W*Z
        v = c*(u - shift)**2 + v0
        equal(v, M*u + B, "caustic incidence")
        slope = (2*c*(u-shift))**2/M
        equal(slope, line(Z)[0], "translated slope")
        equal(v - slope*u, line(Z)[1], "translated intercept")
        equal(u, shift + Z*(Z-sign*delta), "old contact has opposite sign")
    DB = M**2 + 4*B
    equal(DB, 4*(c*(c-1)*W**4 - 2*c*mu*W**2 + v0), "caustic D_B")
    d1, d2 = sp.symbols("delta1 delta2")
    d = (d1**2 - d2**2)/4
    root_sq = [-(d1 + sign*d2)**2/(4*(c-1)) for sign in (-1, 1)]
    equal(DB.subs({mu: -(d1**2 + d2**2)/4, v0: c*d**2/(c-1)}),
          4*c*(c-1)*sp.prod(W**2 - z for z in root_sq), "four caustic roots")

    x, y, u1, u2, beta, omega = sp.symbols("x y u1 u2 beta omega")
    p = lambda j: advance(x, y, j)
    equal(p(m) + p(m+1), (x+y + m*(y-x))**2/(x+y), "sum of consecutive contacts")
    equal((p(m)+p(m+1))*(p(-m)+p(1-m)),
          (((1-m)*x+(1+m)*y)*((1+m)*x+(1-m)*y)/(x+y))**2, "N_m(x+y)")

    def X(u, v):
        return (u + omega*v)/(u + v)

    om = (1 + 2*sp.I*beta)/(1 - 2*sp.I*beta)
    cb = 1 + 1/(4*beta**2)
    equal((om-1)**2/om, -4/cb, "omega and c")
    chord = c*(u1+u2)
    sign_B = chord**2 - 4*c*u1*u2
    conjugate_product = (X(u1, u2)*X(u2, u1)).subs(omega, om)
    equal(conjugate_product, (om*sign_B/chord**2).subs(c, cb), "X JX and input sign")
    equal(X(p(-m), p(1-m)),
          (m*(1+omega)*(x-y)+2*x+2*omega*y)/(2*(m*(x-y)+x+y)), "X in output contacts")

    # v0=d=0. The two output sheets are evaluated at W and -W.
    xw, yw = W*(W-delta), W*(W+delta)
    V = W - m*delta
    for offset, target in [(0, V*(V-delta)), (1, V*(V+delta))]:
        equal(advance(xw, yw, offset-m), target, "output-to-input translation")
    value = sp.cancel(X(V*(V-delta), V*(V+delta)).subs(omega, om))
    equal(value, (1+om)*(V+2*sp.I*beta*delta)/(2*V), "translated X")
    norm = sp.cancel(value*value.subs(W, -W))
    equal(norm, (1+om)**2/4*(W**2 - (m-2*sp.I*beta)**2*delta**2) /
          (W**2 - m**2*delta**2), "output norm of X")
    # The two quadratics have simple roots and no shared root for
    # real m, beta nonzero and delta nonzero on the generic caustic.
    n, d = W**2 - (m-2*sp.I*beta)**2*delta**2, W**2 - m**2*delta**2
    for poly, z in [(n, m-2*sp.I*beta), (d, m)]:
        equal(sp.discriminant(poly, W), 4*z**2*delta**2, "norm simple roots")
    equal(sp.resultant(n, d, W), 16*beta**2*(beta+sp.I*m)**2*delta**4,
          "norm numerator and denominator separation")
    print("§10 Caustic translation, D_B, X JX, output norm and N_m(x+y) passed.")


def conic_roots():
    mu, d, c, v0, S, x, y = sp.symbols("mu d c v0 S alpha1 alpha2")
    AA, AB, BB, BC, AC, CC = sp.symbols("qAA qAB qBB qBC qAC qCC")
    coeffs = (AA, AB, BB, BC, AC, CC)

    def form(W2, base):
        A, B, C = 2*c*W2, -1, base - c*W2**2 - 2*c*mu*W2
        return AA*A**2 + AB*A*B + BB*B**2 + BC*B*C + AC*A*C + CC*C**2

    W2 = 2*d*(x*x-y*y) - 2*mu*(x*x+y*y) - 4*x*y*S
    reduced = sp.rem(form(W2, v0), S**2 - mu**2 + d**2, S).expand()
    E, O = [sp.Poly(reduced.coeff(S, i), mu) for i in (0, 1)]
    check((E.degree(), O.degree()) == (4, 3), "even and odd degrees")
    # E_k +/- O_{k-1} evaluate the two expansions S ~ +/- mu.
    # For either leading system the exceptional set is precisely
    # alpha1 + alpha2 and alpha1 - alpha2 both in {0, 1, -1}.
    for sign in (-1, 1):
        t = x + sign*y
        z = t**2
        equal(E.nth(4) + sign*O.nth(3),
              16*c**2*CC*z**2*(1-t)**2*(1+t)**2, "leading qCC equation")
        equal((E.nth(3) + sign*O.nth(2)).subs(CC, 0),
              -16*c**2*AC*z**2*(1-t)*(1+t), "leading qAC equation")

    rows = [E.nth(2), O.nth(1), O.nth(0), E.nth(0)]
    minor = sp.Matrix(rows).jacobian([AA, AB, BB, BC])
    equal(minor.det(), 1024*c**4*x**2*y**2*(x*x-y*y)**2, "E2,O1,O0,E0 minor")
    kernel = [(1-4*x**2)/(16*x**2*c), 0, 4*x**2*c*d**2+v0, 1, 0, 0]
    for sign in (-1, 1):
        branch = reduced.subs(y, sign*x)
        equal(branch.subs(dict(zip(coeffs, kernel))), 0, f"kernel alpha2={sign}*alpha1")
        # After AC and CC vanish, these three independent columns give uniqueness.
        rank_test = sp.Matrix([E.nth(k).subs(y, sign*x) for k in (2, 1, 0)])
        equal(rank_test.jacobian([AA, AB, BB]).det(), 1024*c**3*x**6,
              f"equal-square rank, sign {sign}")
    equal(-1/(4*kernel[0]), 4*c*x**2/(4*x**2-1), "equal-square c_Q")

    at_zero = sp.Poly(form(-2*mu*x*x, 0), mu)
    equations = sp.Matrix([at_zero.nth(k) for k in range(5)])
    generic = [(1-x**2)/(4*c*x**2), 0, 0, 1, 0, 0]
    equal(at_zero.as_expr().subs(dict(zip(coeffs, generic))), 0, "v0=0 kernel")
    equal(-1/(4*generic[0]), c*x**2/(x**2-1), "v0=0 c_Q")
    equal(equations.jacobian([BB, AB, AA, AC, CC]).det(),
          -(4*c*x**2)**7*(1-x**2)**3, "v0=0 generic rank")
    for sign in (-1, 1):
        specialized = equations.subs(x, sign)
        equal(specialized[:3, :].jacobian([BB, AB, AA]).det(), (4*c)**3,
              "v0=0 exceptional rank")
        check(specialized.jacobian([BC, AC, CC]) == sp.zeros(5, 3),
              "alpha1^2=1 kernel must be precisely BC, AC, CC")
    print("§10 Leading factorizations, E2/O1/O0/E0 minor and conic kernels passed.")


def laurent_support():
    # Supports of F_2 Laurent polynomials. Repeated exponents cancel.
    def parity(exponents):
        support = set()
        for exponent in exponents:
            support.symmetric_difference_update([exponent])
        return support

    def multiply(A, B):
        return parity((i+k, j+l) for (i, j) in A for (k, l) in B)

    def at_one(A):
        return parity(j for i, j in A)

    modulus = multiply({(0, 0), (1, 0)}, {(0, 0), (0, 1)})
    check(at_one(modulus) == set(), "modulus at t1=1")
    for e in (0, 1):
        support = {(i, j) for i, j in product((0, 1), repeat=2) if (e+i+j) % 2}
        check(support == ({(0, 0), (1, 1)} if e else {(1, 0), (0, 1)}),
              "opposite sign pair")
        check(at_one(support) == {0, 1}, "residue 1+t2")
        # Two terms with the same second exponent cancel for every translate.
        i, j = sp.symbols("i j", integer=True)
        check(at_one(multiply({(i, j)}, modulus)) == set(), "arbitrary Laurent translate")
        multiple = multiply({(-3, 1), (0, -2), (1, -2)}, modulus)
        check(at_one(support ^ multiple) == {0, 1}, "Laurent residue modulo the product")
    print("§10 Both Laurent support residues at t1=1 are 1+t2.")


def odd_part(expr):
    """Primitive polynomial representative modulo nonzero constants and squares."""
    check(expr != 0, "zero discriminant or norm")
    factors = sp.factor_list(expr)[1]
    odd = sp.prod(f for f, exponent in factors if exponent % 2)
    check(odd != 1, "missing odd divisor")
    return sp.Poly(odd).primitive()[1].as_expr()


def check_factors(actual, expected, var, name, specialize=None):
    # Compare before specializing b=1. Over C the scalar is immaterial.
    odd = odd_part(actual)
    target = sp.prod(expected)
    check(sp.Poly(odd, *sorted(target.free_symbols, key=str)).monic()
          == sp.Poly(target, *sorted(target.free_symbols, key=str)).monic(),
          f"{name}: unexpected odd part {odd}")
    factors = [f.subs(specialize or {}) for f in expected]
    for f in factors:
        check(sp.degree(f, var) >= 1 and sp.discriminant(f, var) != 0,
              f"{name}: repeated or missing root in {f}")
    for f, g in combinations(factors, 2):
        check(sp.resultant(f, g, var) != 0, f"{name}: common root of {f} and {g}")


def flags():
    s, eps, t, z, a, b, q, h, k = sp.symbols("s eps t z a b q h k")
    # Independently transcribed §8 tables, before taking reciprocals.
    cubic = {
        "I": [1156*a**3-9261*b**2],
        "III": [2*a**3-27*b**2, 50*a**3+27*b**2],
        "IVa": [a, 121*a**3-1728*b**2],
        "IVb": [256*a**3+3375*b**2],
        "V": [80*a**3-729*b**2, 112*a**3-27*b**2],
    }
    quartic = {
        "I": [17-4*q-4*q**2],
        "III": [1-2*q-2*q**2, 2+2*q+5*q**2],
        "IVa": [11-q-q**2],
        "IVb": [16+q+q**2],
        "V": [4-5*q-5*q**2, 4+7*q+7*q**2],
    }
    sextics = {
        "I": (1059, -338, -311, -284, 81, 54, 27),
        "III": (51, 46, 57, 68, 33, 22, 11),
        "IVa": (393, -38, -37, -36, 3, 2, 1),
        "IVb": (729, 42, 43, 44, 3, 2, 1),
        "V": (67, 134, 201, 212, 145, 78, 27),
    }

    def reciprocal(poly):
        return sp.cancel(q**sp.degree(poly, q)*poly.subs(q, 1/q))

    def initial(expr):
        poly = sp.Poly(expr, eps)
        check(not poly.is_zero, "zero incidence polynomial")
        order = poly.monoms()[-1][0]
        return order, poly.nth(order)

    def discriminants(name, key, d, F, G):
        # On the incoming cluster use the two roots 1,q.
        aq = sum(q**i for i in range(d))
        pair = F.subs({a: aq, b: 1-aq})
        equal(pair.subs(t, 1), 0, name + " first incoming root")
        equal(pair.subs(t, q), 0, name + " second incoming root")
        D = sp.discriminant(G, z)
        D1, Dq = [D.subs({a: aq, b: 1-aq, t: root}) for root in (1, q)]
        if d == 3:
            norm = sp.resultant(F, D.subs(b, t**3-a*t), t)
            check_factors(norm, cubic[key], a, name + " cubic", {b: 1})
            equal(pair, (t-1)*(t-q)*(t+1+q), name + " third root")
            expected = quartic[key] + [reciprocal(f) for f in quartic[key]]
            if key == "IVb":
                expected.append(q)
            check_factors(D1*Dq, expected, q, name + " ordered quartic")
        else:
            remaining = t**2 + (1+q)*t + 1+q+q**2
            equal(pair, (t-1)*(t-q)*remaining, name + " remaining quadratic")
            incoming = 3*q**2 + 2*q + 3
            equal(sp.discriminant(remaining, t), -incoming, name + " incoming sign")
            # Recover each primitive sextic separately in ascending order.
            # In V the table chooses the reciprocal orientation.
            direct, reverse = (Dq, D1) if key == "V" else (D1, Dq)
            for out, coeffs in [(direct, sextics[key]), (reverse, sextics[key][::-1])]:
                poly = sp.Poly(odd_part(out), q)
                check(poly.degree() == 6 and tuple(reversed(poly.all_coeffs())) == coeffs,
                      f"{name}: sextic coefficient mismatch {poly}")
            H = sum(c*q**i for i, c in enumerate(sextics[key]))
            check_factors(sp.discriminant(pair, t)*D1*Dq, [incoming, H, reciprocal(H)],
                          q, name + " hyperflex")

    for d in (3, 4):
        H = s**d + h*s**(d+1) + k*s**(d+2)
        A, B = eps**(d-1)*a, eps**d*b
        ell, j = d*t**(d-1), (d-1)*t**d
        rows = {
            "I": ((s, s+H, 1), (1+A, -1, B), 0),
            "II": ((1, 1+H, s), (1+B, -1, A), 0),
            "III": ((1, 1+s, H), (-A+B, A, -1), 2*d-2),
            "IVa": ((s, H, 1), (A, -1, B), d-1),
            "IVb": ((1, H, s), (B, -1, A), d),
            "V": ((s, 1, H), (A, B, -1), 2*d-1),
        }
        printed = {
            "I": -z**d + (2*ell-a)*z - b - 2*j,
            "III": (ell-2*a)*z**d + a*ell*z - 2*a*j - b*ell,
            "IVa": -a*z**d + ell**2*z - a*j - b*ell - ell*j,
            "IVb": -b*z**d + (a*j+b*ell-ell*j)*z + j**2,
            "V": (ell*j-a*j+b*ell)*z**d - b*ell**2*z - a*j**2,
        }
        for flag, (curve, line, order) in rows.items():
            key = "I" if flag == "II" else flag
            name = f"order {d}, flag {flag}"
            P, L = sp.Matrix(curve), sp.Matrix(line)
            T = P.cross(P.diff(s)).subs(s, eps*t)
            sharp = sp.Matrix([T[1], T[0], 0])
            reflected = T[0]*T[1]*L - L.dot(sharp)*T
            entries = [sp.Poly(row, eps) for row in reflected]
            actual = min(poly.monoms()[-1][0] for poly in entries if not poly.is_zero)
            check(actual == order, name + " reflected row order")
            lead = sp.Matrix([poly.nth(order) for poly in entries])
            check(lead != sp.zeros(3, 1), name + " nonzero leading row")
            for comp in lead.cross(L.subs(eps, 0)):
                equal(comp, 0, name + " projective limit")
            in_order, incoming = initial(L.dot(P.subs(s, eps*t)))
            out_order, outgoing = initial(reflected.dot(P.subs(s, eps*z)))
            check((in_order, out_order) == (d, order+d), name + " incidence orders")
            F = -incoming
            equal(F, t**d - a*t - b, name + " incoming polynomial")
            G = sp.cancel(outgoing/(ell if flag == "III" else 1))
            equal(G, printed[key], name + " G_t")
            check(not (F.has(h, k) or G.has(h, k)), name + " higher jets")
            discriminants(name, key, d, F, G)
            print(f"§8  {name}: row {actual}, incidence {out_order}, G_t and factors passed.")


def triple_point():
    t, u, b = sp.symbols("t u b")
    P = sp.Matrix([t**2, t**3, 1+b*t+t**4])
    tangent = P.cross(P.diff(t))
    intersection = tangent.dot(P.subs(t, u))
    residual = sp.cancel(intersection/(t*(u-t)**2))
    equal(residual, t**3*u**2 + (b*t+2)*u + t, "triple-point residual")
    first, second = 2*t**2-b*t-2, 2*t**2+b*t+2
    equal(sp.discriminant(residual, u), -first*second, "residual discriminant")
    equal(sp.resultant(first, second, t), 64, "triple-point resultant")
    for factor, value in [(first, b**2+16), (second, b**2-16)]:
        equal(sp.discriminant(factor, t), value, "factor discriminant")
    print("§8  Triple-point tangent, residual discriminant and resultant 64 passed.")


def frame_and_logarithm():
    # §6, equation (6.4). Keep n(w) undetermined until the commutator is used.
    h, k, w, nw = sp.symbols("h k w nw")
    tk, nk = k*(2*h-w), k**2-h*w
    th, nh = h*(h+w), -h*k
    tw = -w*(h+w)

    def T(f):
        return tk*f.diff(k) + th*f.diff(h) + tw*f.diff(w)

    def N(f):
        return nk*f.diff(k) + nh*f.diff(h) + nw*f.diff(w)

    def commutator(f):
        return T(N(f)) - N(T(f)) + k*T(f) + w*N(f)

    equal(commutator(h), h*(k*w-nw), "commutator on h")
    C0 = sp.factor(commutator(k).subs(nw, k*w))
    equal(C0, 2*(h-w)*h*w + 6*h*k**2, "commutator on k")
    equal((N(C0)-k*C0).subs(nw, k*w), -16*h**2*k*w, "flat obstruction")
    equal(C0.subs(w, 0), 6*h*k**2, "w=0 obstruction")
    equal(commutator(k).subs(h, 0), k*(nw-k*w), "h=0 commutator")
    for deriv in (T, N):
        equal(deriv(w/k).subs({h: 0, nw: k*w}), 0, "constant w/k")

    u, v, u0, v0, c1, c2, Z = sp.symbols("u v u0 v0 c1 c2 Z")
    for sign, U, V, center in [(1, u, v, u0), (-1, v, u, v0)]:
        # a=+i uses (u,v), a=-i uses (v,u). Z=exp(a*beta).
        a = sign*sp.I
        fixed = {h: 0, w: a*k, nw: a*k**2}
        # Each identity of one-forms is tested on both frame vectors.
        for D, DU, Dbeta in [(T, Z, k), (N, a*Z, w)]:
            def frame(f):
                return (D(f) + a*Z*Dbeta*f.diff(Z)).subs(fixed)

            equal(frame(1/k), a*DU/Z, "d(1/k)")
            equal(frame(Z/k), 2*a*DU, "d(Z/k)")
            equal(frame(Z)/Z, a*k*DU/Z, "dZ/Z")

        # Integrate d(Z/k) first, then the logarithmic derivative of
        # the leaf slope (tV)/(tU)=Z^(-2), then the slope itself.
        ratio = sp.integrate(2*a, U) - 2*a*center
        log_derivative = sp.cancel(-2*a/ratio)
        equal(log_derivative, -1/(U-center), "logarithmic derivative of leaf slope")
        slope = sp.simplify(c1*sp.exp(sp.integrate(log_derivative, U)))
        equal(slope, c1/(U-center), "integrated leaf slope")
        leaf = sp.integrate(slope, U) + c2
        equal(leaf, c1*sp.log(U-center) + c2, "integrated logarithmic graph")
        equal((V-leaf).diff(U), -slope, "leaf differential")

        # On a fixed mirror V=mU+b, the incidence equation determines dU.
        m, b, dm, db = sp.symbols("m b dm db")
        m1 = slope**2/m
        b1 = m*U + b - m1*U
        dU = (U*dm + db)/(slope-m)

        def differential(f):
            return f.diff(U)*dU + f.diff(m)*dm + f.diff(b)*db

        eta = db + (center+c1/m)*dm
        pullback = differential(b1) + (center+c1/m1)*differential(m1)
        equal(pullback, (slope/m)*eta, "exact fixed-mirror multiplier")
        # Switch with m,b fixed, allowing the leaf constant to vary.
        switched = b1.diff(U) + (center+c1/m1)*m1.diff(U)
        mu_M = (m*U+b-leaf).diff(U)
        ratio_switched = sp.cancel(switched/mu_M)
        equal(ratio_switched, 1-c1/(m*(U-center)), "switched ratio")
        equal(ratio_switched.diff(U), c1/(m*(U-center)**2), "variation of switched ratio")
    print("§6  Flat commutators, both null frames, integration and pullbacks passed.")


def numerical_examples():
    """Enumerate complete paths, retaining coincident neighbors until the final test."""
    mp.dps = 85
    tol, gap = mp.mpf("1e-62"), mp.mpf("1e-50")
    start = (mp.mpc("0.7", "1.1"), mp.mpc("-0.4", "0.6"))
    type4 = {"A": mp.mpf(1), "B": 1 + mp.mpc("1.5", "0.8")/4}
    type5 = {"A": mp.mpf(0), "B": mp.mpc("0.6", "0.2"), "C": mp.mpc("-0.5", "0.9")}

    def distance(P, Q):
        return abs(P[0]-Q[0]) + abs(P[1]-Q[1])

    def roots(a, b, c):
        disc = b*b-4*a*c
        check(abs(a) > gap and abs(disc) > gap, "two finite, simple hits required")
        return [(-b+sign*mp.sqrt(disc))/(2*a) for sign in (-1, 1)]

    def hits(model, label, m, b):
        if model == 4:
            H = type4[label]
            for u in roots(m+1/H, b, -H):
                yield u, H/u-u/H, -H/u**2-1/H
        elif model == 5:
            d = type5[label]
            for u in roots(mp.mpf(1), -2*d-m, d*d-b):
                yield u, (u-d)**2, 2*(u-d)
        elif label == "L":
            # Reflection in the line v=u exchanges u and v.
            u = b/(1-m)
            yield u, u, mp.mpf(1)
        else:
            # E: v=exp(u). F: u=exp(v). For this sample use BOTH
            # real roots at each encounter, i.e. the two real Lambert W branches.
            slope, intercept = (m, b) if label == "E" else (1/m, -b/m)
            arg = -mp.exp(-intercept/slope)/slope
            check(-1/mp.e < arg < 0, "two real exponential contacts required")
            for index in (0, -1):
                x = -mp.lambertw(arg, index) - intercept/slope
                y = mp.exp(x)
                yield (x, y, y) if label == "E" else (y, x, 1/y)

    def paths(model, word, initial):
        partial = [(initial, ())]
        for label in word:
            extended = []
            for (m, b), points in partial:
                check(abs(m) > gap, "isotropic incident line")
                choices = list(hits(model, label, m, b))
                check(len(choices) == (1 if label == "L" else 2), "branch count")
                if len(choices) == 2:
                    check(distance(*choices) > gap, "duplicated intersection")
                for u, v, tangent in choices:
                    check(abs(v-m*u-b) < tol, "incoming incidence")
                    check(min(abs(tangent), abs(m-tangent)) > gap, "invalid or tangent hit")
                    out = tangent**2/m
                    check(min(abs(out), abs(out-tangent)) > gap, "outgoing transversality")
                    extended.append(((out, v-out*u), points + ((u, v),)))
            partial = extended
        check(len(partial) == 2**(len(word)-word.count("L")), "incomplete enumeration")
        return partial

    def bijective(model, half):
        front = [line for line, _ in paths(model, half, start)]
        back = [line for line, _ in paths(model, half[::-1], start)]
        for lines in (front, back):
            check(all(distance(a, b) > gap for a, b in combinations(lines, 2)),
                  "duplicate half-word outputs")
        matches = [[distance(a, b) < tol for b in back] for a in front]
        check(all(sum(row) == 1 for row in matches) and
              all(sum(col) == 1 for col in zip(*matches)), "half-word matching")

    def enumerate_word(model, word, initial, expected):
        closed = admissible = 0
        worst = mp.mpf(0)
        branches = paths(model, word, initial)
        for result, points in branches:
            error = distance(result, initial)
            check(error < tol or error > gap, "ambiguous numerical return")
            if error >= tol:
                continue
            closed += 1
            separations = [distance(points[i-1], points[i]) for i in range(len(points))]
            check(all(x < tol or x > gap for x in separations), "ambiguous neighboring marks")
            if min(separations) > gap:
                admissible += 1
                worst = max(worst, error)
        check((closed, admissible) == expected, f"{word}: counts {(closed, admissible)}")
        print(f"    {model} {word}: {len(branches)} paths, {closed} closed, "
              f"{admissible} cyclically admissible, max admissible error {mp.nstr(worst, 4)}")

    print("§12 Numerical samples at 85 decimal digits")
    for model, half in [(4, "AB"), (5, "AB"), (5, "CBA")]:
        bijective(model, half)
        count = 2**len(half)
        enumerate_word(model, half*2, start, (count, count))
    enumerate_word(5, "AABAAB", start, (12, 4))
    # Rotate the cut into a repeated pair to test last-to-first distinctness.
    enumerate_word(5, "ABAABA", start, (12, 4))
    exponential_start = (mp.mpf(3), 2-3*mp.log(2))
    enumerate_word("exp", "ELFL", exponential_start, (2, 2))


if __name__ == "__main__":
    type_four()
    type_five()
    caustic_and_norms()
    conic_roots()
    laurent_support()
    flags()
    triple_point()
    frame_and_logarithm()
    numerical_examples()
    print("All listed symbolic checks and numerical samples passed.")
