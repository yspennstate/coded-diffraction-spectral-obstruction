#!/usr/bin/env python3
"""Reproducible checks for coded-diffraction. Simulations are not asymptotic proofs.

Run: OPENBLAS_NUM_THREADS=1 python3 explore.py
Writes checks.json and simulations.csv. All randomness is seeded.
"""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

SEED = 3630837
rng = np.random.default_rng(SEED)
np.seterr(divide="raise", over="raise", invalid="raise")
report = {"seed": SEED, "checks": {}, "limitations": [
    "Finite simulations do not verify limits as p tends to infinity.",
    "The rare intervals at L=1000000 occur at inaccessible dimensions.",
    "The large-L Haar computation uses p=2, not an asymptotic dimension.",
]}
rows = []


def check(name, value):
    report["checks"][name] = value
    print(name, json.dumps(value), flush=True)
    Path("checks.json").write_text(json.dumps(report, indent=2) + "\n")


def phases(L, p):
    return np.exp(2j * np.pi * rng.random((L, p)))


def signal(p, a=1 / np.sqrt(2)):
    beta = np.zeros(p, complex)
    beta[:2] = [a, np.sqrt(1 - a * a)]
    return beta


def direct(d, beta, clip=True):
    L, p = d.shape
    F = np.fft.fft(np.eye(p), axis=0, norm="ortho")
    M = np.zeros((p, p), complex)
    gram = np.zeros_like(M)
    for dl in d:
        B = F * dl[None, :]
        q = p * np.abs(np.einsum("ij,j->i", B, beta, optimize=False)) ** 2
        t = np.minimum(q, 2) if clip else q
        M += np.einsum("ki,k,kj->ij", B.conj(), t, B, optimize=False) / L
        gram += np.einsum("ki,kj->ij", B.conj(), B, optimize=False)
    assert np.all(np.isfinite(M)) and np.all(np.isfinite(gram))
    return M, gram


def edges(d):
    gamma = d[:, 0] * d[:, 1].conj()
    return np.mean(gamma[:, None] * d.conj() * np.roll(d, -1, axis=1), axis=0)


def adjacency(w, sparse=False):
    p = len(w)
    if p < 3:
        raise ValueError("The cycle formula used here requires p >= 3")
    j = np.arange(p)
    A = coo_matrix((np.r_[w, w.conj()],
                    (np.r_[j, (j + 1) % p], np.r_[(j + 1) % p, j])),
                   shape=(p, p)).tocsr()
    return A if sparse else A.toarray()


def top(A):
    if A.shape[0] <= 64:
        vals, vs = np.linalg.eigh(A.toarray() if hasattr(A, "toarray") else A)
        return float(vals[-1]), vs[:, -1]
    vals, vs = eigsh(A, k=1, which="LA", tol=1e-10,
                     v0=np.ones(A.shape[0], complex), maxiter=20000)
    val, v = float(vals[0]), vs[:, 0]
    assert np.linalg.norm(A @ v - val * v) < 1e-7
    return val, v


def algebra_checks():
    max_matrix_error = max_gram_error = max_energy_violation = 0.0
    for p in [3, 4, 5, 8, 17, 32]:
        for L in [1, 2, 3, 9]:
            for a in [1e-5, 0.5, 1 / np.sqrt(2), np.sqrt(3) / 2,
                      np.sqrt(1 - 1e-10)]:
                beta = signal(p, a)
                ab = beta[0].real * beta[1].real
                d = phases(L, p)
                M, G = direct(d, beta)
                w = edges(d)
                A = adjacency(w)
                max_matrix_error = max(max_matrix_error, np.max(np.abs(M - np.eye(p) - ab * A)))
                max_gram_error = max(max_gram_error, np.max(np.abs(G - L * np.eye(p))))
                assert abs(w[0] - 1) < 1e-14
                assert np.max(np.abs(w)) <= 1 + 1e-14
                lam, v = top(A)
                defect = 2 - lam
                energy = np.sum((1 - np.abs(w)) * (np.abs(v) ** 2 + np.abs(np.roll(v, -1)) ** 2))
                max_energy_violation = max(max_energy_violation, energy - defect)
                assert lam <= 2 + 1e-12
                assert energy <= defect + 1e-11
                if L >= 2:
                    D = min(1 - abs(w[-1]), 1 - abs(w[1]))
                    assert abs(np.vdot(beta, v)) ** 2 <= defect / D + 1e-9
    assert max_matrix_error < 1e-12
    assert max_gram_error < 1e-12
    check("direct_Fourier_vs_cycle", dict(max_matrix_error=float(max_matrix_error),
          max_gram_error=float(max_gram_error), max_energy_violation=float(max_energy_violation)))

    # Independent finite enumeration; fourth roots integrate the fourth-degree identities exactly.
    enum = []
    for p in [3, 4, 5]:
        beta = signal(p, np.sqrt(3) / 2)
        expected = np.eye(p, dtype=complex)
        ab = beta[0].real * beta[1].real
        expected[0, 1] = expected[1, 0] = ab
        mean = np.zeros_like(expected)
        variance = 0.0
        count = 4 ** p
        for powers in itertools.product(range(4), repeat=p):
            d = (1j ** np.array(powers))[None, :]
            M, _ = direct(d, beta)
            mean += M / count
            variance += np.linalg.norm(M - expected, "fro") ** 2 / count
        exact_var = 2 * ab * ab * (p - 1)
        assert np.max(np.abs(mean - expected)) < 1e-12
        assert abs(variance - exact_var) < 1e-11
        val, v = top(expected)
        overlap = abs(np.vdot(beta, v)) ** 2
        assert abs(val - (1 + ab)) < 1e-13
        assert abs(overlap - (0.5 + ab)) < 1e-13
        enum.append(dict(p=p, masks=count, variance=variance, predicted_variance=exact_var,
                         population_overlap=float(overlap)))
    check("exact_small_case_enumeration", enum)

    # One mask: independently diagonalize direct matrix, test its flat leading vector.
    one = []
    for p in [3, 7, 32]:
        beta = signal(p, 0.5)
        M, _ = direct(phases(1, p), beta)
        _, v = top(M)
        assert np.max(np.abs(np.abs(v) ** 2 - 1 / p)) < 1e-11
        ov = abs(np.vdot(beta, v)) ** 2
        bound = (beta[0].real + beta[1].real) ** 2 / p
        assert ov <= bound + 1e-12
        one.append(dict(p=p, overlap=float(ov), upper_bound=float(bound)))
    # a=0 or b=0: identity, so no universal statement about every top eigenvector.
    e0 = np.eye(7, dtype=complex)[:, 0]
    M, _ = direct(phases(3, 7), e0)
    assert np.linalg.norm(M - np.eye(7)) < 1e-12
    # p=2 is explicitly excluded from the simple-cycle theorem.
    M2, _ = direct(phases(2, 2), signal(2))
    assert np.min(np.linalg.eigvalsh(M2)) >= -1e-12
    check("edge_cases", dict(one_mask=one, one_sparse="M=I, degenerate", p2="excluded; direct PSD check passed"))


def rare_interval_checks():
    p, L, k, eps = 41, 3, 8, 0.15
    d = phases(L, p)
    alpha = np.angle(d[:, 0] * d[:, 1].conj())
    start = 12
    # Deliberate deterministic stress test, not a random draw from the original model.
    for r in range(k):
        d[:, start + r] = np.exp(1j * (-r * alpha + rng.uniform(-eps, eps, L)))
    A = adjacency(edges(d))
    trial = np.zeros(p)
    trial[start:start + k] = np.sqrt(2 / (k + 1)) * np.sin(np.arange(1, k + 1) * np.pi / (k + 1))
    rayleigh = float(np.vdot(trial, np.einsum("ij,j->i", A, trial, optimize=False)).real)
    bound = 2 * np.cos(np.pi / (k + 1)) * np.cos(2 * eps)
    lam, _ = top(A)
    assert rayleigh >= bound - 1e-12
    assert lam >= rayleigh - 1e-12
    check("constructed_coherent_interval", dict(kind="deliberately constructed stress test", rayleigh=rayleigh,
          lower_bound=float(bound), largest_adjacency_eigenvalue=lam))

    # Check exact conditional arc-event probability in a regime with observable events.
    n, L, k, eps = 100000, 2, 2, 1.0
    angles = rng.uniform(-np.pi, np.pi, (n, L, k))
    observed = np.mean(np.all(np.abs(angles) <= eps, axis=(1, 2)))
    prob = (eps / np.pi) ** (k * L)
    sd = math.sqrt(prob * (1 - prob) / n)
    assert abs(observed - prob) < 7 * sd
    check("conditional_arc_probability", dict(trials=n, observed=float(observed), exact=prob,
          standard_error=sd))

    deficit_rows = []
    for L in [2, 3, 8]:
        means = np.abs(np.mean(phases(200000, L), axis=1))
        for t in [1e-4, 1e-3, 0.01, 0.1]:
            obs = float(np.mean(1 - means <= t))
            bound = min(1.0, L * np.sqrt(t / 2))
            assert obs <= bound + 0.003
            item = dict(L=L, t=t, observed=obs, single_edge_upper_bound=float(bound))
            if L == 2:
                exact = 2 / np.pi * np.arccos(1 - t)
                assert abs(obs - exact) < 0.004
                item["exact_L2"] = float(exact)
            deficit_rows.append(item)
    check("local_deficit_small_ball", deficit_rows)


def haar_constants():
    mu, _ = quad(lambda z: min(z, 2) * np.exp(-z), 0, np.inf, points=None)
    alpha, _ = quad(lambda z: z * min(z, 2) * np.exp(-z), 0, np.inf)
    assert abs(mu - (1 - np.exp(-2))) < 1e-10
    assert abs(alpha - (2 - 4 * np.exp(-2))) < 1e-10
    gap = alpha - mu
    assert gap > 0.5
    x = np.linspace(-0.5, 0.5, 100001)
    assert np.max(-x - np.log1p(-x) - x * x) < 1e-14
    assert np.log(2) - 0.5 > 1 / 8
    eps, L = 1 / 20, 1000000
    c_margin = L * eps ** 2 / 256 - 2 * np.log(9)
    b_margin = L * eps ** 2 / 16 - 2 * np.log(5)
    assert c_margin > 0 and b_margin > 0
    overlap_bound = 1 - 2 * eps / gap
    assert overlap_bound > 0.8
    check("Haar_integrals_and_proof_constants", dict(mu=mu, alpha=alpha, gap=gap,
          epsilon=eps, L=L, compression_exponent_margin=float(c_margin),
          cross_exponent_margin=float(b_margin), limiting_variational_lower_bound=float(overlap_bound),
          claimed_overlap_lower_bound=0.8))

    # Numerically inspect the Chernoff/net bounds including their vacuous small-d regime.
    for t in [1e-4, 0.01, 0.1, 1, 2]:
        s = t / 16
        assert 2 * s <= 0.5
        assert abs((-s * t / 2 + 4 * s * s) + t * t / 64) < 1e-14
    check("Chernoff_arithmetic", "mgf grid, denominator tail, t in (0,2], and net exponents passed")


def additional_bound_checks():
    tested = 0
    for p in [3, 8, 31]:
        for L in [2, 8, 128, 2048]:
            beta = signal(p, 0.5)
            ab = float((beta[0] * beta[1]).real)
            w = edges(phases(L, p))
            A = adjacency(w)
            pop = np.zeros((p, p), complex)
            pop[0, 1] = pop[1, 0] = 1
            s = float(np.max(np.abs(w[1:])))
            assert np.linalg.norm(A - pop, 2) <= 2 * s + 1e-12
            lam, v = top(A)
            u = np.zeros(p, complex)
            u[:2] = 1 / np.sqrt(2)
            assert 1 - abs(np.vdot(u, v)) ** 2 <= 4 * s + 1e-12
            ov = abs(np.vdot(beta, v)) ** 2
            assert abs(ov - (0.5 + ab)) <= 2 * np.sqrt(s) + 1e-12
            tested += 1
    # Explicit choices in the sublogarithmic corollary, inspected on a log scale.
    sublog = []
    for r in [10, 1000, 1000000]:
        k = int(r ** (1 / 3))
        eps = np.exp(-r ** (1 / 3))
        exponent_fraction = k * np.log(np.pi / eps) / r
        sublog.append(dict(log_p_over_L=r, k=k, epsilon=float(eps),
                           rare_event_cost_over_log_p=float(exponent_fraction)))
    assert sublog[-1]["rare_event_cost_over_log_p"] < 0.011
    check("superlog_bound_and_sublog_choices", dict(deterministic_instances=tested, sublog=sublog))


def simulations():
    for L in [2, 3, 8, 32]:
        for p in [128, 512, 2048, 8192]:
            trials = 5 if L <= 3 else 3
            overlaps, lams = [], []
            for rep in range(trials):
                w = edges(phases(L, p))
                A = adjacency(w, sparse=True)
                lam, v = top(A)
                beta = signal(p)
                ov = float(abs(np.vdot(beta, v)) ** 2)
                overlaps.append(ov)
                lams.append(1 + lam / 2)
                rows.append(dict(design="CDP", p=p, L=L, rep=rep,
                                 eigenvalue=1 + lam / 2, squared_overlap=ov))
            print("CDP", L, p, "mean overlap", np.mean(overlaps), "mean top", np.mean(lams), flush=True)
    for L in [4, 8, 32, 128]:
        for p in [16, 48]:
            for rep in range(3):
                m = L * p
                G = (rng.normal(size=(m, p)) + 1j * rng.normal(size=(m, p))) / np.sqrt(2)
                U, R = np.linalg.qr(G, mode="reduced")
                # Positive-real R diagonal makes the Gaussian QR frame Haar.
                rd = np.diag(R)
                U *= (rd / np.abs(rd))[None, :]
                # Haar right invariance permits beta=e0 in this coordinate basis.
                q = m * np.abs(U[:, 0]) ** 2
                B = np.einsum("ki,k,kj->ij", U.conj(), np.minimum(q, 2), U, optimize=False)
                val, v = top(B)
                ov = float(abs(v[0]) ** 2)
                assert np.linalg.norm(np.einsum("ki,kj->ij", U.conj(), U, optimize=False) - np.eye(p)) < 1e-11
                rows.append(dict(design="Haar", p=p, L=L, rep=rep, eigenvalue=val, squared_overlap=ov))
    with Path("simulations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["design", "p", "L", "rep", "eigenvalue", "squared_overlap"])
        writer.writeheader()
        writer.writerows(rows)
    check("simulations", dict(rows=len(rows), output="simulations.csv", interpretation="finite observations only"))


def large_ratio_haar():
    p, L = 2, 1000000
    m = L * p
    # Two-column Gram-Schmidt, independent of the small-matrix QR implementation above.
    h = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
    h /= np.linalg.norm(h)
    v = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
    v -= h * np.vdot(h, v)
    v /= np.linalg.norm(v)
    t = np.minimum(m * np.abs(h) ** 2, 2)
    alpha = float(np.vdot(h, t * h).real)
    b = np.vdot(v, t * h)
    C = float(np.vdot(v, t * v).real)
    mu_h = (np.sum(t) - alpha) / (m - 1)
    B = np.array([[alpha, b.conjugate()], [b, C]])
    val, z = top(B)
    ov = float(abs(z[0]) ** 2)
    assert abs(np.vdot(h, v)) < 1e-12
    assert abs(C - mu_h) < 0.05 and abs(b) < 0.05
    assert ov > 0.8
    check("large_ratio_Haar_direct_sample", dict(p=p, L=L, m=m, alpha=alpha,
          mu_h=float(mu_h), bulk=float(C), cross_norm=float(abs(b)), eigenvalue=val,
          squared_overlap=ov, interpretation="one finite p=2 sample; not a proof of a limit"))


def main():
    algebra_checks()
    rare_interval_checks()
    haar_constants()
    additional_bound_checks()
    simulations()
    large_ratio_haar()
    report["status"] = "all implemented checks passed; proofs require separate mathematical audit"
    Path("checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
