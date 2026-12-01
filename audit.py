#!/usr/bin/env python3
"""Separate numerical audit. Does not import explore.py or its constructions."""
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from scipy.integrate import quad
from scipy.special import betainc

np.seterr(divide="raise", over="raise", invalid="raise")
rng = np.random.default_rng(20261201363)
out = {"seed": 20261201363, "external_peer_review": False, "checks": {}}


def save(name, data):
    out["checks"][name] = data
    Path("audit_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(name, json.dumps(data), flush=True)


def fresh_fourier_audit():
    max_error, n = 0.0, 0
    for p in [3, 4, 7, 11]:
        j = np.arange(p)
        F = np.exp(-2j * np.pi * np.outer(j, j) / p) / np.sqrt(p)
        for L in [1, 2, 5]:
            theta = rng.uniform(0, 2 * np.pi, (L, p))
            for a in [0.01, 0.3, 1 / np.sqrt(2), 0.99]:
                b = np.sqrt(1 - a * a)
                beta = np.zeros(p, complex)
                beta[:2] = [a, b]
                M = np.zeros((p, p), complex)
                # Entrywise outer products of actual sensing rows, not an FFT identity.
                for ell in range(L):
                    for k in range(p):
                        row = F[k] * np.exp(1j * theta[ell])
                        intensity = p * abs(np.sum(row * beta)) ** 2
                        assert -1e-12 <= intensity <= 2 + 1e-12
                        M += min(intensity, 2) * np.outer(row.conj(), row) / L
                predicted = np.eye(p, dtype=complex)
                for j0 in range(p):
                    j1 = (j0 + 1) % p
                    w = np.mean(np.exp(1j * (theta[:, 0] - theta[:, 1]
                                              - theta[:, j0] + theta[:, j1])))
                    predicted[j0, j1] += a * b * w
                    predicted[j1, j0] += a * b * w.conjugate()
                err = float(np.max(np.abs(M - predicted)))
                max_error = max(max_error, err)
                assert err < 1e-12
                vals, vecs = np.linalg.eigh(M)
                v = vecs[:, -1]
                lamA = (vals[-1] - 1) / (a * b)
                support = abs(v[0]) ** 2 + abs(v[1]) ** 2
                left = abs((predicted[-1, 0]) / (a * b))
                right = abs((predicted[1, 2]) / (a * b))
                deficit = min(1 - left, 1 - right)
                assert deficit * support <= 2 - lamA + 1e-10
                assert abs(np.vdot(beta, v)) ** 2 <= support + 1e-12
                n += 1
    save("fresh_entrywise_Fourier_and_support_inequality", dict(instances=n, max_entry_error=max_error))


def exact_probability_checks():
    # The quadratic form with half the eigenvalues 0 and half 2 has an exact beta law.
    max_ratio, count = 0.0, 0
    for d in [2, 4, 16, 64, 256, 1024, 4096]:
        for t in np.linspace(0.01, 0.99, 99):
            exact = 2 * betainc(d / 2, d / 2, (1 - t) / 2)
            bound = 3 * np.exp(-d * t * t / 64)
            assert exact <= bound + 1e-14
            max_ratio = max(max_ratio, exact / bound)
            count += 1
    # Exact L=2 deficit cdf versus the single-edge bound, including endpoints.
    t = np.r_[0, np.geomspace(1e-12, 0.99, 200), 1]
    exact = 2 / np.pi * np.arccos(1 - t)
    bound = np.minimum(1, 2 * np.sqrt(t / 2))
    assert np.max(exact - bound) < 1e-12
    # Numerical verification of the uniform-in-L deficit tail argument.
    for t0 in np.geomspace(1e-12, 0.5, 100):
        LL = np.geomspace(2, 1e8, 200)
        BB = np.minimum(np.sqrt(2) * LL * np.sqrt(t0), 8 / LL)
        assert np.max(BB) <= np.sqrt(8 * np.sqrt(2)) * t0 ** 0.25 + 1e-12
    # Sine-vector lower bound without any Fourier matrix.
    for k in [2, 3, 7, 31, 100]:
        u = np.sqrt(2 / (k + 1)) * np.sin(np.arange(1, k + 1) * np.pi / (k + 1))
        assert abs(np.sum(u * u) - 1) < 1e-13
        assert abs(2 * np.sum(u[:-1] * u[1:]) - 2 * np.cos(np.pi / (k + 1))) < 1e-13
    save("exact_distribution_and_path_checks", dict(beta_law_instances=count, max_tail_to_bound_ratio=float(max_ratio),
          L2_cdf_and_uniform_deficit="passed", sine_vector_normalization="passed"))


def independent_haar_checks():
    # Integrate on two separate finite/infinite intervals, unlike explore.py.
    mu = quad(lambda z: z * np.exp(-z), 0, 2)[0] + 2 * np.exp(-2)
    alpha = quad(lambda z: z * z * np.exp(-z), 0, 2)[0] + 6 * np.exp(-2)
    gap = 1 - 3 / np.e ** 2
    assert abs(alpha - mu - gap) < 1e-14
    assert 1 - 0.1 / gap > 0.8
    # Stress-test the variational overlap bound on arbitrary finite Hermitian perturbations.
    worst_slack = 10.0
    for p in [2, 3, 8, 16]:
        for _ in range(30):
            Q = rng.normal(size=(p, p)) + 1j * rng.normal(size=(p, p))
            E = (Q + Q.conj().T) / 2
            E *= 0.1 / np.max(np.abs(np.linalg.eigvalsh(E)))
            # The actual Haar perturbation has zero in the signal diagonal.
            E[0, 0] = 0
            E *= 0.1 / max(0.1, np.max(np.abs(np.linalg.eigvalsh(E))))
            B = E + np.diag([alpha] + [mu] * (p - 1))
            _, v = np.linalg.eigh(B)
            ov = float(abs(v[0, -1]) ** 2)
            slack = ov - (1 - 0.1 / gap)
            worst_slack = min(worst_slack, slack)
            assert slack >= -1e-12
    # Conditional frame compression with independently built Gram-Schmidt columns.
    p, m = 5, 20000
    cols = []
    for _ in range(p):
        z = rng.normal(size=m) + 1j * rng.normal(size=m)
        for u in cols:
            z -= u * np.vdot(u, z)
        z /= np.linalg.norm(z)
        cols.append(z)
    h, V = cols[0], np.column_stack(cols[1:])
    w = np.minimum(m * np.abs(h) ** 2, 2)
    ah = float(np.vdot(h, w * h).real)
    mh = float((w.sum() - ah) / (m - 1))
    C = np.einsum("ki,k,kj->ij", V.conj(), w, V, optimize=False)
    b = np.einsum("ki,k,k->i", V.conj(), w, h, optimize=False)
    assert np.all(np.isfinite(C)) and np.all(np.isfinite(b))
    save("independent_Haar_integrals_and_perturbations", dict(mu=mu, alpha=alpha, gap=gap,
         perturbation_tests=120, minimum_slack=worst_slack, conditional_frame_p=p, conditional_frame_m=m,
         compression_norm=float(np.linalg.norm(C - mh * np.eye(p - 1), 2)), cross_norm=float(np.linalg.norm(b))))


def tex_checks():
    s = Path("main.tex").read_text()
    stack = []
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
        kind, env = match.groups()
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack.pop() == env, (kind, env, stack)
    assert not stack
    labels = re.findall(r"\\label\{([^}]+)\}", s)
    refs = re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", s)
    assert len(labels) == len(set(labels))
    assert set(refs) <= set(labels)
    cites = [k.strip() for grp in re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", s) for k in grp.split(",")]
    bib = re.findall(r"\\bibitem\{([^}]+)\}", s)
    assert set(cites) <= set(bib)
    # Brace check ignores escaped braces, which occur in mathematical sets.
    unescaped = re.sub(r"\\[{}]", "", s)
    depth = 0
    for ch in unescaped:
        depth += (ch == "{") - (ch == "}")
        assert depth >= 0
    assert depth == 0
    compiled = Path("PAPER.pdf").exists()
    pages = None
    if compiled:
        pdf = PdfReader("PAPER.pdf")
        pages = len(pdf.pages)
        extracted = "\n".join(page.extract_text() for page in pdf.pages)
        assert "??" not in extracted
        build = Path("build.log").read_text()
        assert "Writing `PAPER.pdf`" in build
        assert "warning:" not in build and "error:" not in build
    save("LaTeX_structure", dict(environments="balanced", braces="balanced", labels=len(labels),
          unresolved_references=[], bibliography_entries=len(bib), compiled=compiled, pages=pages))


fresh_fourier_audit()
exact_probability_checks()
independent_haar_checks()
tex_checks()
out["status"] = "all separate checks passed; not formal verification or external peer review"
Path("audit_checks.json").write_text(json.dumps(out, indent=2) + "\n")
print(out["status"])
