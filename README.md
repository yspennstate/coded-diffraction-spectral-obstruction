# A localized-signal obstruction to spectral universality for coded diffraction

Zenodo: [doi:10.5281/zenodo.24723012](https://doi.org/10.5281/zenodo.24723012) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
We prove a sharp logarithmic mask-count phase transition and matched-Gram separation from Haar sensing for spectral phase retrieval on a localized two-coordinate signal $\beta = a e_0 + b e_1$ ($a, b > 0$, $a^2 + b^2 = 1$) with bounded Lipschitz clipping $T(q) = \min(q, 2)$:
- **Zero-overlap regime ($L = o(\log p)$, including every fixed $L \ge 1$):** $\lambda_{\max}(M(X)) \to 1 + 2 a b$ and $\rho(X) \to 0$ in probability for every leading eigenvector, via exact weighted-cycle reduction and rare coherent intervals.
- **Large-mask regime ($L / \log p \to \infty$):** $\lambda_{\max}(M(X)) \to 1 + a b$ and $\rho(X) \to \frac{1}{2} + a b$ in probability.
- **Matched-Gram Haar separation ($L \ge 10^6$):** $X_H^* X_H = X^* X = L I_p$ identically, yet $\mathbb{P}(\rho(X_H) \ge 4/5) \to 1$ while $\rho(X) \to 0$.

## Contents
- `main.tex`, [`main.pdf`](main.pdf) — manuscript source and compiled PDF
- `figures/` — three vector PDF figures
- `explore.py`, `audit.py`, `verify_math.py` — standalone verification scripts (140 explicit Fourier instances, fourth-root enumerations, spectral gap integrals, and finite transition diagnostics)
- `LICENSE`, `SHA256SUMS`

## Reproducing checks
```bash
python verify_math.py
python explore.py
python audit.py
pdflatex main.tex && pdflatex main.tex
```
