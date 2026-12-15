# Unoriented Identity Rigidity for Complex Planar Billiards and Resolution of Glutsyuk's Conjectures on $k$-Reflective Billiards

**Authors:** Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`), Peiwei Wu

## Abstract

We prove an unconditional **Unoriented Identity Rigidity Theorem** for finite compositions of specular reflections along arbitrary complex formal (in particular, complex analytic) planar curve germs in $\mathbb{C}^2$ avoiding isotropic lines, together with a final complex affine Euclidean isometry $g \in \mathrm{Iso}(\mathbb{C}^2) = O_2(\mathbb{C}) \ltimes \mathbb{C}^2$. If the resulting formal map on unoriented lines is the identity, then after pushing all straight-line mirrors to $g$, merging/canceling powers of single smooth complex conics, commuting distinct confocal complex conics, and canceling consecutive identical contacts, the reduced nonlinear word is empty and $g = \mathrm{id}_{\mathbb{C}^2}$.

As immediate corollaries, we resolve three open problems in complex planar billiard theory simultaneously for all $k \ge 3$, plus a real smooth pseudo-billiard consequence:

1. **Glutsyuk's Conjecture A (all odd $k \ge 3$):** There exist no $k$-reflective complex analytic (or complex formal) planar billiards for any odd integer $k \ge 3$, with no restrictions on isotropic points at infinity $I_{1,2} = [1 : \pm i : 0]$, isotropic tangencies, singularities, or algebraicity.
2. **Glutsyuk's Conjecture B (all $k \ge 3$, even and odd):** For every $k \ge 3$, there exist no $k$-reflective complex analytic planar billiards whose mirrors all lie on a single irreducible complex analytic curve $a \subset \mathbb{CP}^2$.
3. **Complete Classification of Even-$k$ Reflective Billiards (all even $k \ge 2$):** Every even-$k$ reflective complex analytic or complex formal planar billiard reduces to the empty word with $g = \mathrm{id}_{\mathbb{C}^2}$ via the three elementary moves above (recovering Glutsyuk's $k=4$ classification and classifying $k=6, 8, \dots$).
4. **Real $C^\infty$ Planar Pseudo-Billiards (all odd $k \ge 3$):** No $C^\infty$ real planar pseudo-billiard (with arbitrary usual or skew reflection laws) admits a positive-measure set or infinite-order flat germ of regular odd-$k$ periodic orbits.

## Repository Contents

- `main.tex` — Complete LaTeX manuscript.
- `main.pdf` — Compiled preprint PDF.
- `verify/verify.py` — Standalone Python/SymPy verification script checking all new complex-geometric algebraic identities (Types 4 and 5 complex conics, conic-root uniqueness minors, all 12 complex ordinary flex and hyperflex local Laurent discriminant tests, the coincident-flag $a = \pm i$ switched differential obstruction, and concrete complex $4$- and $6$-reflective billiard examples).
- `CITATION.cff` / `.zenodo.json` — Structured citation and Zenodo archive metadata.

## Reproducing the Verification and PDF

```bash
python3 verify/verify.py
tectonic main.tex
```

## License

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).
