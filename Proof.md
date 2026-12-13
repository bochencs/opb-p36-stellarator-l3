# Numerical verification

The quantity being verified is the fixed two-resolution vacuum-field objective. The input to the calculation is `submission/coils.json` (SHA-256 `82bc1bf74e825f395b747152197d86e5cef970173dc7312e00168d70307a3287`). The checker reports solver `coil-bs-trapezoid-1.0.0`, records `996384a025e4`, and `valid: true`.

## Field derivative

Let $x$ denote a surface point, $g$ a coil node, $v$ its parameter derivative, $d=x-g$, and $s=1/\lVert d\rVert$. A contribution to the field is $I(v\times d)s^3$, omitting the common positive quadrature factor. For a unit normal $n$ and field $B$, set

$$
r=\frac{n\cdot B}{\lVert B\rVert},\qquad
u=\frac{n-rB/\lVert B\rVert}{\lVert B\rVert}.
$$

Then $\delta r=u\cdot\delta B$. Differentiating the node contribution gives

$$
\nabla_g r=I s^3\left(3s^2d\,[d\cdot(u\times v)]-u\times v\right),\qquad
\nabla_v r=I s^3(d\times u).
$$

The current derivative contracts $u$ with the field of the corresponding unit-current group. For each symmetry copy, transform the observation point and adjoint into the generating frame and apply the signed current multiplier. All four diagonal transformations are proper rotations. For a Fourier basis function $f$, the coefficient derivative is the sum of $f\nabla_g r+f'\nabla_v r$ over nodes and copies. Multiplying each residual and derivative by $\sqrt{w/\sum w}$ gives the weighted least-squares system. Flux normalization cancels in $r$; the checker independently computes the normalized field for admission.

## Guarded geometry

With chord-error allowance $e = A\Delta^2 / 8 + g$, arc-length allowance $L_{\mathrm{err}} = \pi^2 A / 32768 + g$, pointwise curvature upper bound $\kappa_{\mathrm{hi}} = (\lVert\gamma'\times\gamma''\rVert + v_{\mathrm{hi}} W h + g) / v_{\mathrm{lo}}^3 + g$, and mean-square curvature upper bound $\mathrm{MSC}_{\mathrm{hi}} = 2\pi\,\mathrm{mean}(\kappa_{\mathrm{hi}}^2 v_{\mathrm{hi}}) / (L_{\mathrm{mid}} - L_{\mathrm{err}}) + g$ (using the checker's conservative envelopes $A, W, v_{\mathrm{lo}}, v_{\mathrm{hi}}$ and rounding guard $g$), the following extrema come from the unmodified checker output, rounded to nearest for display. Length includes the upper error allowance, and separation tests subtract the corresponding chord or cover allowances.

| Quantity | Computed bound | Required |
| --- | ---: | ---: |
| Total length (m) | 24.099989594 | ≤ 24.1 |
| Maximum curvature (1/m) | 5.249944114 | ≤ 5.25 |
| Maximum mean-square curvature (1/m²) | 5.349985833 | ≤ 5.35 |
| Minimum intercoil clearance (m) | 0.095000244 | ≥ 0.095 |
| Minimum boundary clearance (m) | 0.256838160 | ≥ 0.2 |
| Minimum speed (m/rad) | 0.356393437 | ≥ 0.1 |
| Maximum fourth-derivative bound | 859.916170 | ≤ 5000 |

The smallest clearance margin is about 0.244 micrometres. Retain the full coefficient precision. The checker also passed the upper speed limit, nonadjacent segment test, adjacent-arc projection test, current limits, and cross-section field checks.

## Two resolutions

| Quantity | Coarse | Fine |
| --- | ---: | ---: |
| Weighted objective | 2.18560962862345e-9 | 2.1856096672115244e-9 |
| Raw flux (Wb) | 0.02619629769770539 | 0.02619629769770538 |
| Minimum field (T) | 0.8965530326 | 0.8965652311 |
| Maximum field (T) | 1.1189922209 | 1.1190286993 |

The absolute objective difference is $3.859\times10^{-17}$, below the allowed $1.093\times10^{-11}$. With $H=J_{\rm fine}$, the penalty is $0.01H$ and the unrounded result is $2.2074657638836396\times10^{-9}$. Rounding upward to the next multiple of $10^{-15}$ gives

$$
Q=2{,}207{,}466\times10^{-15}=2.207466\times10^{-9}.
$$

For the built-in record $R=2.659043\times10^{-9}$ we have $R/10<Q<R$. The standalone checker score is $30+70\log_{10}(R/Q)=35.65819361010483$. The official Judge reward (locally reproduced) is $\min(50,20+80\log_{10}(R/Q))=26.466506982976952$.

## References

- M. Landreman and E. J. Paul, *Magnetic Fields with Precise Quasisymmetry for Plasma Confinement*, Phys. Rev. Lett. **128**, 035001 (2022), doi:10.1103/PhysRevLett.128.035001, arXiv:2108.03711.
- F. Wechsung, M. Landreman, A. Giuliani, A. J. Cerfon, and G. Stadler, *Precise stellarator quasi-symmetry can be achieved with electromagnetic coils*, Proc. Natl. Acad. Sci. **119**, e2202084119 (2022), doi:10.1073/pnas.2202084119.
