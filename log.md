# Search log

## Exploration

The input data were the official target modes and symmetry convention. The initial circular test used the starter's radius of 0.7 m. I varied toroidal angle, radius and current across seeds 1–36, then added out-of-plane tilt, offsets, second harmonics and changes in the reference coil across seeds 37–76. The search also tested 24 parameter redistributions blending the original angles with uniform arclength and refitting the Fourier coefficients.

The first useful solutions clustered near raw objectives of $2.7\times10^{-9}$ and $2.2\times10^{-9}$. The smaller value came from several distinct starts. The final replay uses seed 67 from the tilted family. The four curves have 396 Cartesian Fourier coefficients and three free relative currents. No parameter redistribution is needed in the selected replay.

## Constrained steps

Let $r$ be the weighted residual vector, $F$ its Jacobian, $c$ the scaled inequalities with feasible sign $c\le0$, and $A$ their Jacobian. The step model is

$$
\min_p\ \frac12\lVert r+Fp\rVert^2 + \frac12 p^T(\lambda D+M)p + \frac{\rho}{2}\lVert[c+Ap]_+\rVert^2.
$$

The diagonal $D$ damps high Fourier modes more strongly. The positive semidefinite metric $M$ models curvature-peak motion and, after warm-up, bending and derivative-envelope changes. For $K=F^TF+\lambda D+M$ and $p_0=-K^{-1}F^Tr$, the nonnegative dual problem has matrix $AK^{-1}A^T+I/\rho$ and right-hand side $c+Ap_0$. An active-set solve gives the multipliers, with nonnegative least squares as a fallback. A trial updates the damping according to the ratio of actual to predicted merit reduction.

During refinement, extrapolation along the previous twelve-step displacement is followed by two more linearized solves. The solver keeps the extrapolation only if the nonlinear merit improves. This helped with slow motion along nearly equivalent parameterizations.

## Geometry and validation

Two changes mattered near the limits. First, nearly tied acceleration maxima made gradient directions switch abruptly. Smooth upper envelopes for acceleration and jerk, together with Newton refinement of curvature peaks on the Fourier curves, reduced that switching. Second, a candidate based on sampled intercoil projections failed the official separation check. The later stages use closest points on the 1,024-segment polygons and subtract chord allowances. The official checker performs the full admission tests, including the 32,768-node envelopes and self-intersection checks.

The search used reduced quadrature for most steps. Tightening the penalties after each reduced-grid pass raised the raw objective slightly. Final polishing used both complete official field grids, followed by independent evaluation of the JSON coefficients.

| Accepted checkpoint | Official $Q$ |
| --- | ---: |
| First whole-segment refinement | 2.209425e-9 |
| Longer continuation | 2.208774e-9 |
| Tilted seed with extrapolation and both field grids | 2.207598e-9 |
| Final continuation and fine polish | 2.207466e-9 |

The final design reached **L3** with $Q=2.207466\times10^{-9}$ (16.98% below the built-in record $R=2.659043\times10^{-9}$). The standalone checker score is **35.658194** (`35.65819361010483`), corresponding to an official Judge reward (locally reproduced) of **26.466507** (`26.466506982976952`) under the benchmark's anchor conversion.

For a derivative check at the submitted coefficients I normalized a 399-component standard normal draw from `numpy.random.default_rng(2026)`. At centered step $10^{-7}$, the relative Euclidean differences between Jacobian-vector products and centered differences were $4.21\times10^{-9}$ for the 2,048 coarse field residuals and $1.99\times10^{-8}$ for the 344 constraint rows from `Geometry(4096, 0.0001)`.

The final objective is 8.30 times the L4 threshold. The tightest geometric restrictions are intercoil distance, total length, curvature and mean-square curvature. The boundary clearance has more than 5 cm of slack.

## References

- M. Landreman and E. J. Paul, *Magnetic Fields with Precise Quasisymmetry for Plasma Confinement*, Phys. Rev. Lett. **128**, 035001 (2022), doi:10.1103/PhysRevLett.128.035001, arXiv:2108.03711.
- F. Wechsung, M. Landreman, A. Giuliani, A. J. Cerfon, and G. Stadler, *Precise stellarator quasi-symmetry can be achieved with electromagnetic coils*, Proc. Natl. Acad. Sci. **119**, e2202084119 (2022), doi:10.1073/pnas.2202084119.
