# Sixteen-coil stellarator reconstruction

Four degree-16 Fourier curves generate the sixteen filaments by symmetry. The submitted design achieves **$Q=2.207466\times10^{-9}$** (`L3`, 16.98% below the built-in record $R=2.659043\times10^{-9}$).

| Evaluation | Result |
| --- | ---: |
| Official `check.py` | valid |
| Standalone score | 35.65819361010483 |
| Official Judge reward (locally reproduced) | 26.466506982976952 / 100 |
| L4 threshold | $2.659043\times10^{-10}$ |

`submission/coils.json` is the complete 9,152-byte design. `check_output.txt` contains the unmodified checker output. [Proof.md](Proof.md) gives the field derivative, numerical checks, and scoring calculation. [log.md](log.md) records the search.

## Verify the design

Run from the package root. Export `CHECK_DIR` pointing to the official `tests` directory containing `check.py`, `files/target.json`, `judge.py`, and `judge.json`. Use Python with **NumPy 2.2.6** for the checker.

```sh
python3 -B "$CHECK_DIR/check.py" submission > verified.txt
cat verified.txt
python3 -B score.py verified.txt
```

`score.py` passes the final JSON line to the supplied `judge.judged` function. The standalone score and the converted points use different scales. The elapsed time in the JSON varies by machine.

## Reproduce the search

Export `CHECK_DIR` as above. The optimization environment used Python 3.13.13, NumPy 2.5.5, SciPy 1.18.1, and Apple Clang 21.0.0 on arm64. The checker runs separately in its pinned NumPy environment. Set `PYTHON` to the optimization interpreter if it is not `python3`.

```sh
sh replay.sh
cmp submission/coils.json scratch/polished/coils.json
```

The script compiles the C++17 kernel, constructs seed 67, and repeats the selected optimization stages without reading the submitted design. It writes intermediates under `scratch`. A full local replay reproduced `coils.json` byte for byte. Floating-point differences in linear algebra or compilation can change step acceptance; evaluate a new run with the checker.

| File | Role |
| --- | --- |
| `field.cpp` | Threaded field, nodal adjoints, current derivatives, and segment distances |
| `explore.py` | Tilted starting curves and an optional parameter redistribution experiment |
| `optimize.py` | Fourier projection, geometric bounds, damped constrained least squares, and extrapolation |
| `polish.py` | Full coarse and fine quadrature passes with a grid agreement check |

For individual stages, `optimize.py` takes an output stem, seed or checkpoint, initial damping, and one or more comma-separated schedules. Each schedule specifies iterations, toroidal nodes, poloidal nodes, coil nodes, geometry samples, interior margin factor, and penalty multiplier.

## References

- M. Landreman and E. J. Paul, *Magnetic Fields with Precise Quasisymmetry for Plasma Confinement*, Phys. Rev. Lett. **128**, 035001 (2022), doi:10.1103/PhysRevLett.128.035001, arXiv:2108.03711.
- F. Wechsung, M. Landreman, A. Giuliani, A. J. Cerfon, and G. Stadler, *Precise stellarator quasi-symmetry can be achieved with electromagnetic coils*, Proc. Natl. Acad. Sci. **119**, e2202084119 (2022), doi:10.1073/pnas.2202084119.
