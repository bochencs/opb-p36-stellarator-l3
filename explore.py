from optimize import Geometry, Field, solve, unpack, np, basis, tau, sys, norm, initial


def reparametrize(state, seed):
    coils, currents = unpack(state)
    rng = np.random.default_rng(seed)
    angle = np.linspace(0, tau, 2049)
    matrix = basis(angle)
    output = []
    for coil in coils:
        speed = norm(basis(angle, 1) @ coil.T)
        length = np.cumsum(np.r_[0.0, speed[1:] + speed[:-1]])
        uniform = np.interp(angle, length * tau / length[-1], angle)
        new = angle + rng.uniform(-0.6, 1.3) * (uniform - angle)
        new += basis(angle)[:, 1:7] @ (rng.normal(size=6) * [0.1, 0.1, 0.04, 0.04, 0.018, 0.018])
        output.append(np.linalg.lstsq(matrix[:-1], basis(new[:-1]) @ coil.T, rcond=None)[0].T)
    return np.r_[np.ravel(output), currents[1:]]


def tilted(seed):
    rng = np.random.default_rng(seed)
    coils, currents = unpack(initial(seed))
    for coil in coils:
        radial = coil[:, 0].copy()
        toroidal = np.cross([0, 0, 1], radial)
        coil[:, 0] *= rng.uniform(0.92, 1.16)
        coil[2, 0] = rng.uniform(-0.12, 0.12)
        coil[:, 1] += rng.uniform(-0.25, 0.18) * toroidal
        coil[:, 2] += rng.uniform(-0.09, 0.09) * toroidal
        coil[:, 3:5] = rng.normal(size=(3, 2)) * 0.035
        if seed % 2:
            coil[2, 1] = rng.uniform(0.36, 0.58)
            coil[:, 2] *= 0.78
    order = np.roll(np.arange(4), seed % 4)
    return np.r_[coils[order].ravel(), currents[1:]]


if __name__ == "__main__":
    number = int(sys.argv[1])
    trial = tilted(number)
    solve(
        trial,
        Field(20, 24, 80),
        Geometry(256, 1),
        100,
        0.01,
        180,
        "scratch/tilt" + str(number),
        warmup=True,
    )
