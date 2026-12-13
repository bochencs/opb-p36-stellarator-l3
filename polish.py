import sys

from optimize import Field, Geometry, np, solve, write_design


def main():
    state = np.load(sys.argv[1])
    coarse = Field(32, 64, 256)
    fine = Field(64, 128, 512, 0.5)
    geometry = Geometry(4096, 0.0001)
    damping = 1e-8
    for field, count in [(coarse, 12), (fine, 4)]:
        state, damping = solve(state, field, geometry, count, damping, 2e6, "scratch/polished")
        low, high = [np.sum(grid(state, False) ** 2) for grid in (coarse, fine)]
        print("coarse", low, "fine", high)
        if abs(low - high) > max(1e-13, 0.005 * max(low, high)):
            raise ValueError("field grids disagree")
    write_design(state, "scratch/polished")


if __name__ == "__main__":
    main()
