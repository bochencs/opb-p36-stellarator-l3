import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["CHECK_DIR"])
import check
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls
from scipy.spatial import cKDTree

lib = ct.CDLL("./scratch/field.so")
lib.evaluate.restype = None
workers = int(os.getenv("WORKERS", "4"))
modes = check.load_target()
groups = np.array([check.transform(index) for index in range(4)])
boundary = check.surface(modes, 64, 128, 0.5)[0]
tree = cKDTree(np.vstack([boundary * group for group in groups]))
pol, tor, radial, vertical = np.abs(np.array(modes)).T
cover = (
    np.linalg.norm([radial.sum(), 2 * tor @ radial, 2 * tor @ vertical]) * np.pi / 256
    + np.hypot(pol @ radial, pol @ vertical) * np.pi / 128
)
freq = (np.arange(33) + 1) // 2
phase = np.where(np.arange(33) % 2, 0, np.pi / 2)
tau = 2 * np.pi


def basis(angle, order=0):
    return np.sin(angle[..., None] * freq + phase + order * np.pi / 2) * freq**order


def ptr(array):
    assert array.flags.c_contiguous
    return ct.c_void_p(array.ctypes.data)


def unpack(state):
    return state[:396].reshape(4, 3, 33), np.r_[1.0, state[396:]]


class Field:
    def __init__(self, nphi, ntheta, nodes, shift=0):
        points, normals, weights = check.surface(modes, nphi, ntheta, shift)
        self.points, self.normals = map(np.ascontiguousarray, (points, normals))
        self.weight = np.sqrt(weights / weights.sum())
        self.nodes = nodes
        angle = (np.arange(nodes) + shift) * tau / nodes
        self.matrix = np.vstack([basis(angle), basis(angle, 1)])
        self.transform = (
            np.kron(self.matrix, np.eye(3)).reshape(-1, 33, 3).transpose(0, 2, 1).copy().reshape(-1, 99)
        )

    def __call__(self, state, derivative=True):
        coils, currents = unpack(state)
        position, velocity = [
            np.ascontiguousarray(block)
            for block in np.split(self.matrix @ coils.transpose(0, 2, 1), 2, axis=1)
        ]
        count = len(self.weight)
        residual = np.empty(count)
        gradient = np.empty((4, count, self.nodes * 6)) if derivative else None
        amps = np.empty((count, 3))
        lib.evaluate(
            count,
            self.nodes,
            workers,
            ptr(self.points),
            ptr(self.normals),
            ptr(position),
            ptr(velocity),
            ptr(currents),
            ptr(residual),
            ptr(gradient) if derivative else None,
            ptr(amps),
        )
        residual *= self.weight
        if not derivative:
            return residual
        jac = np.empty((count, 399))
        jac[:, :396].reshape(count, 4, 99)[:] = (gradient @ self.transform).transpose(1, 0, 2)
        jac[:, 396:] = amps
        return residual, jac * self.weight[:, None]


def norm(array):
    return np.linalg.norm(array, axis=-1)


def dot(first, second):
    return np.sum(first * second, axis=-1)


def outer(first, second):
    return (first[..., None] * second[..., None, :]).reshape(-1, 99)


def peaks(values):
    return (values >= np.roll(values, 1, axis=-1)) & (values > np.roll(values, -1, axis=-1))


class Geometry:
    def __init__(self, samples, margin):
        self.samples, self.margin = samples, margin
        self.matrices = [basis(np.arange(samples) * tau / samples, order) for order in range(4)]

    def __call__(self, state, metric=False):
        coils, currents = unpack(state)
        position, vel, acc, jerk = [matrix @ coils.transpose(0, 2, 1) for matrix in self.matrices]
        speed = norm(vel)
        unit = vel / speed[..., None]
        step = np.pi / 32768
        fourth = norm(coils.transpose(0, 2, 1)) @ freq**4 + 1e-9
        self.envelopes = []

        def envelope(data, matrix, temperature):
            sizes = norm(data)
            maximum = sizes.max(1)
            weights = np.exp((sizes - maximum[:, None]) / temperature)
            total = weights.sum(1)
            derivative = (
                data * (weights / np.maximum(sizes, 1e-12) / total[:, None])[..., None]
            ).transpose(0, 2, 1) @ matrix
            if metric:
                idx, loc = np.where(weights > 1e-7)
                dense = (
                    outer(data[idx, loc] / sizes[idx, loc, None], matrix[loc])
                    - derivative.reshape(4, 99)[idx]
                )
                self.envelopes.append(
                    (idx, dense * np.sqrt(weights[idx, loc] / total[idx] / temperature)[:, None])
                )
            return maximum + temperature * np.log(total), derivative.reshape(4, 99)

        smoothing = 0.125 if self.samples >= 4096 else 1.0
        third, jerk_gradient = envelope(jerk, self.matrices[3], 0.018 * smoothing)
        second, acc_gradient = envelope(acc, self.matrices[2], 0.002 * smoothing)
        third += fourth * step + 1e-9
        second += third * step + 1e-9
        low = speed - second[:, None] * step - 1e-9
        high = speed + second[:, None] * step + 1e-9
        cross = np.cross(vel, acc)
        magnitude = norm(cross)
        direction = cross / np.maximum(magnitude[..., None], 1e-14)
        curvature = (magnitude + high * third[:, None] * step + 1e-9) / low**3 + 1e-9
        length = speed.mean(1) * tau
        error = np.pi * step * second + 1e-9
        msc = (curvature**2 * high).mean(1) * tau / (length - error) + 1e-9
        values, rows = [], []

        def add(value, deriv, scale):
            values.append(np.atleast_1d(value) / scale)
            rows.append(np.atleast_2d(deriv) / scale)

        def local(indices, deriv):
            result = np.zeros((len(indices), 399))
            result[:, :396].reshape(-1, 4, 99)[np.arange(len(indices)), indices] = deriv
            return result

        _, first, second_basis, _ = self.matrices
        index = np.arange(4)
        dlength = (unit.transpose(0, 2, 1) @ first).reshape(4, 99) * (tau / self.samples)
        dfourth = (coils * freq**4 / np.maximum(norm(coils.transpose(0, 2, 1))[:, None], 1e-16)).reshape(
            4, 99
        )

        def maximum_grad(data, matrix):
            loc = norm(data).argmax(1)
            vec = data[index, loc]
            return outer(vec / norm(vec)[:, None], matrix[loc])

        dthird = jerk_gradient + step * dfourth
        dsecond = acc_gradient + step * dthird
        derror = np.pi * step * dsecond
        margin = self.margin
        add((length + error).sum() - 24.09999 + margin * 0.005, local(index, dlength + derror).sum(0), 2.0)
        dkvel = (
            np.cross(acc, direction) / low[..., None] ** 3
            + unit * (third[:, None] * step / low**3 - 3 * curvature / low)[..., None]
        )
        dkacc = np.cross(direction, vel) / low[..., None] ** 3
        dksecond = step * (third[:, None] * step / low**3 + 3 * curvature / low)
        dkthird = step * high / low**3
        factor = 2 * curvature * high
        dmsc = (
            (
                (dkvel * factor[..., None] + unit * curvature[..., None] ** 2).transpose(0, 2, 1) @ first
                + (dkacc * factor[..., None]).transpose(0, 2, 1) @ second_basis
            ).reshape(4, 99)
            * tau
            / self.samples
        )
        dmsc += tau * (
            (factor * dksecond + step * curvature**2).mean(1)[:, None] * dsecond
            + (factor * dkthird).mean(1)[:, None] * dthird
        )
        dmsc = (dmsc - msc[:, None] * (dlength - derror)) / (length - error)[:, None]
        add(msc - 5.34999 + 0.01 * margin, local(index, dmsc), 12.0)
        idx, loc = np.where(peaks(curvature) & (curvature > 3.7))

        def peak_gradient(sample):
            sample = sample % self.samples
            return (
                outer(dkvel[idx, sample], first[sample])
                + outer(dkacc[idx, sample], second_basis[sample])
                + dksecond[idx, sample, None] * dsecond[idx]
                + dkthird[idx, sample, None] * dthird[idx]
            )

        center = curvature[idx, loc]
        previous = curvature[idx, loc - 1]
        following = curvature[idx, (loc + 1) % self.samples]
        drop = np.maximum(2 * center - previous - following, 1e-10)
        offset = (following - previous) * 0.5 / drop
        dpeak = peak_gradient(loc)
        before, after = peak_gradient(loc - 1), peak_gradient(loc + 1)
        slope = 0.5 * (after - before)
        bend = after + before - 2 * dpeak
        angle = (loc + offset) * tau / self.samples
        for _ in range(3):
            tangent, accel, change, snap = [
                np.einsum("ijk,ik->ij", coils[idx], basis(angle, order)) for order in range(1, 5)
            ]
            speed_peak = norm(tangent)
            velocity_unit = tangent / speed_peak[:, None]
            speed_rate = dot(velocity_unit, accel)
            speed_bend = (dot(accel, accel) + dot(tangent, change) - speed_rate**2) / speed_peak
            product = np.cross(tangent, accel)
            rate = np.cross(tangent, change)
            size = norm(product)
            axis = product / size[:, None]
            size_rate = dot(axis, rate)
            size_bend = (dot(rate, rate) - size_rate**2) / size + dot(
                axis, np.cross(accel, change) + np.cross(tangent, snap)
            )
            lower = speed_peak - second[idx] * step - 1e-9
            upper = speed_peak + second[idx] * step + 1e-9
            peak = (size + upper * third[idx] * step + 1e-9) / lower**3
            rate_peak = (
                size_rate + speed_rate * third[idx] * step
            ) / lower**3 - 3 * peak * speed_rate / lower
            bend_peak = (
                (size_bend + speed_bend * third[idx] * step) / lower**3
                - 6 * rate_peak * speed_rate / lower
                - 3 * peak * (speed_bend / lower + 2 * (speed_rate / lower) ** 2)
            )
            angle += np.clip(rate_peak / np.maximum(-bend_peak, 1e-5), -0.003, 0.003)
        tangent_grad = (
            np.cross(accel, axis) / lower[:, None] ** 3
            + velocity_unit * (third[idx] * step / lower**3 - 3 * peak / lower)[:, None]
        )
        accel_grad = np.cross(axis, tangent) / lower[:, None] ** 3
        dpeak = outer(tangent_grad, basis(angle, 1)) + outer(accel_grad, basis(angle, 2))
        dpeak += (step * (third[idx] * step / lower**3 + 3 * peak / lower))[:, None] * dsecond[idx] + (
            step * upper / lower**3
        )[:, None] * dthird[idx]
        self.peak_motion = local(idx, (slope + offset[:, None] * bend) / np.sqrt(drop[:, None] * 30))
        if metric:
            self.peak_coils = idx
            self.curvature_rows = []
            for coil in index:
                interval = slice(None, None, max(1, self.samples // 128))
                change = outer(dkvel[coil, interval], first[interval]) + outer(
                    dkacc[coil, interval], second_basis[interval]
                )
                self.curvature_rows.append(
                    change * np.sqrt(high[coil, interval, None] * tau / (6 * length[coil] * len(change)))
                )
        add(peak - 5.24995 + 0.045 * margin, local(idx, dpeak), 30.0)
        for sign, bound in [(-1, -0.14), (1, 3.9)]:
            idx, loc = np.where(peaks(sign * speed) & (sign * speed > bound - 0.15))
            add(
                sign * speed[idx, loc] + step * second[idx] - bound,
                local(idx, sign * outer(unit[idx, loc], first[loc]) + step * dsecond[idx]),
                1.0,
            )
        add(fourth - 4990, local(index, dfourth), 5000.0)
        for sign, bound in [(-1, -0.500001), (1, 1.499999)]:
            add(sign * currents[1:] - bound, sign * np.eye(399)[-3:], 1.0)

        if self.samples < 1024:
            stride = max(1, self.samples // (256 if margin < 0.1 else 128))
            small = np.ascontiguousarray(position[:, ::stride])
            matches = np.empty((4096, 5), np.int32)
            count = lib.pairs(small.shape[1], ptr(small), ct.c_double(0.12**2), ptr(matches))
        if self.samples >= 1024:
            polygon = np.ascontiguousarray(position[:, :: self.samples // 1024])
            candidate = np.empty((8192, 7))
            count = lib.segments(ptr(polygon), ptr(candidate))
            group, left, right, start, end = candidate[:count, :5].astype(int).T
            along, across = candidate[:count, 5:].T
            matrix = self.matrices[0][:: self.samples // 1024]

            def interpolate(loc, weight):
                return matrix[loc] + weight[:, None] * (matrix[(loc + 1) % 1024] - matrix[loc])

            first_basis, last_basis = interpolate(start, along), interpolate(end, across)
            diff = (
                np.einsum("bij,bj->bi", coils[left], first_basis)
                - np.einsum("bij,bj->bi", coils[right], last_basis) * groups[group]
            )
            distance = norm(diff)
            outward = diff / distance[:, None]
            grad = local(right, outer(outward * groups[group], last_basis)) - local(
                left, outer(outward, first_basis)
            )
            sag = (tau / 1024) ** 2 / 8
            add(
                0.0950002 + 0.0005 * margin + sag * (second[left] + second[right]) - distance,
                grad + sag * (local(left, dsecond[left]) + local(right, dsecond[right])),
                0.15,
            )
        elif count:
            group, left, right, start, end = matches[:count].T
            angles = np.stack([start, end]) * tau / small.shape[1]
            matrix = np.stack([coils[left], coils[right] * groups[group, :, None]])
            for iteration in range(4):
                design = basis(angles)
                delta = np.einsum("abcd,abd->abc", matrix, design)
                diff = delta[0] - delta[1]
                if iteration == 3:
                    break
                tangent = np.einsum("bcd,bd->bc", matrix[1], basis(angles[1], 1))
                bend = np.einsum("bcd,bd->bc", matrix[1], basis(angles[1], 2))
                angles[1] += np.clip(
                    dot(tangent, diff) / np.maximum(dot(tangent, tangent) - dot(bend, diff), 0.01),
                    -0.03,
                    0.03,
                )
            distance = norm(diff)
            outward = diff / distance[:, None]
            grad = local(right, outer(outward * groups[group], design[1])) - local(
                left, outer(outward, design[0])
            )
            sag = (tau / 1024) ** 2 / 8
            add(
                0.095007 + 0.0005 * margin + sag * (second[left] + second[right]) - distance,
                grad + sag * (local(left, dsecond[left]) + local(right, dsecond[right])),
                0.15,
            )
        distance, nearest = tree.query(position, distance_upper_bound=0.30)
        idx, loc = np.where(peaks(-distance) & (distance < 0.29))
        outward = (position[idx, loc] - tree.data[nearest[idx, loc]]) / distance[idx, loc, None]
        cover_grad = maximum_grad(vel, first) + step * dsecond
        add(
            0.20001 + 0.001 * margin + cover + high.max(1)[idx] * np.pi / 1024 - distance[idx, loc],
            local(idx, cover_grad[idx] * np.pi / 1024 - outer(outward, self.matrices[0][loc])),
            0.2,
        )
        return np.concatenate(values), np.vstack(rows)

    def update_metric(self, hess, multipliers):
        motion = self.peak_motion
        peak_weights = multipliers[5 : 5 + len(motion)]
        hess += motion.T @ (motion * peak_weights[:, None])
        for coil, change in enumerate(self.curvature_rows):
            block = slice(99 * coil, 99 * coil + 99)
            msc_weight = multipliers[1 + coil]
            hess[block, block] += msc_weight * (change.T @ change)
            peak = peak_weights[self.peak_coils == coil].sum()
            weights = [
                4e-5 * msc_weight + 4e-6 * peak,
                1.51e-4 * multipliers[0] + 0.00025 * msc_weight + 0.00005 * peak,
            ]
            for (indices, rows), weight in zip(self.envelopes, weights):
                local = rows[indices == coil]
                hess[block, block] += weight * (local.T @ local)


def quadratic(hess, grad, values, rows, penalty):
    factor = cho_factor(hess, check_finite=False)
    step = -cho_solve(factor, grad, check_finite=False)
    inverse = cho_solve(factor, rows.T, check_finite=False)
    dual = rows @ inverse + np.eye(len(values)) / penalty
    violation = values + rows @ step
    active = violation > 0
    for _ in range(25):
        if not active.any():
            return step
        multipliers = np.linalg.solve(dual[active][:, active], violation[active])
        new = violation - dual[:, active] @ multipliers > 1e-11
        new[active] = multipliers > 0
        if np.array_equal(new, active):
            break
        active = new
    else:
        root = np.linalg.cholesky(dual)
        multipliers = nnls(root.T, solve_triangular(root, violation, lower=True), maxiter=2000)[0]
        return step - inverse @ multipliers
    return step - inverse[:, active] @ multipliers


def initial(seed):
    rng = np.random.default_rng(seed)
    coils = np.zeros((4, 3, 33))
    for index in range(4):
        angle = (index + 0.5) * np.pi / 8
        if seed:
            angle += rng.uniform(-0.045, 0.045)
        radial_direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        radius = rng.uniform(0.54, 0.75) if seed else 0.7
        coils[index, :, 0] = radial_direction
        coils[index, :, 2] = radius * radial_direction
        coils[index, 2, 1] = radius
    return np.r_[coils.ravel(), rng.uniform(0.85, 1.15, 3) if seed else np.ones(3)]


def solve(state, field, geometry, iterations, damping, strength, name, warmup=False):
    scale = np.r_[np.tile(1 + (freq / 2) ** 4, 12), [0.003] * 3]
    start = time.time()
    anchor = state.copy()
    boost = 8.0
    for iteration in range(iterations):
        residual, jac = field(state)
        objective = residual @ residual
        values, rows = geometry(state, True)
        penalty = strength * max(objective, 1e-10)
        merit = objective + penalty * np.sum(np.maximum(values, 0) ** 2)
        hess = jac.T @ jac
        if warmup:
            motion = geometry.peak_motion
            weights = penalty * np.maximum(values[5 : 5 + len(motion)], 0)
            hess += motion.T @ (motion * weights[:, None])
        else:
            geometry.update_metric(hess, penalty * np.maximum(values, 0))
        grad = jac.T @ residual
        if iteration and iteration % 12 == 0 and os.getenv("EXTRAPOLATE"):
            direction = state - anchor
            anchor = state.copy()
            guess = state + direction * min(boost, 0.018 / max(norm(direction), 1e-15))
            for _ in range(2):
                shifted, tangent = field(guess)
                slack, matrix = geometry(guess)
                correction = quadratic(
                    tangent.T @ tangent + np.diag(scale * 1e-8), tangent.T @ shifted, slack, matrix, penalty
                )
                guess += correction
            test = norm(field(guess, False)) ** 2 + penalty * norm(np.maximum(geometry(guess)[0], 0)) ** 2
            if test < merit:
                state[:] = guess
                anchor = state.copy()
                boost = min(100.0, boost * 1.5)
                continue
            boost = max(1.0, boost * 0.5)
        for attempt in range(12):
            damping = max(1e-13, damping)
            step = quadratic(hess + np.diag(scale * damping), grad, values, rows, penalty)
            predicted = (
                merit
                - norm(residual + jac @ step) ** 2
                - penalty * norm(np.maximum(values + rows @ step, 0)) ** 2
            )
            if predicted <= 0 or norm(step) > 0.5 or norm(step) == 0:
                damping *= 5
                continue
            trial = field(state + step, False)
            violations = geometry(state + step)[0]
            actual = merit - trial @ trial - penalty * norm(np.maximum(violations, 0)) ** 2
            ratio = actual / predicted
            if ratio > 0.04:
                state += step
                damping *= 0.5 if ratio > 0.8 else (1.6 if ratio < 0.35 else 1.0)
                break
            damping *= 3
        if damping > 1e3:
            damping = 1e-9
            break
        if iteration % 10 == 0 or iteration == iterations - 1:
            print(
                iteration,
                "%.4e %.3g %.2g %.2g %.2g %.2fs"
                % (objective, values.max(), damping, norm(step), merit, time.time() - start),
                flush=True,
            )
            np.save(name, state)
    np.save(name, state)
    return state, damping


def write_design(state, name):
    coils, currents = unpack(state)
    Path(name).mkdir(exist_ok=True)
    Path(name, "coils.json").write_text(
        json.dumps(dict(schema=1, coils=coils.tolist(), currents=currents.tolist()), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    name = "scratch/" + sys.argv[1]
    state = initial(int(sys.argv[2])) if sys.argv[2].isdigit() else np.load(sys.argv[2])
    damping = float(sys.argv[3])
    for config in sys.argv[4:]:
        count, nphi, ntheta, nodes, samples, margin, strength = map(float, config.split(","))
        field = Field(int(nphi), int(ntheta), int(nodes), 0.5 if nphi == 64 else 0.0)
        state, damping = solve(
            state, field, Geometry(int(samples), margin), int(count), damping, strength, name
        )
    write_design(state, name)
