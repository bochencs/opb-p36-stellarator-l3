#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

struct Vec {
    double xx, yy, zz;
    Vec operator+(Vec other) const { return {xx + other.xx, yy + other.yy, zz + other.zz}; }
    Vec operator-(Vec other) const { return {xx - other.xx, yy - other.yy, zz - other.zz}; }
    Vec operator*(Vec other) const { return {xx * other.xx, yy * other.yy, zz * other.zz}; }
    Vec operator*(double scale) const { return {xx * scale, yy * scale, zz * scale}; }
    double dot(Vec other) const { return xx * other.xx + yy * other.yy + zz * other.zz; }
    Vec cross(Vec other) const {
        return {yy * other.zz - zz * other.yy, zz * other.xx - xx * other.zz,
                xx * other.yy - yy * other.xx};
    }
};

constexpr Vec groups[] = {{1, 1, 1}, {-1, -1, 1}, {1, -1, -1}, {-1, 1, -1}};

extern "C" int pairs(int nodes, const Vec *position, double cutoff, int *output) {
    int count = 0;
    for (int group = 0; group < 4; ++group)
        for (int left = 0; left < 4; ++left)
            for (int right = left + (group == 0); right < 4; ++right) {
                auto distance = [&](int first, int second) {
                    Vec delta = position[left * nodes + (first + nodes) % nodes] -
                                position[right * nodes + (second + nodes) % nodes] * groups[group];
                    return delta.dot(delta);
                };
                for (int first = 0; first < nodes; ++first)
                    for (int second = 0; second < nodes; ++second) {
                        double value = distance(first, second);
                        if (value > cutoff || value > distance(first, second - 1) ||
                            value > distance(first, second + 1))
                            continue;
                        if (count == 4096)
                            return count;
                        for (int item : {group, left, right, first, second})
                            *output++ = item;
                        ++count;
                    }
            }
    return count;
}

extern "C" int segments(const Vec *position, double *output) {
    constexpr int nodes = 1024;
    int count = 0;
    double radii[4][64] = {};
    for (int coil = 0; coil < 4; ++coil)
        for (int block = 0; block < 64; ++block) {
            for (int offset = 0; offset <= 16; ++offset) {
                Vec diff = position[coil * nodes + (16 * block + offset) % nodes] -
                           position[coil * nodes + 16 * block + 8];
                radii[coil][block] = std::max(radii[coil][block], std::sqrt(diff.dot(diff)));
            }
        }
    for (int group = 0; group < 4; ++group)
        for (int left = 0; left < 4; ++left)
            for (int right = left + (group == 0); right < 4; ++right) {
                const Vec *first = position + nodes * left, *second = position + nodes * right;
                for (int block = 0; block < 64; ++block)
                    for (int other = 0; other < 64; ++other) {
                        Vec offset = first[16 * block + 8] - second[16 * other + 8] * groups[group];
                        double range = .097 + radii[left][block] + radii[right][other];
                        if (offset.dot(offset) > range * range)
                            continue;
                        for (int idx = 16 * block; idx < 16 * block + 16; ++idx) {
                            Vec tangent = first[(idx + 1) % nodes] - first[idx];
                            double best = .097 * .097, along = 0, across = 0;
                            int partner = -1;
                            for (int loc = 16 * other; loc < 16 * other + 16; ++loc) {
                                Vec delta = first[idx] - second[loc] * groups[group];
                                Vec direction =
                                    (second[(loc + 1) % nodes] - second[loc]) * groups[group];
                                double aa = tangent.dot(tangent), bb = tangent.dot(direction),
                                       cc = direction.dot(direction);
                                double dd = tangent.dot(delta), ee = direction.dot(delta);
                                double det = aa * cc - bb * bb;
                                double fraction =
                                    det > 0 ? std::clamp((bb * ee - cc * dd) / det, 0., 1.) : 0.;
                                double time = std::clamp((ee + bb * fraction) / cc, 0., 1.);
                                fraction = std::clamp((bb * time - dd) / aa, 0., 1.);
                                Vec separation = delta + tangent * fraction - direction * time;
                                if (separation.dot(separation) < best) {
                                    best = separation.dot(separation);
                                    partner = loc;
                                    along = fraction;
                                    across = time;
                                }
                            }
                            if (partner < 0)
                                continue;
                            for (int item : {group, left, right, idx, partner})
                                *output++ = item;
                            *output++ = along;
                            *output++ = across;
                            if (++count == 8192)
                                return count;
                        }
                    }
            }
    return count;
}

extern "C" void evaluate(int count, int nodes, int workers, const Vec *points, const Vec *normal,
                         const Vec *position, const Vec *velocity, const double *current,
                         double *residual, Vec *gradient, double *amps) {
    auto run = [&](int worker) {
        std::vector<double> inverse(16 * nodes);
        for (int row = count * worker / workers; row < count * (worker + 1) / workers; ++row) {
            Vec fields[4] = {}, total = {};
            for (int group = 0; group < 4; ++group) {
                Vec point = points[row] * groups[group];
                for (int coil = 0; coil < 4; ++coil) {
                    Vec sum = {};
                    for (int index = coil * nodes; index < (coil + 1) * nodes; ++index) {
                        Vec delta = point - position[index];
                        double inv = 1 / std::sqrt(delta.dot(delta));
                        inverse[group * 4 * nodes + index] = inv;
                        sum = sum + velocity[index].cross(delta) * (inv * inv * inv);
                    }
                    fields[coil] = fields[coil] + sum * groups[group] * (group < 2 ? 1 : -1);
                }
            }
            for (int coil = 0; coil < 4; ++coil)
                total = total + fields[coil] * current[coil];
            double reciprocal = 1 / std::sqrt(total.dot(total));
            residual[row] = normal[row].dot(total) * reciprocal;
            if (!gradient)
                continue;
            Vec adjoint = (normal[row] - total * (residual[row] * reciprocal)) * reciprocal;
            for (int coil = 1; coil < 4; ++coil)
                amps[3 * row + coil - 1] = adjoint.dot(fields[coil]);
            for (int group = 0; group < 4; ++group) {
                Vec point = points[row] * groups[group];
                for (int coil = 0; coil < 4; ++coil) {
                    Vec dual = adjoint * groups[group] * (current[coil] * (group < 2 ? 1 : -1));
                    Vec *out = gradient + (coil * count + row) * 2 * nodes;
                    for (int sample = 0; sample < nodes; ++sample) {
                        int index = coil * nodes + sample;
                        Vec delta = point - position[index];
                        double inv = inverse[group * 4 * nodes + index], cube = inv * inv * inv;
                        Vec moment = dual.cross(velocity[index]);
                        Vec first = (delta * (3 * inv * inv * moment.dot(delta)) - moment) * cube;
                        Vec second = delta.cross(dual) * cube;
                        out[sample] = group ? out[sample] + first : first;
                        out[nodes + sample] = group ? out[nodes + sample] + second : second;
                    }
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int worker = 1; worker < workers; ++worker)
        threads.emplace_back(run, worker);
    run(0);
    for (auto &thread : threads)
        thread.join();
}
