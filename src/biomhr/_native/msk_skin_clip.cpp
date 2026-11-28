// Clip finite tendon segments to an oriented triangular skin volume.
#include "mhr_proximity.cpp"

static bool segment_box(V p, V d, double length, const Node& node) {
    double lo = 0., hi = length;
    for (int axis = 0; axis < 3; ++axis) {
        const double a = node.lo[axis] - p[axis];
        const double b = node.hi[axis] - p[axis];
        if (std::abs(d[axis]) < 1e-14) {
            if (a > 1e-10 || b < -1e-10) return false;
        } else {
            const double t1 = a / d[axis], t2 = b / d[axis];
            lo = std::max(lo, std::min(t1, t2) - 1e-10);
            hi = std::min(hi, std::max(t1, t2) + 1e-10);
            if (hi < lo) return false;
        }
    }
    return true;
}

static void segment_cuts(const Tree& tree, int id, V p, V d, double length,
                         std::vector<double>& cuts) {
    const Node& node = tree.nodes[id];
    if (!segment_box(p, d, length, node)) return;
    if (!node.count) {
        segment_cuts(tree, node.left, p, d, length, cuts);
        segment_cuts(tree, node.right, p, d, length, cuts);
        return;
    }
    for (int i = node.start; i < node.start + node.count; ++i) {
        const Tri& tri = tree.triangles[tree.order[i]];
        const V ab = tri.b - tri.a, ac = tri.c - tri.a, h = cross(d, ac);
        const double det = dot(ab, h);
        if (std::abs(det) < 1e-15) continue;
        const V a = p - tri.a, q = cross(a, ab);
        const double u = dot(a, h) / det, v = dot(d, q) / det;
        if (u < -1e-10 || v < -1e-10 || u + v > 1. + 1e-10) continue;
        const double t = dot(ac, q) / det;
        if (t > 1e-9 && t < length - 1e-9) cuts.push_back(t);
    }
}

extern "C" void msk_skin_clip(const void* handle, const double* segments, int64_t count,
                              int capacity, double* spans, int* sizes, int threads) {
    const Tree& tree = *static_cast<const Tree*>(handle);
    #pragma omp parallel num_threads(threads) if(count >= 128)
    {
        std::vector<double> cuts;
        std::vector<Hit> scratch;
        cuts.reserve(16);
        scratch.reserve(32);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < count; ++i) {
            const V p = readv(segments + 6*i), delta = readv(segments + 6*i + 3) - p;
            const double length = std::sqrt(norm2(delta));
            sizes[i] = 0;
            if (length < 1e-8) continue;
            const V d = delta * (1. / length);
            cuts.clear();
            cuts.push_back(0.);
            cuts.push_back(length);
            segment_cuts(tree, 0, p, d, length, cuts);
            std::sort(cuts.begin(), cuts.end());
            double start = 0.;
            for (double end : cuts) {
                if (end - start < 1e-9) continue;
                if (tree.inside(p + d * ((start + end) * .5), scratch)) {
                    const int slot = sizes[i]++;
                    if (slot < capacity) {
                        spans[2*(i*capacity + slot)] = start / length;
                        spans[2*(i*capacity + slot) + 1] = end / length;
                    }
                }
                start = end;
            }
        }
    }
}
