// int8 quantized vector index for deltarag.
//
// Each vector is stored as int8 with one float scale (symmetric per-row
// quantization), so memory is 4x smaller than float32. Search computes int8 dot
// products with int32 accumulation over a set of candidate rows, and returns
// the best rows by approximate score. The Python side rescores those rows with
// the exact float vectors, so final scores are exact.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

inline int32_t dot_i8(const int8_t* a, const int8_t* b, int64_t d) {
    int32_t acc = 0;
    // Plain loop: clang and gcc vectorize this with NEON / AVX2 at -O3.
    for (int64_t i = 0; i < d; ++i) acc += int32_t(a[i]) * int32_t(b[i]);
    return acc;
}

float quantize_row(const float* src, int8_t* dst, int64_t d) {
    float maxabs = 0.0f;
    for (int64_t i = 0; i < d; ++i) maxabs = std::max(maxabs, std::fabs(src[i]));
    if (maxabs == 0.0f) {
        std::fill(dst, dst + d, int8_t(0));
        return 0.0f;
    }
    const float inv = 127.0f / maxabs;
    for (int64_t i = 0; i < d; ++i) {
        float v = std::nearbyint(src[i] * inv);
        dst[i] = int8_t(std::max(-127.0f, std::min(127.0f, v)));
    }
    return maxabs / 127.0f;
}

class Int8Index {
   public:
    explicit Int8Index(int64_t dim) : dim_(dim) {
        if (dim <= 0) throw std::invalid_argument("dim must be positive");
    }

    int64_t dim() const { return dim_; }
    int64_t size() const { return int64_t(scales_.size()); }
    int64_t memory_bytes() const { return int64_t(codes_.size() + scales_.size() * sizeof(float)); }

    // Appends rows. Returns the row number of the first one.
    int64_t add(py::array_t<float, py::array::c_style | py::array::forcecast> vectors) {
        auto buf = vectors.unchecked<2>();
        if (buf.shape(1) != dim_) throw std::invalid_argument("vector dimension mismatch");
        const int64_t first = size();
        const int64_t n = buf.shape(0);
        codes_.resize(size_t((first + n) * dim_));
        scales_.resize(size_t(first + n));
        for (int64_t r = 0; r < n; ++r) {
            scales_[size_t(first + r)] =
                quantize_row(buf.data(r, 0), codes_.data() + (first + r) * dim_, dim_);
        }
        return first;
    }

    // Approximate scores for the given rows (or all rows if `rows` is empty).
    py::array_t<float> scores(py::array_t<float, py::array::c_style | py::array::forcecast> query,
                              py::array_t<int64_t, py::array::c_style | py::array::forcecast> rows) const {
        std::vector<int8_t> q(static_cast<size_t>(dim_));
        const float qs = prepare_query(query, q);
        auto r = rows.unchecked<1>();
        const bool all = r.shape(0) == 0;
        const int64_t n = all ? size() : r.shape(0);
        py::array_t<float> out(n);
        auto o = out.mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = all ? i : r(i);
                o(i) = score_row(q.data(), qs, row);
            }
        }
        return out;
    }

    // Top `k` positions into `rows` (or row numbers, if `rows` is empty) by approximate score.
    py::tuple search(py::array_t<float, py::array::c_style | py::array::forcecast> query,
                     py::array_t<int64_t, py::array::c_style | py::array::forcecast> rows, int64_t k) const {
        std::vector<int8_t> q(static_cast<size_t>(dim_));
        const float qs = prepare_query(query, q);
        auto r = rows.unchecked<1>();
        const bool all = r.shape(0) == 0;
        const int64_t n = all ? size() : r.shape(0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row = all ? i : r(i);
            if (row < 0 || row >= size()) throw std::out_of_range("row out of range");
        }
        k = std::max<int64_t>(0, std::min(k, n));
        std::vector<std::pair<float, int64_t>> best;
        {
            py::gil_scoped_release release;
            best.reserve(size_t(n));
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = all ? i : r(i);
                best.emplace_back(score_row(q.data(), qs, row), i);
            }
            auto by_score = [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            };
            if (k < n) std::nth_element(best.begin(), best.begin() + k, best.end(), by_score);
            best.resize(size_t(k));
            std::sort(best.begin(), best.end(), by_score);
        }
        py::array_t<int64_t> idx(k);
        py::array_t<float> sc(k);
        auto pi = idx.mutable_unchecked<1>();
        auto ps = sc.mutable_unchecked<1>();
        for (int64_t i = 0; i < k; ++i) {
            pi(i) = best[size_t(i)].second;
            ps(i) = best[size_t(i)].first;
        }
        return py::make_tuple(idx, sc);
    }

   private:
    float prepare_query(const py::array_t<float, py::array::c_style | py::array::forcecast>& query,
                        std::vector<int8_t>& q) const {
        auto qb = query.unchecked<1>();
        if (qb.shape(0) != dim_) throw std::invalid_argument("query dimension mismatch");
        return quantize_row(qb.data(0), q.data(), dim_);
    }

    float score_row(const int8_t* q, float qs, int64_t row) const {
        return float(dot_i8(q, codes_.data() + row * dim_, dim_)) * qs * scales_[size_t(row)];
    }

    int64_t dim_;
    std::vector<int8_t> codes_;
    std::vector<float> scales_;
};

}  // namespace

PYBIND11_MODULE(_int8, m) {
    m.doc() = "int8 quantized vector index (C++)";
    py::class_<Int8Index>(m, "Int8Index")
        .def(py::init<int64_t>(), py::arg("dim"))
        .def_property_readonly("dim", &Int8Index::dim)
        .def_property_readonly("memory_bytes", &Int8Index::memory_bytes)
        .def("__len__", &Int8Index::size)
        .def("add", &Int8Index::add, py::arg("vectors"))
        .def("scores", &Int8Index::scores, py::arg("query"), py::arg("rows"))
        .def("search", &Int8Index::search, py::arg("query"), py::arg("rows"), py::arg("k"));
}
