// CPU only. Keep row sums in the compiler's long double ABI, even when
// Python's long double has only 53 mantissa bits (e.g. Windows + MinGW).
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __FAST_MATH__
#error "CSR reference requires strict floating point"
#endif
static_assert(LDBL_MANT_DIG > DBL_MANT_DIG, "extended long double required");

// Some Windows runtimes set the calling thread's x87 precision to 53 bits.
// Limit the precision change to this call, including early returns.
struct ScopedPrecision {
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__)) && LDBL_MANT_DIG == 64
    unsigned short saved;
    ScopedPrecision() {
        asm volatile("fnstcw %0" : "=m"(saved));
        const unsigned short extended = saved | 0x0300;
        asm volatile("fldcw %0" : : "m"(extended) : "memory");
    }
    ~ScopedPrecision() {
        asm volatile("fldcw %0" : : "m"(saved) : "memory");
    }
#endif
};

struct Row {
    long double sum, scale;
    int32_t count;
};

struct Result {
    int64_t noise_rows, mismatch_count, nonfinite_count;
    int64_t first_failure_row, max_abs_row, worst_bound_row;
    double max_abs_error, max_bound_ratio;
};

extern "C" int mantissa_bits() {
    ScopedPrecision precision;
    volatile long double one = 1;
    volatile long double step = std::ldexp(1.0L, 1 - LDBL_MANT_DIG);
    volatile long double next = one + step;
    return next - one == step ? LDBL_MANT_DIG : 0;
}
extern "C" int row_bytes() { return sizeof(Row); }

static Row read_row(const char* rows, int i) {
    Row r;
    std::memcpy(&r, rows + sizeof(Row) * i, sizeof r);
    return r;
}

// For inspection only. The checker always reads the original extended values.
extern "C" void inspect_row(const char* rows, int i, double* out) {
    const Row r = read_row(rows, i);
    out[0] = r.sum;
    out[1] = r.scale;
    out[2] = r.count;
}

template<class T>
int compute(int m, const T* a, const int32_t* ci, const int32_t* rp,
            const T* x, char* rows) {
    for (int i = 0; i < m; ++i) {
        Row r{0, 0, rp[i + 1] - rp[i]};
        for (int k = rp[i]; k < rp[i + 1]; ++k) {
            const long double term = static_cast<long double>(a[k])
                                   * static_cast<long double>(x[ci[k]]);
            r.sum += term;
            r.scale += std::abs(term);
        }
        if (!std::isfinite(r.sum) || !std::isfinite(r.scale)) return i;
        std::memcpy(rows + sizeof(Row) * i, &r, sizeof r);
    }
    return -1;
}

extern "C" int reference(int bits, int m, const void* a, const int32_t* ci,
                         const int32_t* rp, const void* x, char* rows) {
    ScopedPrecision precision;
    if (bits == 32)
        return compute(m, static_cast<const float*>(a), ci, rp, static_cast<const float*>(x), rows);
    return compute(m, static_cast<const double*>(a), ci, rp, static_cast<const double*>(x), rows);
}

static void check_impl(int bits, int m, const char* rows, const void* y, Result* out,
                       int output_precision) {
    ScopedPrecision precision;
    const long double u = bits == 32 ? 0x1p-24L : 0x1p-53L;
    long double max_abs = -1, max_ratio = -1;
    *out = {0, 0, 0, -1, -1, -1, 0, 0};
    for (int i = 0; i < m; ++i) {
        const long double value = bits == 32 ? static_cast<const float*>(y)[i]
                                             : static_cast<const double*>(y)[i];
        bool fail = !std::isfinite(value);
        if (fail) {
            ++out->nonfinite_count;
        } else {
            const Row r = read_row(rows, i);
            const long double magnitude = std::abs(r.sum);
            const long double nu = r.count * u;
            if (r.scale > 0 && r.scale / (magnitude < LDBL_MIN ? LDBL_MIN : magnitude) * nu >= 1) {
                ++out->noise_rows;
                continue;
            }
            const long double error = std::abs(value - r.sum);
            if (error > max_abs) {
                max_abs = error;
                out->max_abs_row = i;
                out->max_abs_error = error;
            }
            if (r.scale == 0) {
                fail = value != 0;
            } else {
                const long double rho = error / r.scale;
                long double bound = 4 * nu;
                if (output_precision) {
                    // FP32 accumulation followed by a single narrower store. Add
                    // only half an output ULP, including subnormal and binade edges.
                    int exponent = 0;
                    const long double fraction = std::frexp(std::abs(value), &exponent);
                    if (fraction == 0.5L && magnitude < std::abs(value)) --exponent;
                    const int minimum = output_precision == 11 ? -13 : -125;
                    if (value == 0 || exponent < minimum) exponent = minimum;
                    bound += std::ldexp(1.0L, exponent - output_precision - 1) / r.scale;
                }
                fail = rho > bound;
                const long double ratio = rho / bound;
                if (ratio > max_ratio) {
                    max_ratio = ratio;
                    out->worst_bound_row = i;
                    out->max_bound_ratio = ratio;
                }
            }
        }
        if (fail) {
            if (!out->mismatch_count) out->first_failure_row = i;
            ++out->mismatch_count;
        }
    }
}

extern "C" void check_rows(int bits, int m, const char* rows, const void* y, Result* out) {
    check_impl(bits, m, rows, y, out, 0);
}

extern "C" void check_mixed_rows(int precision, int m, const char* rows, const float* y, Result* out) {
    check_impl(32, m, rows, y, out, precision);
}
