// Exact cumulative stochastic rounding of binary64 weights.
// Each weight is an integer multiple of 2^-1074. For at most 2^24 weights
// bounded by 2, multiplying a cumulative sum by 2^32-1 fits in 18 limbs.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
using Word = std::uint64_t;
using Wide = __uint128_t;
constexpr int limbs = 18;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

inline void add(Word* a, int idx, Word x) {
    if (!x) return;
    Word old = a[idx];
    a[idx] += x;
    if (a[idx] < old) {
        while (++idx < limbs && ++a[idx] == 0) {}
    }
}

inline Word significant(Word bits, unsigned exp) {
    return (bits & ((Word(1) << 52) - 1)) | (Word(exp != 0) << 52);
}

inline void add_product(Word* a, Wide prod, unsigned exp) {
    const unsigned shift = exp ? exp-1 : 0;
    const unsigned j = shift / 64, off = shift % 64;
    const Word lo = Word(prod);
    const Word hi = Word(prod >> 64);
    add(a, j, lo << off);
    if (off) {
        add(a, j+1, (hi << off) | (lo >> (64-off)));
        add(a, j+2, hi >> (64-off));
    } else {
        add(a, j+1, hi);
    }
}

inline Word chunk(const Word* a, unsigned shift) {
    const unsigned j = shift / 64, off = shift % 64;
    if (j >= limbs) return 0;
    Word value = a[j] >> off;
    if (off && j+1 < limbs) value |= a[j+1] << (64-off);
    return value;
}

// Compare a to k times den. Invoked only if leading limbs are ambiguous.
inline bool at_least(const Word* a, Word k, const Word* den) {
    Word carry = 0;
    int sign = 0;
    for (int j=0; j<limbs; ++j) {
        const Wide val = Wide(den[j]) * k + carry;
        carry = Word(val >> 64);
        if (a[j] != Word(val)) sign = a[j] > Word(val) ? 1 : -1;
    }
    return !carry && sign >= 0;
}
}  // namespace

extern "C" int grid_sum(const double* x, std::uint32_t n, Word* den) {
    if (!n || n > (1u << 24)) return 1;
    // Each bin holds up to 2^24 significands of at most 53 bits each.
    Wide bins[1025] = {};
    for (std::uint32_t i=0; i<n; ++i) {
        if (!(x[i] >= 0 && x[i] <= 2.0)) return 2;
        Word bits;
        std::memcpy(&bits, x+i, sizeof(bits));
        const unsigned exp = (bits >> 52) & 2047;
        bins[exp] += significant(bits, exp);
    }
    std::memset(den, 0, limbs*sizeof(Word));
    for (unsigned j=0; j<=1024; ++j) {
        if (bins[j]) add_product(den, bins[j], j);
    }
    return 0;
}

static int grid_full(const double* x, std::uint32_t n, std::uint32_t total,
                          const Word* den, const Word* offset, unsigned shift,
                          std::uint32_t* out) {
    if (!n || n > (1u << 24) || !total || shift >= limbs*64) return 1;
    Word running[limbs];
    std::memcpy(running,offset,sizeof(running));
    const Word d = chunk(den,shift);
    if (!d || (shift && d < (Word(1) << 62))) return 2;
    Word prev=0;
    for (std::uint32_t i=0; i<n; ++i) {
        if (!(x[i] >= 0 && x[i] <= 2.0)) return 3;
        Word bits;
        std::memcpy(&bits, x+i, sizeof(bits));
        const unsigned exp = (bits >> 52) & 2047;
        add_product(running, Wide(significant(bits, exp)) * total, exp);
        const Wide a = (Wide(chunk(running,shift+64)) << 64) | chunk(running,shift);
        // d and a are truncated by the same power of two. The true quotient
        // is between floor(a/(d+1)) and floor(a/d), separated by at most one.
        Word k = Word(a/d);
        if (shift && a-Wide(k)*d < k && !at_least(running,k,den)) --k;
        if (k < prev || k > total) return 4;
        out[i]=std::uint32_t(k-prev);
        prev=k;
    }
    return prev == total ? 0 : 5;
}

// Discard low bits only after multiplying by total. After i+1 weights,
// the scaled cumulative numerator lies in [A,A+i+2), the scaled denominator
// in [d,d+1). At k=floor(A/d) both integer decisions are forced whenever
// A-k*d >= k and (k+1)*d-A >= i+2. Recompute the row otherwise.
extern "C" int grid_emit(const double* x, std::uint32_t n, std::uint32_t total,
                         const Word* den, const Word* offset, unsigned shift,
                         std::uint32_t* out) {
    if (!n || n > (1u << 24) || !total || shift >= limbs*64) return 1;
    const Word d = chunk(den, shift);
    if (d < (Word(1) << 62) || d >= (Word(1) << 63))
        return grid_full(x, n, total, den, offset, shift, out);
    Word k = 0;
    Wide rem = chunk(offset, shift);
    for (std::uint32_t i=0; i<n; ++i) {
        Word bits;
        std::memcpy(&bits, x+i, sizeof(bits));
        const unsigned exp = (bits >> 52) & 2047;
        const int delta = int(exp ? exp-1 : 0) - int(shift);
        if (delta > 10) return 3;  // A summand cannot exceed the denominator.
        if (delta > -85) {
            const Wide amount = Wide(significant(bits, exp)) * total;
            rem += delta >= 0 ? (amount << delta) : (amount >> -delta);
        }
        Word added = 0;
        if (rem >= d) {
            added = rem < 2*d ? 1 : Word(rem/d);
            k += added;
            rem -= Wide(added) * d;
        }
        if (rem < k || d - Word(rem) < i+2)
            return grid_full(x, n, total, den, offset, shift, out);
        out[i] = std::uint32_t(added);
    }
    return k == total ? 0 : 5;
}

// The proposal and head table use a deterministic top-k with k at most
// a few dozen. A scan with a threshold is faster than sorting the vocabulary.
extern "C" int grid_top(const std::uint32_t* x, std::uint32_t n,
                        std::uint32_t k, std::uint32_t* ids) {
    if (!k || k > n || k > 256) return 1;
    for (std::uint32_t i=0; i<n; ++i) {
        if (i >= k && x[i] <= x[ids[k-1]]) continue;
        std::uint32_t j = i < k ? i : k-1;
        while (j && x[i] > x[ids[j-1]]) {
            ids[j] = ids[j-1];
            --j;
        }
        ids[j] = i;
    }
    return 0;
}
