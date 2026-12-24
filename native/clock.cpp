// First-word screening only. Return every contender on an unresolved tie.
// Further bits are handled by the same arbitrary-precision code as in Python.
#include <cstdint>

using U = std::uint32_t;
using W = std::uint64_t;
using Wide = __uint128_t;
constexpr W B = W(1) << 32;

extern "C" U race_screen(const U* u, const U* p, U n, U* selected) {
    // Pick the positive label with smallest word/mass. All cross products
    // are of two 32-bit numbers. An upper bound from any such label is safe.
    W best = 0, mass = 0;
    for (U i=0; i<n; ++i) {
        if (p[i] && (!mass || u[i]*mass < p[i]*best)) {
            best = u[i];
            mass = p[i];
        }
    }
    if (!mass) return 0;
    const W v = best + 1;
    U count = 0;
    if (v == B) {
        for (U i=0; i<n; ++i) if (p[i]) selected[count++] = i;
        return count;
    }
    const W bound = (B*v + (B-v-1))/(B-v);
    const W safe = ~W(0) / bound;
    for (U i=0; i<n; ++i) {
        if (p[i] && (p[i]>safe || u[i]*mass <= p[i]*bound))
            selected[count++] = i;
    }
    return count;
}

extern "C" U clock_screen(const U* u, const U* p, U n, U total, U steps, U* ids) {
    const W scale = (B/4)*steps;
    if (!scale || !total) return 0;
    const W safe = ~W(0)/scale;
    U count = 0;
    for (U i=0; i<n; ++i) {
        if (p[i] && (p[i]>safe || W(u[i])*total <= scale*p[i]))
            ids[count++] = i;
    }
    return count;
}

// Lower bound for 2^56 log(2^32 / n), 1 <= n <= 2^32. The error
// is strictly below 256. This routine does not call floating-point log.
extern "C" W log_floor56(W n) {
    if (n == 0 || n > B) return ~W(0);
    constexpr W ln2 = 49946518145322873ULL; // floor(2^56 log(2))
    const unsigned k = n == 1 ? 0 : 64 - __builtin_clzll(n-1);
    const W d = W(1)<<k;
    W result = (32-k)*ln2;
    if (n == d) return result;
    const W x = W((Wide(d-n)<<56) / (d+n));
    const W sq = W((Wide(x)*x)>>56);
    W power = x;
    // x <= 1/3. The squared factor is low by <2 units in the last
    // place. Each odd power is low by <4, by induction with contraction
    // at most 1/9. With truncation each term loses <9 units. The tail
    // is <1, and scaling the log(2) term loses <32 further units.
    for (unsigned i=1; i<=39 && power; i+=2) {
        result += (2*power)/i;
        power = W((Wide(power)*sq)>>56);
    }
    return result;
}

// First position whose inclusive cumulative mass exceeds the uniform rank.
extern "C" U grid_quantile(const U* p, U n, W rank) {
    W sum = 0;
    for (U i=0; i<n; ++i) {
        sum += p[i];
        if (sum > rank) return i;
    }
    return n;
}
