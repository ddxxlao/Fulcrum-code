#pragma once
#include <cstdint>

namespace hero::core::proposal {

inline constexpr int32_t kProposalSamplerErrorToken = -2147483647;
enum class RowKind { MuOffer, PointOffer, NullTail, PlainBonus };
#if defined(__CUDACC__) || defined(__HIPCC__)
#define HERO_PROPOSAL_HD __host__ __device__
#else
#define HERO_PROPOSAL_HD
#endif

HERO_PROPOSAL_HD constexpr RowKind rowkind(int t, int T, int nq) {
    return t == T - 1 ? (nq == T ? RowKind::NullTail : RowKind::PlainBonus)
                      : (t < nq ? RowKind::MuOffer : RowKind::PointOffer);
}
#undef HERO_PROPOSAL_HD

}
