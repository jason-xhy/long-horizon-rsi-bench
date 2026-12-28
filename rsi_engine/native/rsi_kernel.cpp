// C++17 Native Kernel for Long-Horizon RSI Bench
// Implements:
//   U1: AV-PSG (Anytime-Valid Paired Sequential Gating + Sequential-EDFL drift resets)
//   U2: CDG-IShap (CSR Causal Dependency Graph + uint64_t Bitset Shapley Attribution)
//   U3: ADP-PR (Bounded QD Pareto Non-Dominated Sorting & Crowding Distance)
//
// Zero external dependencies; compiled with -O3 -std=c++17 -shared.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define RSI_EXPORT extern "C" __declspec(dllexport)
#else
#define RSI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline int popcount_words(const uint64_t* words, int n_words) {
    int total = 0;
    for (int w = 0; w < n_words; ++w) {
#if defined(__GNUC__) || defined(__clang__)
        total += __builtin_popcountll(words[w]);
#else
        uint64_t x = words[w];
        while (x) {
            x &= (x - 1);
            ++total;
        }
#endif
    }
    return total;
}

inline uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

}  // namespace

// ============================================================================
// U1: AV-PSG (Anytime-Valid Paired Sequential Gating)
// ============================================================================
// Evaluates paired binary outcomes y[i] (candidate) and z[i] (reused parent)
// along permutation perm[0..n-1] (if perm == nullptr, sequential 0..n-1).
//
// Returns decision:
//   1  = ACCEPT (deterministic L >= target_diff OR martingale rejects H0: diff <= target_diff)
//  -1  = NONE_BETTER / REJECT (deterministic U < target_diff OR martingale rejects H1: diff >= target_diff)
//   0  = UNDECIDED (fail-closed; retain parent)
//
// out_cells_eval: number of paired tasks inspected before stopping.
// out_det_lower, out_det_upper: exact deterministic bounds on D = sum(y - z).
RSI_EXPORT int rsi_avpsg_evaluate_paired(
    const uint8_t* y_cand,
    const uint8_t* z_parent,
    const int32_t* perm,
    int32_t n_tasks,
    int32_t target_diff,
    int32_t max_budget,
    double alpha,
    int32_t drift_reset_idx,
    int32_t* out_cells_eval,
    int32_t* out_det_lower,
    int32_t* out_det_upper
) {
    if (n_tasks <= 0) {
        if (out_cells_eval) *out_cells_eval = 0;
        if (out_det_lower) *out_det_lower = 0;
        if (out_det_upper) *out_det_upper = 0;
        return 0;
    }

    const int32_t budget = (max_budget > 0 && max_budget < n_tasks) ? max_budget : n_tasks;
    // Sequential-EDFL Theorem 3.3 convergent error budget: delta_j = 6*alpha / (pi^2 * j^2)
    const double j = static_cast<double>(drift_reset_idx >= 1 ? drift_reset_idx : 1);
    const double pi_sq = 9.869604401089358;
    const double alpha_j = (alpha > 0.0 && alpha < 1.0) ? (6.0 * alpha / (pi_sq * j * j)) : 0.01;
    const double thresh = 1.0 / alpha_j;

    const double mu0 = static_cast<double>(target_diff) / static_cast<double>(n_tasks);
    double wealth_pos = 1.0;  // tests H0: E[d] <= mu0 (ACCEPT if >= thresh)
    double wealth_neg = 1.0;  // tests H0': E[d] >= mu0 (REJECT if >= thresh)
    double sum_d = 0.0;
    int32_t r_obs = 0;

    for (int32_t h = 1; h <= budget; ++h) {
        const int32_t idx = perm ? perm[h - 1] : (h - 1);
        const int32_t d = static_cast<int32_t>(y_cand[idx]) - static_cast<int32_t>(z_parent[idx]);
        r_obs += d;

        const int32_t rem = n_tasks - h;
        const int32_t det_l = r_obs - rem;
        const int32_t det_u = r_obs + rem;

        // 1. Exact deterministic stopping (zero error probability)
        if (det_l >= target_diff) {
            if (out_cells_eval) *out_cells_eval = h;
            if (out_det_lower) *out_det_lower = det_l;
            if (out_det_upper) *out_det_upper = det_u;
            return 1;
        }
        if (det_u < target_diff) {
            if (out_cells_eval) *out_cells_eval = h;
            if (out_det_lower) *out_det_lower = det_l;
            if (out_det_upper) *out_det_upper = det_u;
            return -1;
        }

        // 2. Without-replacement betting martingale (predictable lambda from prior steps)
        // d in {-1, 0, +1}; rescale to [0, 1] via x = (d + 1) / 2, mu_x = (mu0 + 1) / 2.
        const double x = 0.5 * (static_cast<double>(d) + 1.0);
        const double mu_x = std::clamp(0.5 * (mu0 + 1.0), 0.01, 0.99);
        const double prev_mean_x = (h > 1) ? (0.5 * (sum_d / static_cast<double>(h - 1) + 1.0)) : mu_x;

        // Predictable betting fraction bounded so wealth stays strictly non-negative
        double lam_pos = std::clamp((prev_mean_x - mu_x) / std::max(0.05, mu_x * (1.0 - mu_x)), -0.45, 0.45);
        if (lam_pos < 0.0) lam_pos = 0.0;
        double lam_neg = std::clamp((mu_x - prev_mean_x) / std::max(0.05, mu_x * (1.0 - mu_x)), -0.45, 0.45);
        if (lam_neg < 0.0) lam_neg = 0.0;

        wealth_pos *= std::max(1e-12, 1.0 + lam_pos * (x - mu_x));
        wealth_neg *= std::max(1e-12, 1.0 + lam_neg * (mu_x - x));
        sum_d += static_cast<double>(d);

        // Require at least min(8, n_tasks) observations before martingale-only early stop
        if (h >= std::min<int32_t>(8, n_tasks)) {
            if (wealth_pos >= thresh) {
                if (out_cells_eval) *out_cells_eval = h;
                if (out_det_lower) *out_det_lower = det_l;
                if (out_det_upper) *out_det_upper = det_u;
                return 1;
            }
            if (wealth_neg >= thresh) {
                if (out_cells_eval) *out_cells_eval = h;
                if (out_det_lower) *out_det_lower = det_l;
                if (out_det_upper) *out_det_upper = det_u;
                return -1;
            }
        }
    }

    if (out_cells_eval) *out_cells_eval = budget;
    if (out_det_lower) *out_det_lower = r_obs - (n_tasks - budget);
    if (out_det_upper) *out_det_upper = r_obs + (n_tasks - budget);
    return 0;
}

// ============================================================================
// U2: CDG-IShap (CSR Dependency Cone + Bitset Exact/MC Shapley Attribution)
// ============================================================================
// Given CSR graph (row_ptr[0..n_rules], col_idx) mapping each rule -> task indices,
// and active_rule_mask (bit i = 1 if rule i modified), marks out_task_mask[t] = 1
// for every task in the causal cone of modified rules.
RSI_EXPORT int32_t rsi_cdg_affected_tasks(
    const int32_t* row_ptr,
    const int32_t* col_idx,
    int32_t n_rules,
    const uint8_t* modified_rules,
    uint8_t* out_task_mask,
    int32_t n_tasks
) {
    if (!out_task_mask || n_tasks <= 0) return 0;
    std::memset(out_task_mask, 0, static_cast<size_t>(n_tasks));
    int32_t count = 0;
    for (int32_t r = 0; r < n_rules; ++r) {
        if (!modified_rules[r]) continue;
        const int32_t start = row_ptr[r];
        const int32_t end = row_ptr[r + 1];
        for (int32_t e = start; e < end; ++e) {
            const int32_t t = col_idx[e];
            if (t >= 0 && t < n_tasks && !out_task_mask[t]) {
                out_task_mask[t] = 1;
                ++count;
            }
        }
    }
    return count;
}

// Exact Shapley values over bit-packed rule coverage masks (for n_rules <= 20).
// rule_masks: [n_rules * n_words] uint64_t array where bit t is 1 if rule solves task t.
// base_mask: [n_words] uint64_t array of tasks solved with 0 rules (anchors).
// out_phi: [n_rules] double array of exact Shapley values (normalized by n_tasks).
RSI_EXPORT void rsi_shapley_bitset_exact(
    const uint64_t* rule_masks,
    const uint64_t* base_mask,
    int32_t n_rules,
    int32_t n_words,
    int32_t n_tasks,
    double* out_phi
) {
    if (n_rules <= 0 || n_tasks <= 0 || n_words <= 0 || !out_phi) return;
    std::memset(out_phi, 0, sizeof(double) * static_cast<size_t>(n_rules));
    if (n_rules > 20) return;

    const uint32_t total_subsets = 1u << static_cast<uint32_t>(n_rules);
    std::vector<int32_t> subset_val(total_subsets, 0);
    std::vector<uint64_t> scratch(static_cast<size_t>(n_words), 0ULL);

    for (uint32_t mask = 0; mask < total_subsets; ++mask) {
        std::memcpy(scratch.data(), base_mask, sizeof(uint64_t) * static_cast<size_t>(n_words));
        for (int32_t i = 0; i < n_rules; ++i) {
            if (mask & (1u << static_cast<uint32_t>(i))) {
                const uint64_t* rm = rule_masks + static_cast<size_t>(i) * static_cast<size_t>(n_words);
                for (int32_t w = 0; w < n_words; ++w) {
                    scratch[w] |= rm[w];
                }
            }
        }
        subset_val[mask] = popcount_words(scratch.data(), n_words);
    }

    // Precompute factorials up to n_rules
    std::vector<double> fact(static_cast<size_t>(n_rules + 1), 1.0);
    for (int32_t i = 2; i <= n_rules; ++i) {
        fact[i] = fact[i - 1] * static_cast<double>(i);
    }
    const double n_fact = fact[n_rules];
    const double inv_tasks = 1.0 / static_cast<double>(n_tasks);

    for (int32_t i = 0; i < n_rules; ++i) {
        const uint32_t bit_i = 1u << static_cast<uint32_t>(i);
        double phi_i = 0.0;
        for (uint32_t mask = 0; mask < total_subsets; ++mask) {
            if (mask & bit_i) continue;
            const int32_t k = __builtin_popcount(mask);
            const double w = (fact[k] * fact[n_rules - k - 1]) / n_fact;
            const int32_t diff = subset_val[mask | bit_i] - subset_val[mask];
            phi_i += w * static_cast<double>(diff) * inv_tasks;
        }
        out_phi[i] = phi_i;
    }
}

// Monte Carlo permutation Shapley over bit-packed rule coverage masks (any n_rules).
RSI_EXPORT void rsi_shapley_bitset_mc(
    const uint64_t* rule_masks,
    const uint64_t* base_mask,
    int32_t n_rules,
    int32_t n_words,
    int32_t n_tasks,
    int32_t n_samples,
    uint64_t seed,
    double* out_phi
) {
    if (n_rules <= 0 || n_tasks <= 0 || n_words <= 0 || n_samples <= 0 || !out_phi) return;
    std::memset(out_phi, 0, sizeof(double) * static_cast<size_t>(n_rules));

    std::vector<int32_t> perm(static_cast<size_t>(n_rules));
    for (int32_t i = 0; i < n_rules; ++i) perm[i] = i;

    std::vector<uint64_t> cur_mask(static_cast<size_t>(n_words));
    uint64_t rng = seed ? seed : 42ULL;
    const double inv_tasks = 1.0 / static_cast<double>(n_tasks);

    for (int32_t s = 0; s < n_samples; ++s) {
        // Fisher-Yates shuffle
        for (int32_t i = n_rules - 1; i > 0; --i) {
            const uint64_t r = xorshift64(rng);
            const int32_t j = static_cast<int32_t>(r % static_cast<uint64_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }

        std::memcpy(cur_mask.data(), base_mask, sizeof(uint64_t) * static_cast<size_t>(n_words));
        int32_t prev_cnt = popcount_words(cur_mask.data(), n_words);

        for (int32_t idx = 0; idx < n_rules; ++idx) {
            const int32_t r_id = perm[idx];
            const uint64_t* rm = rule_masks + static_cast<size_t>(r_id) * static_cast<size_t>(n_words);
            for (int32_t w = 0; w < n_words; ++w) {
                cur_mask[w] |= rm[w];
            }
            const int32_t new_cnt = popcount_words(cur_mask.data(), n_words);
            out_phi[r_id] += static_cast<double>(new_cnt - prev_cnt) * inv_tasks;
            prev_cnt = new_cnt;
        }
    }

    const double inv_samples = 1.0 / static_cast<double>(n_samples);
    for (int32_t i = 0; i < n_rules; ++i) {
        out_phi[i] *= inv_samples;
    }
}

// ============================================================================
// U3: ADP-PR (Pareto Frontier + Crowding Distance)
// ============================================================================
// Given M points (pass_at_1[i] maximize, compute_cost[i] minimize),
// writes out_is_pareto[i] in {0, 1} and out_crowding[i] >= 0.
RSI_EXPORT void rsi_pareto_frontier_2d(
    const double* pass_at_1,
    const double* compute_cost,
    int32_t m_points,
    uint8_t* out_is_pareto,
    double* out_crowding
) {
    if (m_points <= 0 || !out_is_pareto) return;
    std::vector<int32_t> front;
    front.reserve(static_cast<size_t>(m_points));

    for (int32_t i = 0; i < m_points; ++i) {
        bool dominated = false;
        for (int32_t j = 0; j < m_points; ++j) {
            if (i == j) continue;
            const bool ge_pass = pass_at_1[j] >= pass_at_1[i];
            const bool le_cost = compute_cost[j] <= compute_cost[i];
            const bool strictly_better = (pass_at_1[j] > pass_at_1[i]) || (compute_cost[j] < compute_cost[i]);
            if (ge_pass && le_cost && strictly_better) {
                dominated = true;
                break;
            }
        }
        out_is_pareto[i] = dominated ? 0 : 1;
        if (!dominated) front.push_back(i);
        if (out_crowding) out_crowding[i] = 0.0;
    }

    if (!out_crowding || front.size() <= 2) {
        if (out_crowding) {
            for (int32_t idx : front) out_crowding[idx] = 1e9;
        }
        return;
    }

    // Crowding distance along pass_at_1 and compute_cost
    std::sort(front.begin(), front.end(), [&](int32_t a, int32_t b) {
        return pass_at_1[a] < pass_at_1[b];
    });
    const double pass_range = std::max(1e-12, pass_at_1[front.back()] - pass_at_1[front.front()]);
    out_crowding[front.front()] = 1e9;
    out_crowding[front.back()] = 1e9;
    for (size_t k = 1; k + 1 < front.size(); ++k) {
        out_crowding[front[k]] += (pass_at_1[front[k + 1]] - pass_at_1[front[k - 1]]) / pass_range;
    }

    std::sort(front.begin(), front.end(), [&](int32_t a, int32_t b) {
        return compute_cost[a] < compute_cost[b];
    });
    const double cost_range = std::max(1e-12, compute_cost[front.back()] - compute_cost[front.front()]);
    out_crowding[front.front()] = 1e9;
    out_crowding[front.back()] = 1e9;
    for (size_t k = 1; k + 1 < front.size(); ++k) {
        if (out_crowding[front[k]] < 1e8) {
            out_crowding[front[k]] += (compute_cost[front[k + 1]] - compute_cost[front[k - 1]]) / cost_range;
        }
    }
}
