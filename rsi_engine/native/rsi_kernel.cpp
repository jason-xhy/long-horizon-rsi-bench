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
#include <string_view>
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

// ============================================================================
// U4a: Lexicographic Cost-Normalized Anytime-Valid Paired Sequential Gate
// ============================================================================
// Combines Berger's (1982) Intersection-Union Test (IUT) with finite-population
// without-replacement (WoR) variance-adaptive betting supermartingales and
// exact deterministic WoR collapse bounds across T rounds (Basel spending
// delta_j = 6*alpha / (pi^2 * j^2), split delta_jA + delta_jB <= delta_j).
//
// Decision codes:
//   1 = ACCEPT_PASS (strict accuracy lift with zero forgetting across all N)
//   2 = ACCEPT_COST (zero forgetting across all N + significant cost reduction < -tau_cost)
//   0 = REJECT / UNDECIDED (fail-closed)
//  -1 = REJECT_REGRESSION (any task y_i < z_i triggers immediate forgetting veto)
//
// Stop reasons:
//   0 = NONE (exhausted N without acceptance)
//   1 = DET_WOR (exact finite-population without-replacement collapse, alpha=0)
//   2 = MARTINGALE (Ville supermartingale crossed 1 / delta_{j,path})
//   3 = FORGETTING_VETO (pathwise y_i < z_i regression observed)

struct RsiLexResult {
    int32_t decision;
    int32_t stop_index;
    int32_t stop_reason;
    int32_t pad0;
    double  log_wealth_pass;
    double  log_wealth_cost;
    double  mean_cost_delta;
};

RSI_EXPORT int32_t rsi_avpsg_evaluate_lexicographic(
    int32_t n_tasks,
    const int32_t* pass_diff,
    const double* cost_diff,
    const int32_t* perm,
    double tau_cost,
    double alpha,
    int32_t round_idx,
    double lam_max,
    RsiLexResult* out
) {
    RsiLexResult res{0, 0, 0, 0, 0.0, 0.0, 0.0};
    if (n_tasks <= 0 || !pass_diff || !cost_diff) {
        if (out) *out = res;
        return 0;
    }

    const double j = static_cast<double>(round_idx >= 1 ? round_idx : 1);
    const double pi_sq = 9.869604401089358;
    const double eff_alpha = (alpha > 0.0 && alpha < 1.0) ? alpha : 0.05;
    const double delta_j = 6.0 * eff_alpha / (pi_sq * j * j);
    // Union-intersection split across Path A (accuracy) and Path B (efficiency):
    const double delta_jA = 0.5 * delta_j;
    const double delta_jB = 0.5 * delta_j;
    const double log_thresh_A = std::log(1.0 / std::max(1e-300, delta_jA));
    const double log_thresh_B = std::log(1.0 / std::max(1e-300, delta_jB));

    const double tau = std::clamp(tau_cost, 0.0, 0.99);
    const double mu0_cost = 0.5 * (1.0 + tau);  // X_i = (1 - d_i^c)/2 in [0, 1]; H0: mean(X) <= mu0_cost
    const double cap_lam = std::clamp(lam_max, 0.05, 0.90);
    const double n_d = static_cast<double>(n_tasks);

    // Helper verifying zero-forgetting across remaining unobserved tasks [start_h..n_tasks-1]
    auto verify_remaining_no_forgetting = [&](int32_t start_h, int32_t& bad_step) -> bool {
        for (int32_t k = start_h; k < n_tasks; ++k) {
            const int32_t idx_k = perm ? perm[k] : k;
            if (pass_diff[idx_k] < 0) {
                bad_step = k + 1;
                return false;
            }
        }
        return true;
    };

    double sum_x_cost = 0.0;
    double sum_sq_x_cost = 0.0;
    double sum_cost_raw = 0.0;
    double log_k_pass = 0.0;
    double log_k_cost = 0.0;
    double sum_y_pass = 0.0;
    int32_t sum_pass = 0;
    bool cost_rejected_det = false;

    for (int32_t h = 1; h <= n_tasks; ++h) {
        const int32_t idx = perm ? perm[h - 1] : (h - 1);
        const int32_t dp = pass_diff[idx];
        const double dc = std::clamp(cost_diff[idx], -1.0, 1.0);
        sum_cost_raw += dc;

        // Hard pathwise zero-forgetting constraint (spends 0 alpha under IUT)
        if (dp < 0) {
            res.decision = -1;
            res.stop_index = h;
            res.stop_reason = 3;
            res.log_wealth_pass = log_k_pass;
            res.log_wealth_cost = log_k_cost;
            res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
            if (out) *out = res;
            return -1;
        }

        sum_pass += dp;
        const int32_t rem_before = n_tasks - h + 1;
        const int32_t rem_after = n_tasks - h;

        // Path A: WoR accuracy supermartingale on Y_h = (dp + 1)/2 in [0, 1], H0: mean(Y) <= 0.5
        const double y_pass = 0.5 * (static_cast<double>(dp) + 1.0);
        const double tilde_mu_pass = (0.5 * n_d - sum_y_pass) / static_cast<double>(rem_before);
        if (h > 1 && tilde_mu_pass > 1e-9 && tilde_mu_pass < 1.0) {
            const double hat_mu_p = (sum_y_pass + 0.5) / static_cast<double>(h);
            if (hat_mu_p > tilde_mu_pass) {
                const double diff_p = hat_mu_p - tilde_mu_pass;
                double lam_p = diff_p / (0.0625 + diff_p * diff_p);
                lam_p = std::min({cap_lam, 0.75 / tilde_mu_pass, lam_p});
                log_k_pass += std::log(std::max(1e-12, 1.0 + lam_p * (y_pass - tilde_mu_pass)));
            }
        }
        sum_y_pass += y_pass;

        // Under deterministic zero-forgetting (all dp_k >= 0), sum_pass >= 1 guarantees total sum(dp) >= 1 > 0
        // once remaining tasks are confirmed non-regressing!
        if (sum_pass >= 1) {
            int32_t bad_step = 0;
            if (!verify_remaining_no_forgetting(h, bad_step)) {
                res.decision = -1;
                res.stop_index = bad_step;
                res.stop_reason = 3;
                res.log_wealth_pass = log_k_pass;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return -1;
            }
            res.decision = 1;
            res.stop_index = h;
            res.stop_reason = (log_k_pass >= log_thresh_A) ? 2 : 1;
            res.log_wealth_pass = log_k_pass;
            res.log_wealth_cost = log_k_cost;
            res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
            if (out) *out = res;
            return 1;
        }

        // Path B: Finite-population WoR cost supermartingale on X_h = (1 - dc)/2 in [0, 1]
        if (!cost_rejected_det) {
            const double x_cost = 0.5 * (1.0 - dc);
            const double tilde_mu_cost = (n_d * mu0_cost - sum_x_cost) / static_cast<double>(rem_before);

            double lam_c = 0.0;
            if (h >= 2 && tilde_mu_cost > 1e-9 && tilde_mu_cost < 1.0) {
                const double hm1 = static_cast<double>(h - 1);
                const double raw_mean = sum_x_cost / hm1;
                const double raw_var = std::max(0.0, (sum_sq_x_cost / hm1) - raw_mean * raw_mean);
                const double hat_mu_c = (sum_x_cost + mu0_cost) / static_cast<double>(h);
                const double hat_var_c = (raw_var * hm1 + 0.04) / static_cast<double>(h);
                if (hat_mu_c > tilde_mu_cost) {
                    const double diff_c = hat_mu_c - tilde_mu_cost;
                    const double kelly_eb = diff_c / (hat_var_c + diff_c * diff_c);
                    lam_c = std::min({cap_lam, 0.75 / tilde_mu_cost, kelly_eb});
                }
            }
            if (tilde_mu_cost > 0.0) {
                log_k_cost += std::log(std::max(1e-12, 1.0 + lam_c * (x_cost - tilde_mu_cost)));
            }
            sum_x_cost += x_cost;
            sum_sq_x_cost += x_cost * x_cost;

            // 1. Exact deterministic WoR collapse for H1_cost: even if all rem_after tasks have X=0 (dc=+1),
            //    sum_x_cost > N * mu0_cost <=> population mean(dc) < -tau_cost with alpha = 0!
            if (sum_x_cost > n_d * mu0_cost + 1e-12) {
                int32_t bad_step = 0;
                if (!verify_remaining_no_forgetting(h, bad_step)) {
                    res.decision = -1;
                    res.stop_index = bad_step;
                    res.stop_reason = 3;
                    res.log_wealth_pass = log_k_pass;
                    res.log_wealth_cost = log_k_cost;
                    res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                    if (out) *out = res;
                    return -1;
                }
                res.decision = 2;
                res.stop_index = h;
                res.stop_reason = 1;
                res.log_wealth_pass = log_k_pass;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return 2;
            }

            // 2. Anytime-valid Ville threshold crossing (require >= 4 samples for variance warmup)
            if (h >= std::min<int32_t>(4, n_tasks) && log_k_cost >= log_thresh_B) {
                int32_t bad_step = 0;
                if (!verify_remaining_no_forgetting(h, bad_step)) {
                    res.decision = -1;
                    res.stop_index = bad_step;
                    res.stop_reason = 3;
                    res.log_wealth_pass = log_k_pass;
                    res.log_wealth_cost = log_k_cost;
                    res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                    if (out) *out = res;
                    return -1;
                }
                res.decision = 2;
                res.stop_index = h;
                res.stop_reason = 2;
                res.log_wealth_pass = log_k_pass;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return 2;
            }

            // 3. Deterministic WoR impossibility collapse: even if all rem_after tasks have X=1 (dc=-1),
            //    sum_x_cost + rem_after <= N * mu0_cost => H1_cost impossible.
            if (sum_x_cost + static_cast<double>(rem_after) <= n_d * mu0_cost + 1e-12) {
                cost_rejected_det = true;
            }
        }
    }

    res.decision = 0;
    res.stop_index = n_tasks;
    res.stop_reason = cost_rejected_det ? 1 : 0;
    res.log_wealth_pass = log_k_pass;
    res.log_wealth_cost = log_k_cost;
    res.mean_cost_delta = sum_cost_raw / n_d;
    if (out) *out = res;
    return 0;
}

// Fast C++17 Monte-Carlo Family-Wise Error Rate (FWER) auditor across `n_trajectories`
// of `n_rounds` each on a heterogeneous boundary-null cost population (mean(d^c) == -tau_cost,
// pass_diff == 0). Returns number of trajectories with >= 1 false positive acceptance.
RSI_EXPORT int32_t rsi_avpsg_lex_fwer_audit(
    int32_t n_tasks,
    int32_t n_rounds,
    int32_t n_trajectories,
    double tau_cost,
    double alpha,
    double lam_max,
    uint64_t seed
) {
    if (n_tasks <= 1 || n_rounds <= 0 || n_trajectories <= 0) return 0;
    std::vector<int32_t> pass_zeros(static_cast<size_t>(n_tasks), 0);
    // Heterogeneous boundary-null population: half tasks at (-tau - 0.35), half at (-tau + 0.35)
    // so exact finite-population mean is -tau_cost while task-level variance is high!
    std::vector<double> null_costs(static_cast<size_t>(n_tasks), -tau_cost);
    const int32_t half = n_tasks / 2;
    const double spread = std::min(0.40, 1.0 - std::abs(tau_cost));
    for (int32_t i = 0; i < half; ++i) {
        null_costs[static_cast<size_t>(i)] = -tau_cost - spread;
        null_costs[static_cast<size_t>(i + half)] = -tau_cost + spread;
    }

    std::vector<int32_t> perm(static_cast<size_t>(n_tasks));
    for (int32_t i = 0; i < n_tasks; ++i) perm[static_cast<size_t>(i)] = i;

    uint64_t rng = seed ? seed : 2027ULL;
    int32_t false_pos_trajectories = 0;

    for (int32_t tr = 0; tr < n_trajectories; ++tr) {
        bool any_fp = false;
        for (int32_t rnd = 1; rnd <= n_rounds; ++rnd) {
            for (int32_t i = n_tasks - 1; i > 0; --i) {
                const int32_t j = static_cast<int32_t>(xorshift64(rng) % static_cast<uint64_t>(i + 1));
                std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
            }
            RsiLexResult out{};
            int32_t dec = rsi_avpsg_evaluate_lexicographic(
                n_tasks,
                pass_zeros.data(),
                null_costs.data(),
                perm.data(),
                tau_cost,
                alpha,
                rnd,
                lam_max,
                &out
            );
            if (dec == 1 || dec == 2) {
                any_fp = true;
                break;
            }
        }
        if (any_fp) ++false_pos_trajectories;
    }
    return false_pos_trajectories;
}

// ============================================================================
// U4b: Myers O((N+M)D) Shortest-Edit-Script Distance over 32-bit Token IDs
// ============================================================================
RSI_EXPORT int32_t rsi_myers_edit_distance(
    const int32_t* a_tokens,
    int32_t n_a,
    const int32_t* b_tokens,
    int32_t n_b,
    int32_t max_d
) {
    if (n_a < 0 || n_b < 0) return -1;
    // Strip common prefix and suffix in O(N)
    int32_t start = 0;
    while (start < n_a && start < n_b && a_tokens[start] == b_tokens[start]) {
        ++start;
    }
    int32_t end_a = n_a;
    int32_t end_b = n_b;
    while (end_a > start && end_b > start && a_tokens[end_a - 1] == b_tokens[end_b - 1]) {
        --end_a;
        --end_b;
    }
    const int32_t N = end_a - start;
    const int32_t M = end_b - start;
    if (N == 0) return M;
    if (M == 0) return N;

    const int32_t* A = a_tokens + start;
    const int32_t* B = b_tokens + start;
    const int32_t limit = (max_d > 0 && max_d < N + M) ? max_d : (N + M);
    const int32_t offset = limit + 1;
    std::vector<int32_t> V(static_cast<size_t>(2 * offset + 1), 0);

    for (int32_t d = 0; d <= limit; ++d) {
        for (int32_t k = -d; k <= d; k += 2) {
            int32_t x = 0;
            if (k == -d || (k != d && V[static_cast<size_t>(k - 1 + offset)] < V[static_cast<size_t>(k + 1 + offset)])) {
                x = V[static_cast<size_t>(k + 1 + offset)];
            } else {
                x = V[static_cast<size_t>(k - 1 + offset)] + 1;
            }
            int32_t y = x - k;
            while (x < N && y < M && A[x] == B[y]) {
                ++x;
                ++y;
            }
            V[static_cast<size_t>(k + offset)] = x;
            if (x >= N && y >= M) {
                return d;
            }
        }
    }
    return limit + 1;
}

// Zero-copy C++17 Myers O((N+M)D) over NUL-delimited (or newline-delimited) UTF-8 buffer
// using contiguous `std::string_view` slices (zero per-token heap allocation, zero hash collisions).
RSI_EXPORT int32_t rsi_myers_ses_delimited_utf8(
    const char* a_buf,
    int32_t a_bytes,
    const char* b_buf,
    int32_t b_bytes,
    char delim,
    int32_t max_d
) {
    if (a_bytes < 0 || b_bytes < 0) return -1;

    auto split_views = [](const char* buf, int32_t n_bytes, char d_ch) {
        std::vector<std::string_view> out;
        if (!buf || n_bytes <= 0) return out;
        out.reserve(static_cast<size_t>(n_bytes / 16 + 8));
        int32_t seg_start = 0;
        for (int32_t i = 0; i < n_bytes; ++i) {
            if (buf[i] == d_ch) {
                out.emplace_back(buf + seg_start, static_cast<size_t>(i - seg_start));
                seg_start = i + 1;
            }
        }
        out.emplace_back(buf + seg_start, static_cast<size_t>(n_bytes - seg_start));
        return out;
    };

    const std::vector<std::string_view> va = split_views(a_buf, a_bytes, delim);
    const std::vector<std::string_view> vb = split_views(b_buf, b_bytes, delim);
    const int32_t n_a = static_cast<int32_t>(va.size());
    const int32_t n_b = static_cast<int32_t>(vb.size());

    int32_t start = 0;
    while (start < n_a && start < n_b && va[static_cast<size_t>(start)] == vb[static_cast<size_t>(start)]) {
        ++start;
    }
    int32_t end_a = n_a;
    int32_t end_b = n_b;
    while (end_a > start && end_b > start &&
           va[static_cast<size_t>(end_a - 1)] == vb[static_cast<size_t>(end_b - 1)]) {
        --end_a;
        --end_b;
    }
    const int32_t N = end_a - start;
    const int32_t M = end_b - start;
    if (N == 0) return M;
    if (M == 0) return N;

    const std::string_view* A = va.data() + start;
    const std::string_view* B = vb.data() + start;
    const int32_t limit = (max_d > 0 && max_d < N + M) ? max_d : (N + M);
    const int32_t offset = limit + 1;
    std::vector<int32_t> V(static_cast<size_t>(2 * offset + 1), 0);

    for (int32_t d = 0; d <= limit; ++d) {
        for (int32_t k = -d; k <= d; k += 2) {
            int32_t x = 0;
            if (k == -d || (k != d && V[static_cast<size_t>(k - 1 + offset)] < V[static_cast<size_t>(k + 1 + offset)])) {
                x = V[static_cast<size_t>(k + 1 + offset)];
            } else {
                x = V[static_cast<size_t>(k - 1 + offset)] + 1;
            }
            int32_t y = x - k;
            while (x < N && y < M && A[x] == B[y]) {
                ++x;
                ++y;
            }
            V[static_cast<size_t>(k + offset)] = x;
            if (x >= N && y >= M) {
                return d;
            }
        }
    }
    return limit + 1;
}

// ============================================================================
// U5a: Strong-FWER Wealth Schedules + Bretz Monotone Graphical Recycling
// ============================================================================
// Schedule modes:
//   0 = BASEL:          gamma_j = 6 / (pi^2 * j^2)
//   1 = HYBRID_HORIZON: gamma_j = (1 - eta) / T for 1 <= j <= T,
//                       else eta * 6 / (pi^2 * (j - T)^2)
//   2 = SHIFT_BASEL:    gamma_j = (j + c)^(-2) / Z_c, where c = max(0, int(param))
//                       and Z_c = pi^2 / 6 - sum_{m=1}^c m^(-2)
//
// Online Bretz (2009) monotone graphical forward-recycling:
//   When prior round r in {1..j-1} rejected H_{0,r} (rejected_prev[r-1] != 0),
//   its weight w_r is redistributed proportionally across {r+1, r+2, ...}:
//     M_r = M_{r-1} * S_tail(r-1) / S_tail(r)
//   Wait-free O(j) exact recurrence satisfying:
//     (i)  Conservation: sum_{i in I*} w_i(N \ I*) <= 1 for every true-null set I*
//     (ii) Monotonicity: R_1 <= R_2 => w_j(R_1) <= w_j(R_2)
//   Therefore P(exists i in I* : reject H_i) <= alpha under arbitrary dependence.

namespace {

constexpr double kPiSq = 9.869604401089358;

inline double base_spending_gamma(
    int32_t j,
    int32_t schedule_mode,
    int32_t horizon_T,
    double param
) {
    if (j < 1) j = 1;
    if (schedule_mode == 1) {
        const int32_t T = (horizon_T >= 1) ? horizon_T : 200;
        const double eta = std::clamp(param, 1e-6, 0.999999);
        if (j <= T) {
            return (1.0 - eta) / static_cast<double>(T);
        }
        const double dj = static_cast<double>(j - T);
        return eta * (6.0 / (kPiSq * dj * dj));
    }
    if (schedule_mode == 2) {
        const int32_t c = std::max<int32_t>(0, static_cast<int32_t>( std::llround(param) ));
        double partial = 0.0;
        for (int32_t m = 1; m <= c; ++m) {
            const double md = static_cast<double>(m);
            partial += 1.0 / (md * md);
        }
        const double z_c = std::max(1e-15, (kPiSq / 6.0) - partial);
        const double jc = static_cast<double>(j + c);
        return 1.0 / (z_c * jc * jc);
    }
    // Default mode 0: Basel
    const double jd = static_cast<double>(j);
    return 6.0 / (kPiSq * jd * jd);
}

inline uint64_t splitmix64_next(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

RSI_EXPORT double rsi_avpsg_alpha_schedule(
    int32_t round_idx,
    double alpha,
    int32_t schedule_mode,
    int32_t horizon_T,
    double param,
    const uint8_t* rejected_prev,
    int32_t n_prev
) {
    const int32_t j = (round_idx >= 1) ? round_idx : 1;
    const double eff_alpha = (alpha > 0.0 && alpha <= 1.0) ? alpha : 0.05;
    const double gamma_j = base_spending_gamma(j, schedule_mode, horizon_T, param);

    if (!rejected_prev || n_prev <= 0 || j == 1) {
        return std::min(eff_alpha, eff_alpha * gamma_j);
    }

    const int32_t upto = std::min<int32_t>(j - 1, n_prev);
    double mult = 1.0;
    double cum_gamma = 0.0;
    for (int32_t r = 1; r <= upto; ++r) {
        const double g_r = base_spending_gamma(r, schedule_mode, horizon_T, param);
        const double tail_before = std::max(1e-15, 1.0 - cum_gamma);
        cum_gamma += g_r;
        const double tail_after = std::max(1e-15, 1.0 - cum_gamma);
        if (rejected_prev[r - 1] != 0) {
            mult *= (tail_before / tail_after);
        }
    }
    // Note: mult * gamma_j <= mult * tail_after <= 1.0 by potential conservation
    const double w_j = std::min(1.0, mult * gamma_j);
    return eff_alpha * w_j;
}

RSI_EXPORT int32_t rsi_avpsg_evaluate_lex_u5(
    int32_t n_tasks,
    const int32_t* pass_diff,
    const double* cost_diff,
    const int32_t* perm,
    double tau_cost,
    double delta_j,
    double lam_max,
    RsiLexResult* out
) {
    RsiLexResult res{0, 0, 0, 0, 0.0, 0.0, 0.0};
    if (n_tasks <= 0 || !pass_diff || !cost_diff) {
        if (out) *out = res;
        return 0;
    }

    // Under Berger (1982) IUT on finite populations, Path A (dp_k >= 0 forall k and sum(dp) >= 1)
    // is an exact deterministic event with zero Type-I error under H0: sum(dp) <= 0.
    // Hence 100% of delta_j is allocated to the Stage-B WoR cost supermartingale!
    const double eff_delta = std::clamp(delta_j, 1e-300, 0.999999);
    const double log_thresh_B = -std::log(eff_delta);

    const double tau = std::clamp(tau_cost, 0.0, 0.99);
    const double mu0_cost = 0.5 * (1.0 + tau);
    // Waudby-Smith & Ramdas (2024) predictable truncation fraction c in (0, 0.90]:
    // lambda_h <= c / tilde_mu_cost guarantees 1 + lambda_h * (X_h - tilde_mu_cost) >= 1 - c > 0
    // for all X_h in [0, 1], preserving exact conditional supermartingale validity.
    const double c_trunc = std::clamp(lam_max, 0.05, 0.90);
    const double n_d = static_cast<double>(n_tasks);

    auto verify_remaining_no_forgetting = [&](int32_t start_h, int32_t& bad_step) -> bool {
        for (int32_t k = start_h; k < n_tasks; ++k) {
            const int32_t idx_k = perm ? perm[k] : k;
            if (pass_diff[idx_k] < 0) {
                bad_step = k + 1;
                return false;
            }
        }
        return true;
    };

    double sum_x_cost = 0.0;
    double sum_sq_x_cost = 0.0;
    double sum_cost_raw = 0.0;
    double log_k_cost = 0.0;
    int32_t sum_pass = 0;
    bool cost_rejected_det = false;

    for (int32_t h = 1; h <= n_tasks; ++h) {
        const int32_t idx = perm ? perm[h - 1] : (h - 1);
        const int32_t dp = pass_diff[idx];
        const double dc = std::clamp(cost_diff[idx], -1.0, 1.0);
        sum_cost_raw += dc;

        if (dp < 0) {
            res.decision = -1;
            res.stop_index = h;
            res.stop_reason = 3;
            res.log_wealth_pass = 0.0;
            res.log_wealth_cost = log_k_cost;
            res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
            if (out) *out = res;
            return -1;
        }

        sum_pass += dp;
        const int32_t rem_before = n_tasks - h + 1;
        const int32_t rem_after = n_tasks - h;

        if (sum_pass >= 1) {
            int32_t bad_step = 0;
            if (!verify_remaining_no_forgetting(h, bad_step)) {
                res.decision = -1;
                res.stop_index = bad_step;
                res.stop_reason = 3;
                res.log_wealth_pass = 0.0;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return -1;
            }
            res.decision = 1;
            res.stop_index = h;
            res.stop_reason = 1;
            res.log_wealth_pass = 0.0;
            res.log_wealth_cost = log_k_cost;
            res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
            if (out) *out = res;
            return 1;
        }

        if (!cost_rejected_det) {
            const double x_cost = 0.5 * (1.0 - dc);
            const double tilde_mu_cost = (n_d * mu0_cost - sum_x_cost) / static_cast<double>(rem_before);

            double lam_c = 0.0;
            if (h >= 2 && tilde_mu_cost > 1e-9 && tilde_mu_cost < 1.0) {
                const double hm1 = static_cast<double>(h - 1);
                const double raw_mean = sum_x_cost / hm1;
                const double raw_var = std::max(0.0, (sum_sq_x_cost / hm1) - raw_mean * raw_mean);
                const double hat_mu_c = (sum_x_cost + mu0_cost) / static_cast<double>(h);
                const double hat_var_c = (raw_var * hm1 + 0.015) / static_cast<double>(h);
                if (hat_mu_c > tilde_mu_cost) {
                    const double diff_c = hat_mu_c - tilde_mu_cost;
                    const double kelly_eb = diff_c / (hat_var_c + diff_c * diff_c);
                    lam_c = std::min(c_trunc / tilde_mu_cost, kelly_eb);
                }
            }
            if (tilde_mu_cost > 0.0) {
                log_k_cost += std::log(std::max(1e-12, 1.0 + lam_c * (x_cost - tilde_mu_cost)));
            }
            sum_x_cost += x_cost;
            sum_sq_x_cost += x_cost * x_cost;

            if (sum_x_cost > n_d * mu0_cost + 1e-12) {
                int32_t bad_step = 0;
                if (!verify_remaining_no_forgetting(h, bad_step)) {
                    res.decision = -1;
                    res.stop_index = bad_step;
                    res.stop_reason = 3;
                    res.log_wealth_cost = log_k_cost;
                    res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                    if (out) *out = res;
                    return -1;
                }
                res.decision = 2;
                res.stop_index = h;
                res.stop_reason = 1;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return 2;
            }

            if (h >= std::min<int32_t>(4, n_tasks) && log_k_cost >= log_thresh_B) {
                int32_t bad_step = 0;
                if (!verify_remaining_no_forgetting(h, bad_step)) {
                    res.decision = -1;
                    res.stop_index = bad_step;
                    res.stop_reason = 3;
                    res.log_wealth_cost = log_k_cost;
                    res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                    if (out) *out = res;
                    return -1;
                }
                res.decision = 2;
                res.stop_index = h;
                res.stop_reason = 2;
                res.log_wealth_cost = log_k_cost;
                res.mean_cost_delta = sum_cost_raw / static_cast<double>(h);
                if (out) *out = res;
                return 2;
            }

            if (sum_x_cost + static_cast<double>(rem_after) <= n_d * mu0_cost + 1e-12) {
                cost_rejected_det = true;
            }
        }
    }

    res.decision = 0;
    res.stop_index = n_tasks;
    res.stop_reason = cost_rejected_det ? 1 : 0;
    res.log_wealth_cost = log_k_cost;
    res.mean_cost_delta = sum_cost_raw / n_d;
    if (out) *out = res;
    return 0;
}

// Monte Carlo strong-FWER auditor for U5 schedules + Bretz graphical wealth recycling.
// When `planted_alt_stride > 0` (e.g. 5), every k-th round is a genuine non-null improvement
// (d^c = -0.60, r notin I*) whose acceptance triggers active Bretz wealth recycling into
// subsequent boundary-null rounds (i in I*, mean(d^c) == -tau_cost), auditing composite FWER!
RSI_EXPORT int32_t rsi_avpsg_lex_u5_fwer_audit(
    int32_t n_tasks,
    int32_t n_rounds,
    int32_t n_trajectories,
    double tau_cost,
    double alpha,
    int32_t schedule_mode,
    int32_t horizon_T,
    double param,
    double lam_max,
    int32_t planted_alt_stride,
    uint64_t seed
) {
    if (n_tasks <= 1 || n_rounds <= 0 || n_trajectories <= 0) return 0;
    std::vector<int32_t> pass_zeros(static_cast<size_t>(n_tasks), 0);
    std::vector<double> null_costs(static_cast<size_t>(n_tasks), -tau_cost);
    const int32_t half = n_tasks / 2;
    const double spread = std::min(0.40, 1.0 - std::abs(tau_cost));
    for (int32_t i = 0; i < half; ++i) {
        null_costs[static_cast<size_t>(i)] = -tau_cost - spread;
        null_costs[static_cast<size_t>(i + half)] = -tau_cost + spread;
    }
    std::vector<double> alt_costs(static_cast<size_t>(n_tasks), -0.65);

    std::vector<int32_t> perm(static_cast<size_t>(n_tasks));
    for (int32_t i = 0; i < n_tasks; ++i) perm[static_cast<size_t>(i)] = i;

    std::vector<uint8_t> rejected(static_cast<size_t>(n_rounds), 0);
    uint64_t rng = seed ? seed : 202704ULL;
    int32_t false_pos_trajectories = 0;

    for (int32_t tr = 0; tr < n_trajectories; ++tr) {
        std::fill(rejected.begin(), rejected.end(), 0);
        bool any_null_fp = false;
        for (int32_t rnd = 1; rnd <= n_rounds; ++rnd) {
            for (int32_t i = n_tasks - 1; i > 0; --i) {
                const int32_t j = static_cast<int32_t>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
                std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
            }
            const bool is_planted_alt = (planted_alt_stride > 0) && ((rnd % planted_alt_stride) == 1);
            const double delta_j = rsi_avpsg_alpha_schedule(
                rnd,
                alpha,
                schedule_mode,
                horizon_T,
                param,
                rejected.data(),
                rnd - 1
            );
            RsiLexResult out{};
            const int32_t dec = rsi_avpsg_evaluate_lex_u5(
                n_tasks,
                pass_zeros.data(),
                is_planted_alt ? alt_costs.data() : null_costs.data(),
                perm.data(),
                tau_cost,
                delta_j,
                lam_max,
                &out
            );
            if (dec == 1 || dec == 2) {
                rejected[static_cast<size_t>(rnd - 1)] = 1;
                if (!is_planted_alt) {
                    any_null_fp = true;
                    break;
                }
            }
        }
        if (any_null_fp) ++false_pos_trajectories;
    }
    return false_pos_trajectories;
}

// ============================================================================
// U5b: Exact 64-Bit Bitset Skill Compaction (Minimum-Cost Set Cover, 0 Forgetting)
// ============================================================================
// Preserves exact task-coverage union U = base_mask | union_i(skill_masks[i])
// (guaranteeing forgetting_rate == 0.0) while minimizing sum_{i in C} costs[i].
// Pipeline:
//   1. Exact tail-bit masking + base_mask residualization
//   2. Iterated fixpoint of Mandatory Unique-Coverer Core + Row-Dominance Pruning
//   3. Chvatal (1979) Greedy Weighted Set-Cover upper bound
//   4. MRV (Minimum-Remaining-Coverers element) Branch-and-Bound exact refinement
//      with admissible cost-density lower bound & bounded node_cap.
// Returns number of retained skills (writes out_keep[0..n_skills-1] in {0, 1}).

RSI_EXPORT int32_t rsi_compact_skill_library(
    const uint64_t* skill_masks,
    const uint64_t* base_mask,
    const double* costs,
    int32_t n_skills,
    int32_t n_words,
    int32_t n_tasks,
    int32_t node_cap,
    uint8_t* out_keep,
    double* out_total_cost
) {
    if (n_skills <= 0 || n_words <= 0 || n_tasks <= 0 || !skill_masks || !out_keep) {
        if (out_total_cost) *out_total_cost = 0.0;
        return 0;
    }
    std::memset(out_keep, 0, static_cast<size_t>(n_skills));

    const int32_t eff_words = std::min<int32_t>(n_words, (n_tasks + 63) / 64);
    const int32_t rem_bits = n_tasks & 63;
    const uint64_t last_mask = (rem_bits == 0) ? ~0ULL : ((1ULL << rem_bits) - 1ULL);

    // Build residual skill bitsets excluding tasks already solved by immutable base_mask
    std::vector<uint64_t> masks(static_cast<size_t>(n_skills) * static_cast<size_t>(eff_words), 0ULL);
    std::vector<double> eff_cost(static_cast<size_t>(n_skills), 1.0);
    std::vector<uint64_t> u_rem(static_cast<size_t>(eff_words), 0ULL);

    for (int32_t i = 0; i < n_skills; ++i) {
        eff_cost[static_cast<size_t>(i)] = (costs && costs[i] > 1e-12) ? costs[i] : 1.0;
        const uint64_t* src_row = skill_masks + static_cast<size_t>(i) * static_cast<size_t>(n_words);
        uint64_t* dst_row = masks.data() + static_cast<size_t>(i) * static_cast<size_t>(eff_words);
        for (int32_t w = 0; w < eff_words; ++w) {
            uint64_t v = src_row[w];
            if (w == eff_words - 1) v &= last_mask;
            if (base_mask) {
                uint64_t bv = base_mask[w];
                if (w == eff_words - 1) bv &= last_mask;
                v &= ~bv;
            }
            dst_row[w] = v;
            u_rem[static_cast<size_t>(w)] |= v;
        }
    }

    auto mask_row = [&](int32_t i) -> uint64_t* {
        return masks.data() + static_cast<size_t>(i) * static_cast<size_t>(eff_words);
    };
    auto is_empty_vec = [&](const uint64_t* vec) -> bool {
        for (int32_t w = 0; w < eff_words; ++w) {
            if (vec[w] != 0ULL) return false;
        }
        return true;
    };

    std::vector<uint8_t> active(static_cast<size_t>(n_skills), 1);
    double core_cost = 0.0;

    // Stage 1: Iterated Fixpoint of Zero-Pruning, Mandatory Unique-Column Core, and Row Dominance
    bool changed = true;
    while (changed) {
        changed = false;

        // 1a. Project active rows onto u_rem and drop empty rows
        for (int32_t i = 0; i < n_skills; ++i) {
            if (!active[static_cast<size_t>(i)]) continue;
            uint64_t* ri = mask_row(i);
            bool non_zero = false;
            for (int32_t w = 0; w < eff_words; ++w) {
                ri[w] &= u_rem[static_cast<size_t>(w)];
                if (ri[w] != 0ULL) non_zero = true;
            }
            if (!non_zero) {
                active[static_cast<size_t>(i)] = 0;
                changed = true;
            }
        }
        if (is_empty_vec(u_rem.data())) break;

        // 1b. Mandatory Unique-Coverer Core: any task t in u_rem covered by exactly 1 active skill
        for (int32_t t = 0; t < n_tasks; ++t) {
            const int32_t w = t >> 6;
            const uint64_t bit = 1ULL << (t & 63);
            if ((u_rem[static_cast<size_t>(w)] & bit) == 0ULL) continue;
            int32_t cover_cnt = 0;
            int32_t sole_skill = -1;
            for (int32_t i = 0; i < n_skills; ++i) {
                if (!active[static_cast<size_t>(i)]) continue;
                if ((mask_row(i)[w] & bit) != 0ULL) {
                    ++cover_cnt;
                    sole_skill = i;
                    if (cover_cnt > 1) break;
                }
            }
            if (cover_cnt == 1 && sole_skill >= 0) {
                out_keep[sole_skill] = 1;
                active[static_cast<size_t>(sole_skill)] = 0;
                core_cost += eff_cost[static_cast<size_t>(sole_skill)];
                const uint64_t* rs = mask_row(sole_skill);
                for (int32_t kw = 0; kw < eff_words; ++kw) {
                    u_rem[static_cast<size_t>(kw)] &= ~rs[kw];
                }
                changed = true;
            }
        }
        if (changed) continue;

        // 1c. Row Dominance: skill i is dominated by active skill j if (S_i & ~S_j) == 0
        //     and (cost_j < cost_i - 1e-12 OR (|cost_j - cost_i| <= 1e-12 && j < i)).
        for (int32_t i = 0; i < n_skills; ++i) {
            if (!active[static_cast<size_t>(i)]) continue;
            const uint64_t* ri = mask_row(i);
            const double ci = eff_cost[static_cast<size_t>(i)];
            for (int32_t j = 0; j < n_skills; ++j) {
                if (i == j || !active[static_cast<size_t>(j)]) continue;
                const double cj = eff_cost[static_cast<size_t>(j)];
                const bool cost_ok = (cj < ci - 1e-12) || (std::abs(cj - ci) <= 1e-12 && j < i);
                if (!cost_ok) continue;
                const uint64_t* rj = mask_row(j);
                bool subset = true;
                for (int32_t w = 0; w < eff_words; ++w) {
                    if ((ri[w] & ~rj[w]) != 0ULL) {
                        subset = false;
                        break;
                    }
                }
                if (subset) {
                    active[static_cast<size_t>(i)] = 0;
                    changed = true;
                    break;
                }
            }
        }
    }

    if (is_empty_vec(u_rem.data())) {
        int32_t kept = 0;
        for (int32_t i = 0; i < n_skills; ++i) kept += out_keep[i] ? 1 : 0;
        if (out_total_cost) *out_total_cost = core_cost;
        return kept;
    }

    // Collect compact residual skill indices
    std::vector<int32_t> rem_ids;
    for (int32_t i = 0; i < n_skills; ++i) {
        if (active[static_cast<size_t>(i)]) rem_ids.push_back(i);
    }
    const int32_t m_rem = static_cast<int32_t>(rem_ids.size());

    // Stage 2: Chvatal Greedy Weighted Set-Cover Warm Start on u_rem
    std::vector<uint64_t> g_uncov = u_rem;
    std::vector<int32_t> best_sel;
    double best_rem_cost = 0.0;
    while (!is_empty_vec(g_uncov.data())) {
        int32_t best_k = -1;
        double best_score = -1.0;
        for (int32_t k = 0; k < m_rem; ++k) {
            const int32_t sid = rem_ids[static_cast<size_t>(k)];
            const uint64_t* rk = mask_row(sid);
            int32_t gain = 0;
            for (int32_t w = 0; w < eff_words; ++w) {
                const uint64_t inter = rk[w] & g_uncov[static_cast<size_t>(w)];
#if defined(__GNUC__) || defined(__clang__)
                gain += __builtin_popcountll(inter);
#else
                uint64_t tmp = inter;
                while (tmp) {
                    tmp &= (tmp - 1);
                    ++gain;
                }
#endif
            }
            if (gain == 0) continue;
            const double ratio = static_cast<double>(gain) / eff_cost[static_cast<size_t>(sid)];
            if (ratio > best_score + 1e-15) {
                best_score = ratio;
                best_k = k;
            }
        }
        if (best_k < 0) break;
        const int32_t chosen_id = rem_ids[static_cast<size_t>(best_k)];
        best_sel.push_back(chosen_id);
        best_rem_cost += eff_cost[static_cast<size_t>(chosen_id)];
        const uint64_t* rc = mask_row(chosen_id);
        for (int32_t w = 0; w < eff_words; ++w) {
            g_uncov[static_cast<size_t>(w)] &= ~rc[w];
        }
    }

    // Stage 3: MRV Bounded Branch-and-Bound Exact Refinement
    const int32_t max_nodes = (node_cap > 0) ? node_cap : 50000;
    double min_unit_cost = 1e300;
    for (int32_t k = 0; k < m_rem; ++k) {
        const int32_t sid = rem_ids[static_cast<size_t>(k)];
        const int32_t sz = std::max<int32_t>(1, popcount_words(mask_row(sid), eff_words));
        min_unit_cost = std::min(min_unit_cost, eff_cost[static_cast<size_t>(sid)] / static_cast<double>(sz));
    }
    if (min_unit_cost > 1e200) min_unit_cost = 0.0;

    // Precompute per-task candidate skill lists (sorted by decreasing gain/cost)
    std::vector<std::vector<int32_t>> task_coverers(static_cast<size_t>(n_tasks));
    for (int32_t t = 0; t < n_tasks; ++t) {
        const int32_t w = t >> 6;
        const uint64_t bit = 1ULL << (t & 63);
        if ((u_rem[static_cast<size_t>(w)] & bit) == 0ULL) continue;
        auto& vec = task_coverers[static_cast<size_t>(t)];
        for (int32_t k = 0; k < m_rem; ++k) {
            const int32_t sid = rem_ids[static_cast<size_t>(k)];
            if ((mask_row(sid)[w] & bit) != 0ULL) {
                vec.push_back(sid);
            }
        }
        std::sort(vec.begin(), vec.end(), [&](int32_t a, int32_t b) {
            const double ra = static_cast<double>(popcount_words(mask_row(a), eff_words)) / eff_cost[static_cast<size_t>(a)];
            const double rb = static_cast<double>(popcount_words(mask_row(b), eff_words)) / eff_cost[static_cast<size_t>(b)];
            if (std::abs(ra - rb) > 1e-12) return ra > rb;
            return a < b;
        });
    }

    int32_t nodes_visited = 0;
    std::vector<int32_t> cur_sel;
    cur_sel.reserve(static_cast<size_t>(m_rem));

    auto dfs = [&](auto& self, const std::vector<uint64_t>& uncov, double cur_cost) -> void {
        if (nodes_visited >= max_nodes) return;
        ++nodes_visited;

        const int32_t rem_cnt = popcount_words(uncov.data(), eff_words);
        if (rem_cnt == 0) {
            if (cur_cost < best_rem_cost - 1e-12 ||
                (std::abs(cur_cost - best_rem_cost) <= 1e-12 && cur_sel.size() < best_sel.size())) {
                best_rem_cost = cur_cost;
                best_sel = cur_sel;
            }
            return;
        }

        // Admissible cost-density lower bound
        if (cur_cost + min_unit_cost * static_cast<double>(rem_cnt) >= best_rem_cost - 1e-12) {
            return;
        }

        // Pick MRV uncovered task (fewest covering skills)
        int32_t best_t = -1;
        size_t best_deg = static_cast<size_t>(n_skills + 1);
        for (int32_t w = 0; w < eff_words; ++w) {
            uint64_t word = uncov[static_cast<size_t>(w)];
            while (word != 0ULL) {
#if defined(__GNUC__) || defined(__clang__)
                const int32_t bit_idx = __builtin_ctzll(word);
#else
                int32_t bit_idx = 0;
                while (((word >> bit_idx) & 1ULL) == 0ULL) ++bit_idx;
#endif
                const int32_t t = (w << 6) + bit_idx;
                word &= (word - 1ULL);
                if (t >= n_tasks) continue;
                const size_t deg = task_coverers[static_cast<size_t>(t)].size();
                if (deg < best_deg) {
                    best_deg = deg;
                    best_t = t;
                    if (deg <= 2) break;
                }
            }
            if (best_deg <= 2) break;
        }
        if (best_t < 0) return;

        std::vector<uint64_t> next_uncov(static_cast<size_t>(eff_words));
        for (int32_t sid : task_coverers[static_cast<size_t>(best_t)]) {
            const double next_cost = cur_cost + eff_cost[static_cast<size_t>(sid)];
            if (next_cost >= best_rem_cost - 1e-12) continue;
            const uint64_t* rs = mask_row(sid);
            for (int32_t w = 0; w < eff_words; ++w) {
                next_uncov[static_cast<size_t>(w)] = uncov[static_cast<size_t>(w)] & ~rs[w];
            }
            cur_sel.push_back(sid);
            self(self, next_uncov, next_cost);
            cur_sel.pop_back();
            if (nodes_visited >= max_nodes) return;
        }
    };

    dfs(dfs, u_rem, 0.0);

    for (int32_t sid : best_sel) {
        out_keep[sid] = 1;
    }

    int32_t total_kept = 0;
    double final_cost = 0.0;
    for (int32_t i = 0; i < n_skills; ++i) {
        if (out_keep[i]) {
            ++total_kept;
            final_cost += eff_cost[static_cast<size_t>(i)];
        }
    }
    if (out_total_cost) *out_total_cost = final_cost;
    return total_kept;
}

// ============================================================================
// U5c: Native SplitMix64 Metamorphic Choice-Sequence Generator & Shrinker
// ============================================================================
// Generates `n_probes * n_dims` deterministic int64 choice coordinates mixing
// canonical boundary extrema (INT32_MAX, INT32_MAX+1, 0, +-1, +-2, 2^m+-1) in
// early probe slots with multi-scale SplitMix64 values for metamorphic testing.
RSI_EXPORT void rsi_metamorphic_gen_choices(
    uint64_t seed,
    int32_t n_probes,
    int32_t n_dims,
    int64_t* out_choices
) {
    if (n_probes <= 0 || n_dims <= 0 || !out_choices) return;
    static constexpr int64_t kExtrema[] = {
        0LL, 1LL, -1LL, 2LL, -2LL, 7LL, -7LL, 15LL, 16LL, 17LL,
        63LL, 64LL, 65LL, 255LL, 1024LL, -1024LL,
        65535LL, 65536LL, 65537LL, 100000LL,
        2147483647LL, -2147483647LL, 2147483648LL, -2147483648LL
    };
    constexpr int32_t kNumExtrema = static_cast<int32_t>(sizeof(kExtrema) / sizeof(kExtrema[0]));

    uint64_t rng = seed ? seed : 0x52534932303237ULL;
    for (int32_t p = 0; p < n_probes; ++p) {
        int64_t* row = out_choices + static_cast<size_t>(p) * static_cast<size_t>(n_dims);
        for (int32_t d = 0; d < n_dims; ++d) {
            if (p < kNumExtrema) {
                row[d] = kExtrema[(p + d * 5) % kNumExtrema];
            } else if (p < 2 * kNumExtrema) {
                const uint64_t r = splitmix64_next(rng);
                row[d] = (d == 1 && (p & 1)) ? 0LL : kExtrema[r % static_cast<uint64_t>(kNumExtrema)];
            } else {
                const uint64_t r = splitmix64_next(rng);
                const int32_t bucket = p & 3;
                if (bucket == 0) {
                    row[d] = static_cast<int64_t>(r % 41ULL) - 20LL;
                } else if (bucket == 1) {
                    row[d] = static_cast<int64_t>(r % 2001ULL) - 1000LL;
                } else if (bucket == 2) {
                    row[d] = static_cast<int64_t>(r % 200001ULL) - 100000LL;
                } else {
                    row[d] = static_cast<int64_t>(r % 5000000000ULL) - 1000000000LL;
                }
            }
        }
    }
}

// Deterministic Hypothesis-style choice-sequence shrink proposer:
// Given `cur_seq[0..n_dims-1]` and shrink `attempt_idx >= 0`, writes the next
// smaller lexicographic choice vector into `out_cand` and returns 1 if distinct
// (or 0 when all shrink neighbors of `cur_seq` are exhausted).
RSI_EXPORT int32_t rsi_shrink_choice_step(
    const int64_t* cur_seq,
    int32_t n_dims,
    int32_t attempt_idx,
    int64_t* out_cand
) {
    if (!cur_seq || !out_cand || n_dims <= 0 || attempt_idx < 0) return 0;
    std::memcpy(out_cand, cur_seq, sizeof(int64_t) * static_cast<size_t>(n_dims));

    // Pass 0: zero out whole suffix/prefix blocks
    if (attempt_idx == 0) {
        bool any_nz = false;
        for (int32_t d = 0; d < n_dims; ++d) {
            if (cur_seq[d] != 0) any_nz = true;
            out_cand[d] = 0;
        }
        return any_nz ? 1 : 0;
    }

    // Pass 1..n_dims: zero individual coordinate d
    if (attempt_idx <= n_dims) {
        const int32_t d = attempt_idx - 1;
        if (cur_seq[d] == 0) return 2;  // no-op skip signal, more attempts remain
        out_cand[d] = 0;
        return 1;
    }

    // Pass n_dims+1 .. 2*n_dims: halve coordinate d toward 0 (and flip negative -> positive abs)
    if (attempt_idx <= 2 * n_dims) {
        const int32_t d = attempt_idx - n_dims - 1;
        if (cur_seq[d] == 0) return 2;
        out_cand[d] = cur_seq[d] / 2;
        return (out_cand[d] != cur_seq[d]) ? 1 : 2;
    }

    // Pass 2*n_dims+1 .. 3*n_dims: flip negative coordinate d to |cur_seq[d]|
    if (attempt_idx <= 3 * n_dims) {
        const int32_t d = attempt_idx - 2 * n_dims - 1;
        if (cur_seq[d] >= 0 || cur_seq[d] == INT64_MIN) return 2;
        out_cand[d] = -cur_seq[d];
        return 1;
    }

    // Pass 3*n_dims+1 .. 4*n_dims: decrement |cur_seq[d]| by 1 toward 0
    if (attempt_idx <= 4 * n_dims) {
        const int32_t d = attempt_idx - 3 * n_dims - 1;
        if (cur_seq[d] == 0) return 2;
        out_cand[d] = (cur_seq[d] > 0) ? (cur_seq[d] - 1) : (cur_seq[d] + 1);
        return 1;
    }

    return 0;  // exhausted
}
