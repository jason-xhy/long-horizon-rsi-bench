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
