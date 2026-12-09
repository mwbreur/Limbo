// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// limbo/vocab.hpp — the three passes over a row of logits the sampler makes, AVX2 where the CPU has it.
#pragma once
#include <cstdint>
#include <vector>

namespace limbo::vocab {

constexpr int kBlock = 256;

// The greatest logit's id, the lowest on a tie; a NaN never wins.
int argmax(const float* lg, int n);
// Σ exp((lg - lmax) * inv_t), lmax the greatest logit; part[b] gets the sum of ids [b * kBlock, (b + 1) * kBlock).
double mass(const float* lg, int n, float lmax, float inv_t, std::vector<double>* part);
// The ids with lg >= floor, ascending.
void at_least(const float* lg, int n, float floor, std::vector<int32_t>* out);

}  // namespace limbo::vocab
