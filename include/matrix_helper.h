#pragma once
#include <cstddef>

void init_random_matrix(float* data, int N);

bool compare_matrix(const float* A, const float* B, int N, float epsilon = 1e-3f);