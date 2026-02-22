#include "matrix_helper.h"
#include <random>
#include <cmath>
#include <iostream>

void init_random_matrix(float* data, int N) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < N * N; ++i) {
        data[i] = dist(gen);
    }
}

bool compare_matrix(const float* C_cpu, const float* C_gpu, int N, float epsilon) {
    for (int i = 0; i < N * N; ++i) {
        float diff = std::fabs(C_cpu[i] - C_gpu[i]);
        float max_val = std::fmax(std::fabs(C_cpu[i]), std::fabs(C_gpu[i]));
        if (diff > epsilon * max_val && diff > epsilon) {
            std::cerr << "Mismatch at index " << i << ": CPU=" << C_cpu[i] << " GPU=" << C_gpu[i] << std::endl;
            return false;
        }
    }
    return true;
}