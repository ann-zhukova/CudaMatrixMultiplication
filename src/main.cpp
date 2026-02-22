#include <iostream>
#include <fstream>
#include <chrono>
#include <cuda_runtime.h>
#include "matrix_helper.h"
#include "cpu_multiplier.h"
#include "gpu_multiplier.h"

int main() {
    const int start_size = 100;
    const int end_size = 2000;
    const int step = 100;

    std::ofstream csv("results.csv");
    csv << "size,cpu_time_ms,gpu_time_ms,correct\n";

    std::cout << "Size\tCPU time (ms)\tGPU time (ms)\tSpeedup\tCorrect?" << std::endl;

    for (int N = start_size; N <= end_size; N += step) {
        float* A = new float[N * N];
        float* B = new float[N * N];
        float* C_cpu = new float[N * N];
        float* C_gpu = new float[N * N];

        init_random_matrix(A, N);
        init_random_matrix(B, N);

        auto cpu_start = std::chrono::high_resolution_clock::now();
        multiply_matrix_CPU(A, B, C_cpu, N);
        auto cpu_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = cpu_end - cpu_start;
        double cpu_time = cpu_duration.count();


        size_t bytes = N * N * sizeof(float);
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, bytes);
        cudaMalloc(&d_B, bytes);
        cudaMalloc(&d_C, bytes);

        cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        multiply_matrix_GPU(d_A, d_B, d_C, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float gpu_time = 0.0f;
        cudaEventElapsedTime(&gpu_time, start, stop);

        cudaMemcpy(C_gpu, d_C, bytes, cudaMemcpyDeviceToHost);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);

        bool correct = compare_matrix(C_cpu, C_gpu, N, 1e-5);

        std::cout << N << "\t" << cpu_time << "\t\t" << gpu_time << "\t\t"
                  << cpu_time / gpu_time << "\t\t" << (correct ? "Yes" : "No") << std::endl;

        csv << N << "," << cpu_time << "," << gpu_time << "," << (correct ? "Yes" : "No")<<"\n";

        delete[] A;
        delete[] B;
        delete[] C_cpu;
        delete[] C_gpu;
    }

    csv.close();
    std::cout << "Results saved to results.csv" << std::endl;
    return 0;
}