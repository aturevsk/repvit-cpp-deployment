// Benchmark driver for MATLAB Coder generated RepVIT code
#include "repvit_predict.h"
#include "repvit_predict_initialize.h"
#include "repvit_predict_terminate.h"
#include "rt_nonfinite.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <iomanip>
#include <cstring>

int main(int argc, char** argv) {
    std::string ref_dir = "../../reference";
    int bench_runs = 20;
    if (argc > 1) ref_dir = argv[1];
    if (argc > 2) bench_runs = std::atoi(argv[2]);

    // Initialize
    repvit_predict_initialize();

    // Load reference input (PyTorch NCHW layout: 1x3x224x224)
    static float input_nchw[150528];
    {
        std::ifstream f(ref_dir + "/input.bin", std::ios::binary);
        if (!f.is_open()) { std::cerr << "Cannot open input.bin\n"; return 1; }
        f.read(reinterpret_cast<char*>(input_nchw), sizeof(input_nchw));
    }

    // MATLAB Coder uses column-major. The generated code expects [1 x 3 x 224 x 224]
    // but in column-major order. The input from PyTorch is row-major NCHW.
    // MATLAB stores as (dim4, dim3, dim2, dim1) in memory for [1 x 3 x 224 x 224]
    // which means the memory layout is: iterate over dim1(=224) fastest, then dim2(=224), then dim3(=3), then dim4(=1)
    // PyTorch NCHW row-major: iterate over W fastest, then H, then C, then N
    // So PyTorch [n][c][h][w] at index: ((n*3 + c)*224 + h)*224 + w
    // MATLAB [1x3x224x224] col-major at index: w + 224*h + 224*224*c + 224*224*3*n  -- wait no
    // MATLAB indexing for [1 x 3 x 224 x 224]: (1, c, h, w) -> stored as (c-1) + 3*(h-1) + 3*224*(w-1)
    // From the generated main.cpp: result[(idx1 + 3 * idx2) + 672 * idx3]
    // where idx1=channel(0-2), idx2=row(0-223), idx3=col(0-223)
    // So MATLAB expects: channel + 3*row + 672*col
    // PyTorch stores:  ((channel)*224 + row)*224 + col

    static float input_matlab[150528];
    for (int c = 0; c < 3; c++) {
        for (int h = 0; h < 224; h++) {
            for (int w = 0; w < 224; w++) {
                int pytorch_idx = (c * 224 + h) * 224 + w;
                int matlab_idx = c + 3 * h + 672 * w;
                input_matlab[matlab_idx] = input_nchw[pytorch_idx];
            }
        }
    }

    float output[1000];

    // Warmup
    std::cout << "Warming up (3 runs)..." << std::endl;
    for (int i = 0; i < 3; i++) {
        repvit_predict(input_matlab, output);
    }

    // Benchmark
    std::cout << "Benchmarking (" << bench_runs << " runs)..." << std::endl;
    std::vector<double> times;
    for (int i = 0; i < bench_runs; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        repvit_predict(input_matlab, output);
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());
    double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double median = times[times.size() / 2];
    double p95 = times[static_cast<size_t>(times.size() * 0.95)];

    std::cout << "\n=== MATLAB Coder Performance ===" << std::endl;
    std::cout << "Mean:   " << std::fixed << std::setprecision(2) << mean << " ms" << std::endl;
    std::cout << "Median: " << median << " ms" << std::endl;
    std::cout << "Min:    " << times.front() << " ms" << std::endl;
    std::cout << "Max:    " << times.back() << " ms" << std::endl;
    std::cout << "P95:    " << p95 << " ms" << std::endl;
    std::cout << "FPS:    " << std::setprecision(1) << 1000.0/mean << std::endl;

    // Validate against reference - output is in MATLAB column-major [1x1000]
    // which for 1D is just sequential
    float ref_output[1000];
    {
        std::ifstream f(ref_dir + "/output.bin", std::ios::binary);
        if (!f.is_open()) { std::cerr << "Cannot open output.bin\n"; return 1; }
        f.read(reinterpret_cast<char*>(ref_output), sizeof(ref_output));
    }

    double max_diff = 0.0, total_diff = 0.0;
    for (int i = 0; i < 1000; i++) {
        double diff = std::abs(output[i] - ref_output[i]);
        max_diff = std::max(max_diff, diff);
        total_diff += diff;
    }

    std::cout << "\n=== Accuracy Validation ===" << std::endl;
    std::cout << "Max absolute error:  " << std::scientific << std::setprecision(4) << max_diff << std::endl;
    std::cout << "Mean absolute error: " << total_diff / 1000.0 << std::endl;

    // Top-5
    std::vector<int> indices(1000);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        return output[a] > output[b];
    });
    std::cout << "\nTop-5 predictions:" << std::endl;
    for (int i = 0; i < 5; i++) {
        std::cout << "  Class " << indices[i] << ": " << std::fixed << std::setprecision(4) << output[indices[i]] << std::endl;
    }

    // Save results
    std::ofstream results(ref_dir + "/matlab_coder_results.json");
    results << "{\n";
    results << "  \"mean_ms\": " << std::fixed << std::setprecision(2) << mean << ",\n";
    results << "  \"median_ms\": " << median << ",\n";
    results << "  \"min_ms\": " << times.front() << ",\n";
    results << "  \"max_ms\": " << times.back() << ",\n";
    results << "  \"p95_ms\": " << p95 << ",\n";
    results << "  \"fps\": " << std::setprecision(1) << 1000.0/mean << ",\n";
    results << "  \"max_abs_error\": " << std::scientific << std::setprecision(6) << max_diff << ",\n";
    results << "  \"mean_abs_error\": " << total_diff / 1000.0 << ",\n";
    results << "  \"top5\": [" << indices[0] << ", " << indices[1] << ", " << indices[2]
            << ", " << indices[3] << ", " << indices[4] << "],\n";
    results << "  \"bench_runs\": " << bench_runs << "\n";
    results << "}\n";
    results.close();

    std::cout << "\nResults saved." << std::endl;

    repvit_predict_terminate();
    return 0;
}
