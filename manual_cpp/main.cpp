// RepVIT-M1.5 C++ Benchmark Driver
#include "repvit.h"
#include <iostream>
#include <chrono>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <iomanip>

int main(int argc, char* argv[]) {
    std::string weights_dir = "../weights";
    std::string ref_dir = "../reference";
    int warmup_runs = 3;
    int bench_runs = 10;

    if (argc > 1) weights_dir = argv[1];
    if (argc > 2) ref_dir = argv[2];
    if (argc > 3) bench_runs = std::atoi(argv[3]);

    // Load model
    RepVIT model;
    auto t0 = std::chrono::high_resolution_clock::now();
    model.load_weights(weights_dir);
    auto t1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Weight loading time: " << std::fixed << std::setprecision(1) << load_ms << " ms" << std::endl;

    // Load reference input
    auto input_t = Tensor::from_file(ref_dir + "/input.bin", {1, 3, 224, 224});
    std::cout << "Input loaded: 1x3x224x224" << std::endl;

    // Output buffer
    std::vector<float> output(1000);

    // Warmup
    std::cout << "Warming up (" << warmup_runs << " runs)..." << std::endl;
    for (int i = 0; i < warmup_runs; i++) {
        model.forward(input_t.ptr(), output.data());
    }

    // Benchmark
    std::cout << "Benchmarking (" << bench_runs << " runs)..." << std::endl;
    std::vector<double> times;
    for (int i = 0; i < bench_runs; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        model.forward(input_t.ptr(), output.data());
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times.push_back(ms);
    }

    // Stats
    std::sort(times.begin(), times.end());
    double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double median = times[times.size() / 2];
    double min_t = times.front();
    double max_t = times.back();
    double p95 = times[static_cast<size_t>(times.size() * 0.95)];

    std::cout << "\n=== Performance Results ===" << std::endl;
    std::cout << "Mean:   " << std::fixed << std::setprecision(2) << mean << " ms" << std::endl;
    std::cout << "Median: " << median << " ms" << std::endl;
    std::cout << "Min:    " << min_t << " ms" << std::endl;
    std::cout << "Max:    " << max_t << " ms" << std::endl;
    std::cout << "P95:    " << p95 << " ms" << std::endl;
    std::cout << "FPS:    " << std::setprecision(1) << 1000.0 / mean << std::endl;

    // Validate against reference
    auto ref_output = Tensor::from_file(ref_dir + "/output.bin", {1, 1000});
    double max_diff = 0.0;
    double total_diff = 0.0;
    for (int i = 0; i < 1000; i++) {
        double diff = std::abs(output[i] - ref_output.data[i]);
        max_diff = std::max(max_diff, diff);
        total_diff += diff;
    }
    double mean_diff = total_diff / 1000.0;

    std::cout << "\n=== Accuracy Validation ===" << std::endl;
    std::cout << "Max absolute error:  " << std::scientific << std::setprecision(4) << max_diff << std::endl;
    std::cout << "Mean absolute error: " << mean_diff << std::endl;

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

    // Save results to JSON for report
    std::ofstream results(ref_dir + "/manual_cpp_results.json");
    results << "{\n";
    results << "  \"mean_ms\": " << std::fixed << std::setprecision(2) << mean << ",\n";
    results << "  \"median_ms\": " << median << ",\n";
    results << "  \"min_ms\": " << min_t << ",\n";
    results << "  \"max_ms\": " << max_t << ",\n";
    results << "  \"p95_ms\": " << p95 << ",\n";
    results << "  \"fps\": " << std::setprecision(1) << 1000.0 / mean << ",\n";
    results << "  \"max_abs_error\": " << std::scientific << std::setprecision(6) << max_diff << ",\n";
    results << "  \"mean_abs_error\": " << mean_diff << ",\n";
    results << "  \"load_time_ms\": " << std::fixed << std::setprecision(1) << load_ms << ",\n";
    results << "  \"top5\": [" << indices[0] << ", " << indices[1] << ", " << indices[2]
            << ", " << indices[3] << ", " << indices[4] << "],\n";
    results << "  \"warmup_runs\": " << warmup_runs << ",\n";
    results << "  \"bench_runs\": " << bench_runs << "\n";
    results << "}\n";
    results.close();

    std::cout << "\nResults saved to " << ref_dir << "/manual_cpp_results.json" << std::endl;
    return 0;
}
