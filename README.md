# RepVIT-M1.5 C++ Deployment Comparison

**Manual C++ vs MATLAB Coder for Raspberry Pi**

This project deploys [RepVIT-M1.5](https://github.com/THU-MIG/RepViT), a lightweight reparameterized vision transformer (7.3M parameters), to C++ for Raspberry Pi deployment. Two approaches are compared:

## Results Summary

| Metric | Manual C++ | MATLAB Coder | Winner |
|--------|-----------|--------------|--------|
| Mean Latency | 321.9 ms | 102.8 ms | MATLAB Coder (3.1x faster) |
| Max Error | 3.05e-2 | 8.11e-6 | MATLAB Coder (3,700x better) |
| Binary Size | 95 KB | 2.5 MB | Manual C++ |
| Code Size | 820 LOC | 124K LOC | Manual C++ |
| Dependencies | None | OpenMP | Manual C++ |

## Model

- **Architecture:** RepVIT-M1.5 - 4-stage CNN with reparameterized token mixers
- **Input:** 1 x 3 x 224 x 224 (RGB image)
- **Output:** 1 x 1000 (ImageNet class logits)
- **Parameters:** 7,302,796 (~28 MB FP32)

## Project Structure

```
repvit_deploy/
├── manual_cpp/          # Hand-written C++ implementation
│   ├── repvit.h         # Core inference engine header
│   ├── repvit.cpp       # Core inference engine
│   └── main.cpp         # Benchmark driver
├── matlab_coder/        # MATLAB Coder generated code
│   ├── repvit_predict.m # Entry-point function
│   └── codegen/         # Generated C++ code
├── weights/             # Model weights (binary format)
├── reference/           # Reference inputs/outputs
├── report/              # PDF report
└── webapp/              # Interactive comparison app
```

## Approach 1: Manual C++

Hand-written C++17 with BN-fused convolutions. Zero external dependencies.

```bash
cd manual_cpp
c++ -std=c++17 -O3 -march=native -ffast-math -o repvit_manual main.cpp repvit.cpp
./repvit_manual ../weights ../reference 20
```

## Approach 2: MATLAB Coder

Auto-generated via MATLAB Coder Support Package for PyTorch (R2026a).

```matlab
model = loadPyTorchExportedProgram('repvit.pt2');
cfg = coder.config('lib'); cfg.TargetLang = 'C++';
codegen -config cfg repvit_predict -args {coder.typeof(single(0),[1 3 224 224])}
```

## Interactive App

Open `webapp/index.html` in a browser to explore the comparison results interactively.

## Report

See `report/RepVIT_Deployment_Report.pdf` for the full technical report.

## Test Environment

- macOS ARM64 (Apple Silicon)
- Apple Clang C++17, -O3 optimization
- MATLAB R2026a
- FP32 precision
