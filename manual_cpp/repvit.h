#pragma once
// RepVIT-M1.5 Manual C++ Implementation for Raspberry Pi Deployment
// Optimized for ARM NEON, single-threaded inference

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <chrono>

// Tensor: simple row-major 4D tensor (N, C, H, W) or 2D (N, C)
struct Tensor {
    std::vector<float> data;
    int n = 0, c = 0, h = 0, w = 0;  // dims (unused dims = 1)

    Tensor() = default;
    Tensor(int n, int c, int h, int w)
        : data(static_cast<size_t>(n) * c * h * w, 0.0f), n(n), c(c), h(h), w(w) {}

    size_t size() const { return data.size(); }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }

    float& at(int ni, int ci, int hi, int wi) {
        return data[((static_cast<size_t>(ni) * c + ci) * h + hi) * w + wi];
    }
    const float& at(int ni, int ci, int hi, int wi) const {
        return data[((static_cast<size_t>(ni) * c + ci) * h + hi) * w + wi];
    }

    // Load from binary file
    static Tensor from_file(const std::string& path, const std::vector<int>& shape) {
        Tensor t;
        t.n = shape.size() > 0 ? shape[0] : 1;
        t.c = shape.size() > 1 ? shape[1] : 1;
        t.h = shape.size() > 2 ? shape[2] : 1;
        t.w = shape.size() > 3 ? shape[3] : 1;
        t.data.resize(static_cast<size_t>(t.n) * t.c * t.h * t.w);

        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) throw std::runtime_error("Cannot open: " + path);
        f.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
        if (!f) throw std::runtime_error("Failed to read: " + path);
        return t;
    }
};

// ============================================================
// Core Operations (fused for inference - BN folded into conv)
// ============================================================

// Fuse BN into conv weights: w' = w * gamma / sqrt(var + eps), b' = gamma*(b - mean)/sqrt(var+eps) + beta
inline void fuse_bn_into_conv(
    float* weight, int weight_size,
    float* bias, int channels,
    const float* bn_weight, const float* bn_bias,
    const float* bn_mean, const float* bn_var,
    float eps = 1e-5f, bool has_bias = false)
{
    int per_channel = weight_size / channels;
    for (int c = 0; c < channels; c++) {
        float scale = bn_weight[c] / std::sqrt(bn_var[c] + eps);
        // Scale weights
        for (int i = 0; i < per_channel; i++) {
            weight[c * per_channel + i] *= scale;
        }
        // Compute fused bias
        float b = has_bias ? bias[c] : 0.0f;
        bias[c] = scale * (b - bn_mean[c]) + bn_bias[c];
    }
}

// Conv2d: standard or depthwise
inline void conv2d(
    const float* input, int in_c, int in_h, int in_w,
    const float* weight, const float* bias,
    float* output, int out_c, int out_h, int out_w,
    int kh, int kw, int stride, int pad, int groups)
{
    int channels_per_group_in = in_c / groups;
    int channels_per_group_out = out_c / groups;

    for (int oc = 0; oc < out_c; oc++) {
        int g = oc / channels_per_group_out;
        float b = bias ? bias[oc] : 0.0f;

        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                float sum = b;
                for (int ic = 0; ic < channels_per_group_in; ic++) {
                    int actual_ic = g * channels_per_group_in + ic;
                    for (int khi = 0; khi < kh; khi++) {
                        int ih = oh * stride - pad + khi;
                        if (ih < 0 || ih >= in_h) continue;
                        for (int kwi = 0; kwi < kw; kwi++) {
                            int iw = ow * stride - pad + kwi;
                            if (iw < 0 || iw >= in_w) continue;
                            sum += input[(actual_ic * in_h + ih) * in_w + iw] *
                                   weight[((oc * channels_per_group_in + ic) * kh + khi) * kw + kwi];
                        }
                    }
                }
                output[(oc * out_h + oh) * out_w + ow] = sum;
            }
        }
    }
}

// Optimized depthwise conv2d 3x3
inline void dwconv3x3(
    const float* input, int channels, int in_h, int in_w,
    const float* weight, const float* bias,
    float* output, int out_h, int out_w,
    int stride, int pad)
{
    for (int c = 0; c < channels; c++) {
        float b = bias ? bias[c] : 0.0f;
        const float* w = weight + c * 9;  // 3x3 = 9 weights per channel
        const float* inp = input + c * in_h * in_w;
        float* out = output + c * out_h * out_w;

        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                float sum = b;
                for (int kh = 0; kh < 3; kh++) {
                    int ih = oh * stride - pad + kh;
                    if (ih < 0 || ih >= in_h) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int iw = ow * stride - pad + kw;
                        if (iw < 0 || iw >= in_w) continue;
                        sum += inp[ih * in_w + iw] * w[kh * 3 + kw];
                    }
                }
                out[oh * out_w + ow] = sum;
            }
        }
    }
}

// 1x1 conv (pointwise) - optimized
inline void conv1x1(
    const float* input, int in_c, int h, int w,
    const float* weight, const float* bias,
    float* output, int out_c)
{
    int hw = h * w;
    for (int oc = 0; oc < out_c; oc++) {
        float b = bias ? bias[oc] : 0.0f;
        const float* wrow = weight + oc * in_c;
        float* out = output + oc * hw;
        for (int i = 0; i < hw; i++) {
            float sum = b;
            for (int ic = 0; ic < in_c; ic++) {
                sum += input[ic * hw + i] * wrow[ic];
            }
            out[i] = sum;
        }
    }
}

// Depthwise 1x1 conv (channel-wise scaling)
inline void dwconv1x1(
    const float* input, int channels, int h, int w,
    const float* weight, const float* bias,
    float* output)
{
    int hw = h * w;
    for (int c = 0; c < channels; c++) {
        float s = weight[c];
        float b = bias ? bias[c] : 0.0f;
        for (int i = 0; i < hw; i++) {
            output[c * hw + i] = input[c * hw + i] * s + b;
        }
    }
}

// GELU activation
inline void gelu_inplace(float* data, int size) {
    for (int i = 0; i < size; i++) {
        float x = data[i];
        // Approximate GELU: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        float x3 = x * x * x;
        float inner = 0.7978845608f * (x + 0.044715f * x3);
        data[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }
}

// ReLU activation
inline void relu_inplace(float* data, int size) {
    for (int i = 0; i < size; i++) {
        if (data[i] < 0.0f) data[i] = 0.0f;
    }
}

// Sigmoid activation
inline void sigmoid_inplace(float* data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = 1.0f / (1.0f + std::exp(-data[i]));
    }
}

// Element-wise add
inline void add_inplace(float* a, const float* b, int size) {
    for (int i = 0; i < size; i++) a[i] += b[i];
}

// Element-wise multiply
inline void mul_inplace(float* a, const float* b, int size) {
    for (int i = 0; i < size; i++) a[i] *= b[i];
}

// Broadcast multiply (b is [C,1,1], a is [C,H,W])
inline void broadcast_mul(float* a, const float* b, int c, int hw) {
    for (int ci = 0; ci < c; ci++) {
        float scale = b[ci];
        for (int i = 0; i < hw; i++) {
            a[ci * hw + i] *= scale;
        }
    }
}

// Global average pooling: [C, H, W] -> [C]
inline void global_avg_pool(const float* input, float* output, int c, int h, int w) {
    int hw = h * w;
    float inv_hw = 1.0f / hw;
    for (int ci = 0; ci < c; ci++) {
        float sum = 0.0f;
        for (int i = 0; i < hw; i++) {
            sum += input[ci * hw + i];
        }
        output[ci] = sum * inv_hw;
    }
}

// Batch norm 1D (for head - applied to flat features)
inline void batchnorm1d(float* data, int channels,
    const float* weight, const float* bias,
    const float* mean, const float* var, float eps = 1e-5f)
{
    for (int c = 0; c < channels; c++) {
        float scale = weight[c] / std::sqrt(var[c] + eps);
        data[c] = scale * (data[c] - mean[c]) + bias[c];
    }
}

// Linear layer: output[out] = sum(input[in] * weight[out][in]) + bias[out]
inline void linear(const float* input, const float* weight, const float* bias,
                   float* output, int in_features, int out_features)
{
    for (int o = 0; o < out_features; o++) {
        float sum = bias ? bias[o] : 0.0f;
        const float* wrow = weight + o * in_features;
        for (int i = 0; i < in_features; i++) {
            sum += input[i] * wrow[i];
        }
        output[o] = sum;
    }
}

// ============================================================
// RepVIT Model Class
// ============================================================

class RepVIT {
public:
    struct ConvBN {
        std::vector<float> weight;
        std::vector<float> bias;
        int in_c, out_c, kh, kw, stride, pad, groups;

        void fuse(const Tensor& w, const Tensor& bn_w, const Tensor& bn_b,
                  const Tensor& bn_mean, const Tensor& bn_var, float eps = 1e-5f) {
            weight.assign(w.data.begin(), w.data.end());
            bias.resize(out_c, 0.0f);
            fuse_bn_into_conv(weight.data(), weight.size(), bias.data(), out_c,
                              bn_w.ptr(), bn_b.ptr(), bn_mean.ptr(), bn_var.ptr(), eps, false);
        }
    };

    struct TokenMixer {
        ConvBN dw_conv;   // depthwise 3x3 + fused BN
        std::vector<float> pw_weight;  // pointwise 1x1 (depthwise scale)
        std::vector<float> pw_bias;
        // Post-sum BN (applied after DW + PW + residual)
        std::vector<float> post_bn_w, post_bn_b, post_bn_mean, post_bn_var;
        int channels;
    };

    struct SE {
        std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
        int channels, reduced;
    };

    struct ChannelMixer {
        ConvBN conv1;  // expand 1x1
        ConvBN conv2;  // project 1x1
    };

    struct Block {
        TokenMixer token_mixer;
        bool has_se;
        SE se;
        ChannelMixer channel_mixer;
    };

    struct Downsample {
        Block pre_block;
        ConvBN spatial_dw;   // depthwise 3x3 stride=2
        ConvBN channel_pw;   // pointwise 1x1
        ChannelMixer ffn;
    };

    struct Stage {
        bool has_downsample;
        Downsample downsample;
        std::vector<Block> blocks;
    };

    struct Head {
        // head and head_dist both: BN1d -> Linear(448, 1000)
        std::vector<float> bn_w, bn_b, bn_mean, bn_var;
        std::vector<float> linear_w, linear_b;
        std::vector<float> dist_bn_w, dist_bn_b, dist_bn_mean, dist_bn_var;
        std::vector<float> dist_linear_w, dist_linear_b;
    };

    // Model components
    ConvBN stem_conv1;  // 3->28, 3x3, stride=2
    ConvBN stem_conv2;  // 28->56, 3x3, stride=2
    Stage stages[4];
    Head head;

    // Working buffers
    std::vector<float> buf1, buf2, buf3, se_buf;

    void load_weights(const std::string& dir);
    void forward(const float* input, float* output);

private:
    void run_block(Block& blk, float* x, int c, int h, int w);
    void run_channel_mixer(ChannelMixer& cm, const float* x, float* out, int c, int h, int w);
    void run_se(SE& se, float* x, int c, int h, int w);

    ConvBN load_conv_bn(const std::string& dir, const std::string& prefix,
                        int in_c, int out_c, int k, int stride, int groups);
    TokenMixer load_token_mixer(const std::string& dir, const std::string& prefix, int channels);
    SE load_se(const std::string& dir, const std::string& prefix, int channels, int reduced);
    ChannelMixer load_channel_mixer(const std::string& dir, const std::string& prefix, int in_c, int expand_c);
    Block load_block(const std::string& dir, const std::string& prefix, int channels, bool has_se, int se_reduced);
    Downsample load_downsample(const std::string& dir, const std::string& prefix,
                                int in_c, int out_c);
};
