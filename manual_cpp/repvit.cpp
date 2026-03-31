// RepVIT-M1.5 Manual C++ Implementation
// Efficient inference for Raspberry Pi / ARM deployment
#include "repvit.h"
#include <iostream>

// ============================================================
// Weight Loading Helpers
// ============================================================

static Tensor load_tensor(const std::string& dir, const std::string& name, const std::vector<int>& shape) {
    std::string path = dir + "/";
    std::string fname = name;
    for (auto& c : fname) if (c == '.') c = '_';
    path += fname + ".bin";
    return Tensor::from_file(path, shape);
}

RepVIT::ConvBN RepVIT::load_conv_bn(const std::string& dir, const std::string& prefix,
                                     int in_c, int out_c, int k, int stride, int groups) {
    ConvBN cb;
    cb.in_c = in_c; cb.out_c = out_c; cb.kh = k; cb.kw = k;
    cb.stride = stride; cb.pad = k / 2; cb.groups = groups;

    auto w = load_tensor(dir, prefix + ".c.weight", {out_c, (groups == 1 ? in_c : 1), k, k});
    auto bn_w = load_tensor(dir, prefix + ".bn.weight", {out_c});
    auto bn_b = load_tensor(dir, prefix + ".bn.bias", {out_c});
    auto bn_m = load_tensor(dir, prefix + ".bn.running_mean", {out_c});
    auto bn_v = load_tensor(dir, prefix + ".bn.running_var", {out_c});

    cb.fuse(w, bn_w, bn_b, bn_m, bn_v);
    return cb;
}

RepVIT::TokenMixer RepVIT::load_token_mixer(const std::string& dir, const std::string& prefix, int channels) {
    TokenMixer tm;
    tm.channels = channels;

    // Branch 1: Depthwise 3x3 conv + BN (fused)
    tm.dw_conv = load_conv_bn(dir, prefix + ".conv", channels, channels, 3, 1, channels);

    // Branch 2: Pointwise 1x1 (depthwise - each channel scaled independently, with bias)
    auto pw_w = load_tensor(dir, prefix + ".conv1.weight", {channels, 1, 1, 1});
    auto pw_b = load_tensor(dir, prefix + ".conv1.bias", {channels});
    tm.pw_weight.assign(pw_w.data.begin(), pw_w.data.end());
    tm.pw_bias.assign(pw_b.data.begin(), pw_b.data.end());

    // BN after the sum of all branches (NOT fused into PW)
    tm.post_bn_w = load_tensor(dir, prefix + ".bn.weight", {channels}).data;
    tm.post_bn_b = load_tensor(dir, prefix + ".bn.bias", {channels}).data;
    tm.post_bn_mean = load_tensor(dir, prefix + ".bn.running_mean", {channels}).data;
    tm.post_bn_var = load_tensor(dir, prefix + ".bn.running_var", {channels}).data;

    return tm;
}

RepVIT::SE RepVIT::load_se(const std::string& dir, const std::string& prefix, int channels, int reduced) {
    SE se;
    se.channels = channels;
    se.reduced = reduced;

    auto fc1_w = load_tensor(dir, prefix + ".fc1.weight", {reduced, channels, 1, 1});
    auto fc1_b = load_tensor(dir, prefix + ".fc1.bias", {reduced});
    auto fc2_w = load_tensor(dir, prefix + ".fc2.weight", {channels, reduced, 1, 1});
    auto fc2_b = load_tensor(dir, prefix + ".fc2.bias", {channels});

    se.fc1_w.assign(fc1_w.data.begin(), fc1_w.data.end());
    se.fc1_b.assign(fc1_b.data.begin(), fc1_b.data.end());
    se.fc2_w.assign(fc2_w.data.begin(), fc2_w.data.end());
    se.fc2_b.assign(fc2_b.data.begin(), fc2_b.data.end());

    return se;
}

RepVIT::ChannelMixer RepVIT::load_channel_mixer(const std::string& dir, const std::string& prefix,
                                                  int in_c, int expand_c) {
    ChannelMixer cm;
    cm.conv1 = load_conv_bn(dir, prefix + ".conv1", in_c, expand_c, 1, 1, 1);
    cm.conv2 = load_conv_bn(dir, prefix + ".conv2", expand_c, in_c, 1, 1, 1);
    return cm;
}

RepVIT::Block RepVIT::load_block(const std::string& dir, const std::string& prefix,
                                  int channels, bool has_se, int se_reduced) {
    Block blk;
    blk.token_mixer = load_token_mixer(dir, prefix + ".token_mixer", channels);
    blk.has_se = has_se;
    if (has_se) {
        blk.se = load_se(dir, prefix + ".se", channels, se_reduced);
    }
    blk.channel_mixer = load_channel_mixer(dir, prefix + ".channel_mixer", channels, channels * 2);
    return blk;
}

RepVIT::Downsample RepVIT::load_downsample(const std::string& dir, const std::string& prefix,
                                             int in_c, int out_c) {
    Downsample ds;
    ds.pre_block = load_block(dir, prefix + ".pre_block", in_c, false, 0);
    ds.spatial_dw = load_conv_bn(dir, prefix + ".spatial_downsample", in_c, in_c, 3, 2, in_c);
    ds.channel_pw = load_conv_bn(dir, prefix + ".channel_downsample", in_c, out_c, 1, 1, 1);
    ds.ffn = load_channel_mixer(dir, prefix + ".ffn", out_c, out_c * 2);
    return ds;
}

void RepVIT::load_weights(const std::string& dir) {
    std::cout << "Loading RepVIT weights from " << dir << "..." << std::endl;

    // Stem
    stem_conv1 = load_conv_bn(dir, "stem.conv1", 3, 28, 3, 2, 1);
    stem_conv2 = load_conv_bn(dir, "stem.conv2", 28, 56, 3, 2, 1);

    // Stage 0: 56ch, 56x56, 2 blocks, SE on block 0
    stages[0].has_downsample = false;
    stages[0].blocks.push_back(load_block(dir, "stages.0.blocks.0", 56, true, 16));
    stages[0].blocks.push_back(load_block(dir, "stages.0.blocks.1", 56, false, 0));

    // Stage 1: 112ch, 28x28, downsample + 2 blocks, SE on block 0
    stages[1].has_downsample = true;
    stages[1].downsample = load_downsample(dir, "stages.1.downsample", 56, 112);
    stages[1].blocks.push_back(load_block(dir, "stages.1.blocks.0", 112, true, 32));
    stages[1].blocks.push_back(load_block(dir, "stages.1.blocks.1", 112, false, 0));

    // Stage 2: 224ch, 14x14, downsample + 14 blocks, SE on even blocks
    stages[2].has_downsample = true;
    stages[2].downsample = load_downsample(dir, "stages.2.downsample", 112, 224);
    for (int i = 0; i < 14; i++) {
        bool has_se = (i % 2 == 0);
        stages[2].blocks.push_back(
            load_block(dir, "stages.2.blocks." + std::to_string(i), 224, has_se, 56));
    }

    // Stage 3: 448ch, 7x7, downsample + 2 blocks, SE on block 0
    stages[3].has_downsample = true;
    stages[3].downsample = load_downsample(dir, "stages.3.downsample", 224, 448);
    stages[3].blocks.push_back(load_block(dir, "stages.3.blocks.0", 448, true, 112));
    stages[3].blocks.push_back(load_block(dir, "stages.3.blocks.1", 448, false, 0));

    // Head
    auto h_bn_w = load_tensor(dir, "head.head.bn.weight", {448});
    auto h_bn_b = load_tensor(dir, "head.head.bn.bias", {448});
    auto h_bn_m = load_tensor(dir, "head.head.bn.running_mean", {448});
    auto h_bn_v = load_tensor(dir, "head.head.bn.running_var", {448});
    auto h_lw = load_tensor(dir, "head.head.l.weight", {1000, 448});
    auto h_lb = load_tensor(dir, "head.head.l.bias", {1000});

    head.bn_w.assign(h_bn_w.data.begin(), h_bn_w.data.end());
    head.bn_b.assign(h_bn_b.data.begin(), h_bn_b.data.end());
    head.bn_mean.assign(h_bn_m.data.begin(), h_bn_m.data.end());
    head.bn_var.assign(h_bn_v.data.begin(), h_bn_v.data.end());
    head.linear_w.assign(h_lw.data.begin(), h_lw.data.end());
    head.linear_b.assign(h_lb.data.begin(), h_lb.data.end());

    auto hd_bn_w = load_tensor(dir, "head.head_dist.bn.weight", {448});
    auto hd_bn_b = load_tensor(dir, "head.head_dist.bn.bias", {448});
    auto hd_bn_m = load_tensor(dir, "head.head_dist.bn.running_mean", {448});
    auto hd_bn_v = load_tensor(dir, "head.head_dist.bn.running_var", {448});
    auto hd_lw = load_tensor(dir, "head.head_dist.l.weight", {1000, 448});
    auto hd_lb = load_tensor(dir, "head.head_dist.l.bias", {1000});

    head.dist_bn_w.assign(hd_bn_w.data.begin(), hd_bn_w.data.end());
    head.dist_bn_b.assign(hd_bn_b.data.begin(), hd_bn_b.data.end());
    head.dist_bn_mean.assign(hd_bn_m.data.begin(), hd_bn_m.data.end());
    head.dist_bn_var.assign(hd_bn_v.data.begin(), hd_bn_v.data.end());
    head.dist_linear_w.assign(hd_lw.data.begin(), hd_lw.data.end());
    head.dist_linear_b.assign(hd_lb.data.begin(), hd_lb.data.end());

    // Allocate working buffers (max: stage3 expanded = 896*7*7)
    size_t max_buf = 896 * 14 * 14;
    buf1.resize(max_buf);
    buf2.resize(max_buf);
    buf3.resize(max_buf);
    se_buf.resize(1024);

    std::cout << "Weights loaded successfully." << std::endl;
}

// ============================================================
// Inference
// ============================================================

void RepVIT::run_se(SE& se, float* x, int c, int h, int w) {
    int hw = h * w;
    // Global average pooling
    global_avg_pool(x, se_buf.data(), c, h, w);
    // FC1 + ReLU
    std::vector<float> fc1_out(se.reduced);
    linear(se_buf.data(), se.fc1_w.data(), se.fc1_b.data(), fc1_out.data(), c, se.reduced);
    relu_inplace(fc1_out.data(), se.reduced);
    // FC2 + Sigmoid
    linear(fc1_out.data(), se.fc2_w.data(), se.fc2_b.data(), se_buf.data(), se.reduced, c);
    sigmoid_inplace(se_buf.data(), c);
    // Broadcast multiply
    broadcast_mul(x, se_buf.data(), c, hw);
}

void RepVIT::run_channel_mixer(ChannelMixer& cm, const float* x, float* out, int c, int h, int w) {
    int expand_c = cm.conv1.out_c;
    // Conv1: expand (with fused BN)
    conv1x1(x, c, h, w, cm.conv1.weight.data(), cm.conv1.bias.data(), buf3.data(), expand_c);
    // GELU
    gelu_inplace(buf3.data(), expand_c * h * w);
    // Conv2: project back (with fused BN)
    conv1x1(buf3.data(), expand_c, h, w, cm.conv2.weight.data(), cm.conv2.bias.data(), out, c);
}

// Apply 2D batch norm on [C, H, W] data
static void batchnorm2d(float* data, int c, int h, int w,
    const float* weight, const float* bias,
    const float* mean, const float* var, float eps = 1e-5f)
{
    int hw = h * w;
    for (int ci = 0; ci < c; ci++) {
        float scale = weight[ci] / std::sqrt(var[ci] + eps);
        float offset = bias[ci] - scale * mean[ci];
        float* ch = data + ci * hw;
        for (int i = 0; i < hw; i++) {
            ch[i] = ch[i] * scale + offset;
        }
    }
}

void RepVIT::run_block(Block& blk, float* x, int c, int h, int w) {
    int hw = h * w;
    int size = c * hw;
    auto& tm = blk.token_mixer;

    // Token mixer: three parallel branches on x, then sum, then BN
    // Branch 1: DW conv 3x3 + fused BN -> buf1
    dwconv3x3(x, c, h, w, tm.dw_conv.weight.data(),
              tm.dw_conv.bias.data(), buf1.data(), h, w, 1, 1);

    // Branch 2: PW 1x1 (depthwise scaling with bias) -> buf2
    dwconv1x1(x, c, h, w, tm.pw_weight.data(), tm.pw_bias.data(), buf2.data());

    // Sum: buf1 + buf2 + x -> buf1
    for (int i = 0; i < size; i++) {
        buf1[i] = buf1[i] + buf2[i] + x[i];
    }

    // BN on the summed result (token_mixer.bn)
    batchnorm2d(buf1.data(), c, h, w,
                tm.post_bn_w.data(), tm.post_bn_b.data(),
                tm.post_bn_mean.data(), tm.post_bn_var.data());

    // SE (if present) - applied to buf1
    if (blk.has_se) {
        run_se(blk.se, buf1.data(), c, h, w);
    }

    // Channel mixer with residual from buf1 (after SE)
    // cm_out = channel_mixer(buf1)
    // result = buf1 + cm_out
    run_channel_mixer(blk.channel_mixer, buf1.data(), x, c, h, w);
    // x now has cm_out; add buf1 as residual
    add_inplace(x, buf1.data(), size);
}

void RepVIT::forward(const float* input, float* output) {
    // Stem: conv1 (3->28, stride 2, 224->112) + GELU
    int h = 112, w = 112;
    std::vector<float> stem1(28 * h * w);
    conv2d(input, 3, 224, 224, stem_conv1.weight.data(), stem_conv1.bias.data(),
           stem1.data(), 28, h, w, 3, 3, 2, 1, 1);
    gelu_inplace(stem1.data(), 28 * h * w);

    // Stem: conv2 (28->56, stride 2, 112->56) - no activation
    h = 56; w = 56;
    std::vector<float> feat(56 * h * w);
    conv2d(stem1.data(), 28, 112, 112, stem_conv2.weight.data(), stem_conv2.bias.data(),
           feat.data(), 56, h, w, 3, 3, 2, 1, 1);

    int c = 56;

    // Stage 0: 2 blocks at 56ch, 56x56
    for (auto& blk : stages[0].blocks) {
        run_block(blk, feat.data(), c, h, w);
    }

    // Stages 1-3
    for (int s = 1; s <= 3; s++) {
        auto& stage = stages[s];
        if (stage.has_downsample) {
            auto& ds = stage.downsample;
            // Pre-block
            run_block(ds.pre_block, feat.data(), c, h, w);

            // Spatial downsample: DW conv stride=2 (with fused BN)
            int new_h = h / 2, new_w = w / 2;
            std::vector<float> down(c * new_h * new_w);
            dwconv3x3(feat.data(), c, h, w, ds.spatial_dw.weight.data(),
                      ds.spatial_dw.bias.data(), down.data(), new_h, new_w, 2, 1);

            // Channel downsample: 1x1 conv (with fused BN)
            int new_c = ds.channel_pw.out_c;
            std::vector<float> new_feat(new_c * new_h * new_w);
            conv1x1(down.data(), c, new_h, new_w, ds.channel_pw.weight.data(),
                    ds.channel_pw.bias.data(), new_feat.data(), new_c);

            // FFN with residual
            int ffn_size = new_c * new_h * new_w;
            std::vector<float> ffn_residual(new_feat.begin(), new_feat.end());
            run_channel_mixer(ds.ffn, new_feat.data(), feat.data(), new_c, new_h, new_w);
            // feat now has ffn output; we need new_feat + feat -> new_feat
            feat.resize(ffn_size);
            for (int i = 0; i < ffn_size; i++) {
                feat[i] = ffn_residual[i] + feat[i];  // residual + ffn_out
            }

            h = new_h; w = new_w; c = new_c;
        }

        for (auto& blk : stage.blocks) {
            run_block(blk, feat.data(), c, h, w);
        }
    }

    // Head: global avg pool -> dual head (BN -> Linear) averaged
    std::vector<float> pooled(c);
    global_avg_pool(feat.data(), pooled.data(), c, h, w);

    // Head 1: BN1d -> Linear
    std::vector<float> head_feat(pooled.begin(), pooled.end());
    batchnorm1d(head_feat.data(), c, head.bn_w.data(), head.bn_b.data(),
                head.bn_mean.data(), head.bn_var.data());
    std::vector<float> logits1(1000);
    linear(head_feat.data(), head.linear_w.data(), head.linear_b.data(), logits1.data(), c, 1000);

    // Head dist: BN1d -> Linear
    std::vector<float> dist_feat(pooled.begin(), pooled.end());
    batchnorm1d(dist_feat.data(), c, head.dist_bn_w.data(), head.dist_bn_b.data(),
                head.dist_bn_mean.data(), head.dist_bn_var.data());
    std::vector<float> logits2(1000);
    linear(dist_feat.data(), head.dist_linear_w.data(), head.dist_linear_b.data(), logits2.data(), c, 1000);

    // Average
    for (int i = 0; i < 1000; i++) {
        output[i] = (logits1[i] + logits2[i]) / 2.0f;
    }
}
