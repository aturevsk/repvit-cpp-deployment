#!/usr/bin/env python3
"""Export RepVIT model weights to binary format and generate reference outputs."""
import torch
import numpy as np
import struct
import os
import json

def main():
    model = torch.export.load('repvit.pt2')
    gm = model.module()

    weights_dir = 'repvit_deploy/weights'
    ref_dir = 'repvit_deploy/reference'

    # === Export all parameters and buffers ===
    param_info = {}
    for name, param in gm.named_parameters():
        fname = name.replace('.', '_') + '.bin'
        data = param.detach().cpu().float().numpy()
        data.tofile(os.path.join(weights_dir, fname))
        param_info[name] = {'shape': list(data.shape), 'file': fname, 'dtype': 'float32'}

    for name, buf in gm.named_buffers():
        fname = name.replace('.', '_') + '.bin'
        data = buf.detach().cpu().float().numpy()
        data.tofile(os.path.join(weights_dir, fname))
        param_info[name] = {'shape': list(data.shape), 'file': fname, 'dtype': 'float32'}

    with open(os.path.join(weights_dir, 'manifest.json'), 'w') as f:
        json.dump(param_info, f, indent=2)

    print(f"Exported {len(param_info)} weight tensors")

    # === Generate reference inputs and outputs ===
    # Use a deterministic random input
    torch.manual_seed(42)
    x = torch.randn(1, 3, 224, 224)
    x.numpy().tofile(os.path.join(ref_dir, 'input.bin'))

    with torch.no_grad():
        y = gm(x)
    y_np = y.detach().cpu().numpy()
    y_np.tofile(os.path.join(ref_dir, 'output.bin'))

    # Save top-5 predictions
    probs = torch.softmax(y, dim=1)
    top5_vals, top5_idx = probs.topk(5, dim=1)
    print(f"Input shape: {list(x.shape)}")
    print(f"Output shape: {list(y_np.shape)}")
    print(f"Output range: [{y_np.min():.4f}, {y_np.max():.4f}]")
    print(f"Top-5 class indices: {top5_idx[0].tolist()}")
    print(f"Top-5 probabilities: {[f'{v:.4f}' for v in top5_vals[0].tolist()]}")

    # Save reference info
    ref_info = {
        'input_shape': [1, 3, 224, 224],
        'output_shape': [1, 1000],
        'top5_indices': top5_idx[0].tolist(),
        'top5_probs': top5_vals[0].tolist(),
        'output_min': float(y_np.min()),
        'output_max': float(y_np.max()),
        'output_mean': float(y_np.mean()),
    }
    with open(os.path.join(ref_dir, 'reference.json'), 'w') as f:
        json.dump(ref_info, f, indent=2)

    # === Also export the full computation graph for verification ===
    # Track intermediate shapes for documentation
    arch_info = {
        'model_name': 'RepVIT-M1.5',
        'total_params': sum(p.numel() for p in gm.parameters()),
        'stages': [
            {'name': 'stem', 'channels': [3, 28, 56], 'spatial': [224, 112, 56]},
            {'name': 'stage0', 'channels': 56, 'spatial': 56, 'blocks': 2, 'se_blocks': [0]},
            {'name': 'stage1', 'channels': 112, 'spatial': 28, 'blocks': 2, 'se_blocks': [0]},
            {'name': 'stage2', 'channels': 224, 'spatial': 14, 'blocks': 14, 'se_blocks': [0, 2, 4, 6, 8, 10, 12]},
            {'name': 'stage3', 'channels': 448, 'spatial': 7, 'blocks': 2, 'se_blocks': [0]},
        ],
        'head': {'type': 'dual_head_avg', 'in_features': 448, 'out_features': 1000},
    }
    with open(os.path.join(ref_dir, 'architecture.json'), 'w') as f:
        json.dump(arch_info, f, indent=2)

    print("\nDone! Weights and references exported.")

if __name__ == '__main__':
    main()
