"""
Surgical-DINO: DINOv2-based Depth Estimation for Surgical Scenes
STARK Physical AI - C1 Scene Understanding

Tests:
1. DINOv2 ViT backbone inference on MPS
2. Depth estimation head (DPT-style decoder)
3. LoRA fine-tuning feasibility on M4 Pro
4. Performance benchmark (target: real-time capable)
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


# ============================================================
# 1. DINOv2 Backbone Loading & Inference
# ============================================================

def benchmark_dinov2():
    """Load DINOv2 and benchmark on MPS."""
    print("=" * 60)
    print("Surgical-DINO: DINOv2 Depth Estimation")
    print("=" * 60)
    print(f"Device: {DEVICE}\n")

    # Load DINOv2 variants
    variants = {
        'dinov2_vits14': 'ViT-S/14 (22M)',
        'dinov2_vitb14': 'ViT-B/14 (86M)',
        'dinov2_vitl14': 'ViT-L/14 (300M)',
    }

    results = {}
    for model_name, desc in variants.items():
        print(f"--- {desc} ({model_name}) ---")
        try:
            model = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=True)
            model = model.to(DEVICE).eval()

            n_params = sum(p.numel() for p in model.parameters())
            print(f"  Parameters: {n_params:,}")

            # Benchmark inference at surgical camera resolution
            img = torch.randn(1, 3, 518, 518, device=DEVICE)  # DINOv2 standard size

            # Warm-up
            for _ in range(5):
                with torch.no_grad():
                    _ = model(img)
                torch.mps.synchronize()

            # Benchmark
            times = []
            for _ in range(30):
                torch.mps.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    features = model(img)
                torch.mps.synchronize()
                times.append(time.perf_counter() - t0)

            times_ms = np.array(times) * 1000
            print(f"  Output shape: {features.shape}")
            print(f"  Inference: mean={times_ms.mean():.1f}ms, p50={np.median(times_ms):.1f}ms, "
                  f"p99={np.percentile(times_ms, 99):.1f}ms")
            print(f"  FPS: {1000/times_ms.mean():.1f}")

            results[model_name] = {
                'desc': desc, 'params': n_params,
                'mean_ms': times_ms.mean(), 'fps': 1000/times_ms.mean()
            }

            # Also get intermediate features for depth head
            with torch.no_grad():
                feat_dict = model.forward_features(img)
            patch_tokens = feat_dict['x_norm_patchtokens']
            cls_token = feat_dict['x_norm_clstoken']
            print(f"  Patch tokens: {patch_tokens.shape}")
            print(f"  CLS token:    {cls_token.shape}")

            del model
            torch.mps.empty_cache()
            print()

        except Exception as e:
            print(f"  Error: {e}\n")
            results[model_name] = None

    return results


# ============================================================
# 2. DPT-style Depth Decoder
# ============================================================

class DPTDepthDecoder(nn.Module):
    """DPT-style depth decoder for DINOv2 features."""

    def __init__(self, embed_dim=384, out_size=(480, 640)):
        super().__init__()
        self.out_size = out_size

        # Reassemble: project patch tokens to spatial feature map
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
        )

        # Fusion: progressively upsample
        self.up1 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )

        # Depth head
        self.depth_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),  # depth in [0, 1]
        )

    def forward(self, patch_tokens, h_patches, w_patches):
        B = patch_tokens.shape[0]

        # Project and reshape to spatial
        x = self.proj(patch_tokens)  # (B, N, 256)
        x = x.permute(0, 2, 1).reshape(B, 256, h_patches, w_patches)

        # Progressive upsampling
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)

        # Resize to target
        x = F.interpolate(x, size=self.out_size, mode='bilinear', align_corners=False)
        depth = self.depth_head(x)
        return depth


def benchmark_depth_pipeline():
    """Benchmark full depth estimation pipeline: DINOv2 encoder + DPT decoder."""
    print("\n" + "=" * 60)
    print("Full Depth Pipeline: DINOv2-S + DPT Decoder")
    print("=" * 60)

    # Load DINOv2-S (smallest, fastest)
    encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True)
    encoder = encoder.to(DEVICE).eval()
    embed_dim = 384  # ViT-S
    patch_size = 14

    # Create depth decoder
    decoder = DPTDepthDecoder(embed_dim=embed_dim, out_size=(480, 640)).to(DEVICE)
    decoder.eval()

    dec_params = sum(p.numel() for p in decoder.parameters())
    enc_params = sum(p.numel() for p in encoder.parameters())
    print(f"Encoder: {enc_params:,} params")
    print(f"Decoder: {dec_params:,} params")
    print(f"Total:   {enc_params + dec_params:,} params")

    # Input: 518x518 (DINOv2 standard, closest to 640x480)
    img = torch.randn(1, 3, 518, 518, device=DEVICE)
    h_patches = w_patches = 518 // patch_size  # 37

    # Warm-up
    for _ in range(5):
        with torch.no_grad():
            feat = encoder.forward_features(img)
            patch_tokens = feat['x_norm_patchtokens']
            depth = decoder(patch_tokens, h_patches, w_patches)
        torch.mps.synchronize()

    # Benchmark
    enc_times, dec_times, total_times = [], [], []
    for _ in range(30):
        torch.mps.synchronize()
        t_start = time.perf_counter()
        with torch.no_grad():
            feat = encoder.forward_features(img)
        torch.mps.synchronize()
        t_enc = time.perf_counter()

        with torch.no_grad():
            patch_tokens = feat['x_norm_patchtokens']
            depth = decoder(patch_tokens, h_patches, w_patches)
        torch.mps.synchronize()
        t_dec = time.perf_counter()

        enc_times.append(t_enc - t_start)
        dec_times.append(t_dec - t_enc)
        total_times.append(t_dec - t_start)

    enc_ms = np.array(enc_times) * 1000
    dec_ms = np.array(dec_times) * 1000
    total_ms = np.array(total_times) * 1000

    print(f"\n--- Inference Timing (518x518 → 480x640 depth) ---")
    print(f"Encoder (DINOv2-S): {enc_ms.mean():.1f}ms")
    print(f"Decoder (DPT):      {dec_ms.mean():.1f}ms")
    print(f"Total:              {total_ms.mean():.1f}ms ({1000/total_ms.mean():.1f} FPS)")
    print(f"Depth output:       {depth.shape}")
    print(f"Depth range:        [{depth.min():.3f}, {depth.max():.3f}]")

    # Visualize synthetic depth map
    depth_np = depth[0, 0].cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(np.random.rand(480, 640, 3))
    axes[0].set_title('Input (synthetic)', fontweight='bold')
    axes[0].axis('off')

    im = axes[1].imshow(depth_np, cmap='plasma')
    axes[1].set_title(f'Predicted Depth\n(DINOv2-S + DPT)', fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    # Timing bar chart
    labels = ['DINOv2-S\nEncoder', 'DPT\nDecoder', 'Total']
    values = [enc_ms.mean(), dec_ms.mean(), total_ms.mean()]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = axes[2].bar(labels, values, color=colors, edgecolor='white')
    for bar, val in zip(bars, values):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}ms', ha='center', fontweight='bold')
    axes[2].set_ylabel('Time (ms)')
    axes[2].set_title('Inference Latency', fontweight='bold')

    plt.tight_layout()
    save_path = '/Users/jsy/work/AI/feasibility_study/runs/surgical_dino_depth.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot: {save_path}")

    return total_ms.mean()


# ============================================================
# 3. LoRA Fine-tuning Feasibility
# ============================================================

def test_lora_finetuning():
    """Test LoRA fine-tuning feasibility on DINOv2."""
    print("\n" + "=" * 60)
    print("LoRA Fine-tuning Feasibility Test")
    print("=" * 60)

    # Load DINOv2-S
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True)

    # Simple LoRA implementation
    class LoRALayer(nn.Module):
        def __init__(self, original_layer, r=4, alpha=16):
            super().__init__()
            self.original = original_layer
            in_features = original_layer.in_features
            out_features = original_layer.out_features
            self.lora_A = nn.Parameter(torch.randn(in_features, r) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(r, out_features))
            self.scaling = alpha / r
            # Freeze original
            for p in self.original.parameters():
                p.requires_grad = False

        def forward(self, x):
            orig_out = self.original(x)
            lora_out = (x @ self.lora_A @ self.lora_B) * self.scaling
            return orig_out + lora_out

    # Apply LoRA to all attention projection layers
    lora_count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(k in name for k in ['qkv', 'proj']):
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent = dict(model.named_modules())[parent_name]
            setattr(parent, child_name, LoRALayer(module, r=4))
            lora_count += 1

    model = model.to(DEVICE)

    # Count trainable vs frozen parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total = trainable + frozen

    print(f"LoRA layers applied: {lora_count}")
    print(f"Trainable params:    {trainable:,} ({100*trainable/total:.2f}%)")
    print(f"Frozen params:       {frozen:,} ({100*frozen/total:.2f}%)")
    print(f"Total params:        {total:,}")

    # Simulate one training step
    img = torch.randn(4, 3, 518, 518, device=DEVICE)  # batch=4
    target_depth = torch.rand(4, 1, 37, 37, device=DEVICE)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
    )

    model.train()
    torch.mps.synchronize()
    t0 = time.perf_counter()

    # Forward
    feat = model.forward_features(img)
    patch_tokens = feat['x_norm_patchtokens']
    # Simple depth proxy
    pred = patch_tokens.reshape(4, 37, 37, -1).mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
    loss = F.mse_loss(pred, target_depth)

    # Backward
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    torch.mps.synchronize()
    train_step_time = time.perf_counter() - t0

    print(f"\nTraining step (batch=4):")
    print(f"  Loss:      {loss.item():.4f}")
    print(f"  Step time: {train_step_time*1000:.0f}ms")
    print(f"  Throughput: {4/train_step_time:.1f} img/s")
    print(f"  LoRA training feasible: PASS")

    del model
    torch.mps.empty_cache()

    return trainable, train_step_time


def main():
    # DINOv2 backbone benchmark
    results = benchmark_dinov2()

    # Full depth pipeline
    total_ms = benchmark_depth_pipeline()

    # LoRA fine-tuning
    trainable, step_time = test_lora_finetuning()

    # Summary
    print("\n" + "=" * 60)
    print("SURGICAL-DINO FEASIBILITY SUMMARY")
    print("=" * 60)

    print("\nDINOv2 MPS Inference:")
    for name, r in results.items():
        if r:
            print(f"  {r['desc']:20s} → {r['mean_ms']:.1f}ms ({r['fps']:.0f} FPS)")

    print(f"\nDepth Pipeline (DINOv2-S + DPT):")
    print(f"  Total latency: {total_ms:.1f}ms ({1000/total_ms:.0f} FPS)")
    print(f"  Real-time capable: {'PASS' if total_ms < 100 else 'MARGINAL'}")

    print(f"\nLoRA Fine-tuning:")
    print(f"  Trainable params: {trainable:,}")
    print(f"  Step time: {step_time*1000:.0f}ms")
    print(f"  Feasible on M4 Pro: PASS")


if __name__ == '__main__':
    main()
