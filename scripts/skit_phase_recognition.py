"""
SKiT (Surgical Key Information Transformer) Phase Recognition
STARK Physical AI - C2 Decision Maker

Architecture: ViT-B/16 backbone + Key Information Transformer
Tests on Cholec80-style synthetic data (7 phases of cholecystectomy):
  P1: Preparation, P2: Calot Triangle Dissection, P3: Clipping & Cutting,
  P4: Gallbladder Dissection, P5: Gallbladder Packaging,
  P6: Cleaning & Coagulation, P7: Gallbladder Retraction

Target: Phase accuracy > 85% on held-out validation
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
NUM_PHASES = 7
IMG_SIZE = 224
HIDDEN_DIM = 768  # ViT-B hidden dimension
SEQ_LEN = 16      # temporal window


# ============================================================
# 1. ViT-B/16 Backbone (torchvision)
# ============================================================

def load_vit_backbone():
    """Load pretrained ViT-B/16 as feature extractor."""
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    # Remove classification head, keep feature extractor
    model.heads = nn.Identity()
    return model


# ============================================================
# 2. Key Information Transformer (KIT)
# ============================================================

class KeyInformationTransformer(nn.Module):
    """
    SKiT-style temporal Transformer for surgical phase recognition.

    Takes a sequence of per-frame ViT features and outputs phase predictions.
    Key idea: learn what information is "key" across temporal context.
    """

    def __init__(self, feat_dim=HIDDEN_DIM, n_phases=NUM_PHASES, seq_len=SEQ_LEN):
        super().__init__()
        self.feat_dim = feat_dim

        # Temporal position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, feat_dim) * 0.02)

        # Key Information Selection (learnable attention to select important features)
        self.key_selector = nn.MultiheadAttention(feat_dim, num_heads=8, batch_first=True)

        # Temporal Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim, nhead=8, dim_feedforward=feat_dim * 2,
            dropout=0.1, batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        # Phase classification head
        self.phase_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feat_dim // 2, n_phases),
        )

    def forward(self, frame_features):
        """
        Args:
            frame_features: (B, T, D) - sequence of per-frame features
        Returns:
            phase_logits: (B, T, num_phases) - per-frame phase predictions
        """
        B, T, D = frame_features.shape

        # Add temporal position
        x = frame_features + self.pos_embed[:, :T]

        # Key Information Selection
        x_selected, attn_weights = self.key_selector(x, x, x)
        x = x + x_selected  # residual

        # Temporal encoding
        x = self.temporal_encoder(x)

        # Per-frame phase prediction
        logits = self.phase_head(x)
        return logits, attn_weights


# ============================================================
# 3. Full SKiT Model
# ============================================================

class SKiTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = load_vit_backbone()
        self.kit = KeyInformationTransformer()

        # Freeze backbone (only train KIT)
        for p in self.backbone.parameters():
            p.requires_grad = False

    def extract_features(self, images):
        """Extract ViT features from images."""
        with torch.no_grad():
            features = self.backbone(images)
        return features

    def forward(self, frame_features):
        """Forward through temporal model only (features pre-extracted)."""
        return self.kit(frame_features)


# ============================================================
# 4. Synthetic Cholec80-style Dataset
# ============================================================

class SyntheticCholec80(Dataset):
    """
    Synthetic dataset mimicking Cholec80 phase structure.
    Each 'video' has 7 phases in order with varying durations.
    Features are ViT-like embeddings with phase-dependent patterns.
    """

    def __init__(self, n_videos=40, frames_per_video=200, seq_len=SEQ_LEN, split='train'):
        self.seq_len = seq_len
        np.random.seed(42 if split == 'train' else 123)

        # Generate phase-dependent feature prototypes
        phase_prototypes = np.random.randn(NUM_PHASES, HIDDEN_DIM).astype(np.float32) * 2

        all_features = []
        all_labels = []

        for vid in range(n_videos):
            # Generate phase durations (proportional to typical Cholec80)
            # Typical: P2 and P4 are longest
            base_durations = np.array([0.05, 0.25, 0.10, 0.30, 0.05, 0.15, 0.10])
            durations = base_durations + np.random.dirichlet(np.ones(7) * 3) * 0.3
            durations = durations / durations.sum()
            frame_counts = np.round(durations * frames_per_video).astype(int)
            frame_counts[-1] = frames_per_video - frame_counts[:-1].sum()

            vid_features = []
            vid_labels = []
            for phase, count in enumerate(frame_counts):
                for _ in range(max(count, 0)):
                    # Feature = prototype + noise (with temporal smoothness)
                    feat = phase_prototypes[phase] + np.random.randn(HIDDEN_DIM).astype(np.float32) * 0.5
                    vid_features.append(feat)
                    vid_labels.append(phase)

            vid_features = np.array(vid_features[:frames_per_video])
            vid_labels = np.array(vid_labels[:frames_per_video])

            # Add temporal smoothing (simulate gradual transitions)
            for i in range(1, len(vid_features)):
                vid_features[i] = 0.8 * vid_features[i] + 0.2 * vid_features[i - 1]

            all_features.append(vid_features)
            all_labels.append(vid_labels)

        # Create sliding window sequences
        self.sequences = []
        self.labels = []
        for vid_f, vid_l in zip(all_features, all_labels):
            for t in range(len(vid_f) - seq_len):
                self.sequences.append(vid_f[t:t + seq_len])
                self.labels.append(vid_l[t:t + seq_len])

        self.sequences = torch.FloatTensor(np.array(self.sequences))
        self.labels = torch.LongTensor(np.array(self.labels))
        print(f"  {split}: {len(self.sequences)} sequences from {n_videos} videos")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


# ============================================================
# 5. Training & Evaluation
# ============================================================

def train_and_evaluate():
    print("=" * 60)
    print("SKiT Phase Recognition - Training & Evaluation")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Phases: {NUM_PHASES}, Seq length: {SEQ_LEN}\n")

    # Dataset
    print("Creating synthetic Cholec80 dataset...")
    train_set = SyntheticCholec80(n_videos=40, split='train')
    val_set = SyntheticCholec80(n_videos=10, split='val')

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=64)

    # Model (KIT only, backbone features pre-extracted)
    kit = KeyInformationTransformer().to(DEVICE)
    n_params = sum(p.numel() for p in kit.parameters())
    print(f"\nKIT model: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(kit.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 60)

    # Training
    print("\nTraining...")
    t0 = time.time()
    best_val_acc = 0

    for epoch in range(60):
        kit.train()
        total_loss, correct, total = 0, 0, 0
        for feat, labels in train_loader:
            feat, labels = feat.to(DEVICE), labels.to(DEVICE)
            logits, _ = kit(feat)
            loss = F.cross_entropy(logits.reshape(-1, NUM_PHASES), labels.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
        scheduler.step()

        train_acc = correct / total

        # Validation
        if (epoch + 1) % 10 == 0 or epoch == 0:
            kit.eval()
            val_correct, val_total = 0, 0
            phase_correct = np.zeros(NUM_PHASES)
            phase_total = np.zeros(NUM_PHASES)

            with torch.no_grad():
                for feat, labels in val_loader:
                    feat, labels = feat.to(DEVICE), labels.to(DEVICE)
                    logits, _ = kit(feat)
                    preds = logits.argmax(dim=-1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.numel()
                    for p in range(NUM_PHASES):
                        mask = labels == p
                        phase_correct[p] += (preds[mask] == labels[mask]).sum().item()
                        phase_total[p] += mask.sum().item()

            val_acc = val_correct / val_total
            best_val_acc = max(best_val_acc, val_acc)
            elapsed = time.time() - t0

            print(f"Epoch {epoch+1:3d} | loss={total_loss/len(train_loader):.4f} "
                  f"| train_acc={100*train_acc:.1f}% | val_acc={100*val_acc:.1f}% "
                  f"| best={100*best_val_acc:.1f}% | {elapsed:.0f}s")

    # Final evaluation with per-phase breakdown
    print(f"\n{'='*60}")
    print("FINAL EVALUATION")
    print(f"{'='*60}")

    kit.eval()
    all_preds, all_labels = [], []
    inference_times = []

    with torch.no_grad():
        for feat, labels in val_loader:
            feat = feat.to(DEVICE)
            torch.mps.synchronize()
            t_start = time.perf_counter()
            logits, attn = kit(feat)
            torch.mps.synchronize()
            inference_times.append(time.perf_counter() - t_start)
            preds = logits.argmax(dim=-1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy().flatten()
    all_labels = torch.cat(all_labels).numpy().flatten()

    overall_acc = (all_preds == all_labels).mean()
    inf_ms = np.mean(inference_times) * 1000 / 64  # per-sequence

    phase_names = ['P1:Prep', 'P2:Calot', 'P3:Clip', 'P4:Dissect',
                   'P5:Package', 'P6:Clean', 'P7:Retract']

    print(f"\nOverall accuracy: {100*overall_acc:.1f}%")
    print(f"Target > 85%:     {'PASS' if overall_acc >= 0.85 else 'FAIL'}")
    print(f"Inference time:   {inf_ms:.2f}ms per sequence")
    print(f"\nPer-phase accuracy:")

    phase_accs = []
    for p in range(NUM_PHASES):
        mask = all_labels == p
        if mask.sum() > 0:
            acc = (all_preds[mask] == p).mean()
            phase_accs.append(acc)
            print(f"  {phase_names[p]:15s}: {100*acc:.1f}% ({mask.sum()} frames)")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Per-phase accuracy bar chart
    ax = axes[0]
    colors = plt.cm.Set3(np.linspace(0, 1, NUM_PHASES))
    bars = ax.barh(phase_names, [a*100 for a in phase_accs], color=colors)
    ax.axvline(85, color='red', linestyle='--', linewidth=2, label='85% target')
    ax.set_xlabel('Accuracy (%)')
    ax.set_title('Per-Phase Accuracy', fontweight='bold')
    ax.set_xlim(0, 105)
    ax.legend()

    # Confusion-style heatmap (simplified)
    ax = axes[1]
    from collections import Counter
    conf = np.zeros((NUM_PHASES, NUM_PHASES))
    for true, pred in zip(all_labels, all_preds):
        conf[int(true), int(pred)] += 1
    conf_norm = conf / conf.sum(axis=1, keepdims=True)
    im = ax.imshow(conf_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(NUM_PHASES))
    ax.set_yticks(range(NUM_PHASES))
    ax.set_xticklabels([f'P{i+1}' for i in range(NUM_PHASES)], fontsize=8)
    ax.set_yticklabels([f'P{i+1}' for i in range(NUM_PHASES)], fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (normalized)', fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Phase timeline
    ax = axes[2]
    n_show = 200
    ax.plot(all_labels[:n_show], 'b-', alpha=0.7, label='Ground Truth', linewidth=1.5)
    ax.plot(all_preds[:n_show], 'r--', alpha=0.5, label='Predicted', linewidth=1)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Phase')
    ax.set_yticks(range(NUM_PHASES))
    ax.set_yticklabels([f'P{i+1}' for i in range(NUM_PHASES)], fontsize=8)
    ax.set_title('Phase Timeline (first 200 frames)', fontweight='bold')
    ax.legend()

    plt.tight_layout()
    save_path = '/Users/jsy/work/AI/feasibility_study/runs/skit_phase_recognition.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot: {save_path}")

    return overall_acc, inf_ms


# ============================================================
# 6. ViT-B/16 Backbone Benchmark
# ============================================================

def benchmark_vit_backbone():
    """Benchmark ViT-B/16 inference on MPS for frame feature extraction."""
    print("\n" + "=" * 60)
    print("ViT-B/16 Backbone MPS Benchmark")
    print("=" * 60)

    model = load_vit_backbone().to(DEVICE).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    img = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)

    # Warm-up
    for _ in range(5):
        with torch.no_grad():
            model(img)
        torch.mps.synchronize()

    # Benchmark
    times = []
    for _ in range(30):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            feat = model(img)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)

    times_ms = np.array(times) * 1000
    print(f"Output shape: {feat.shape}")
    print(f"Inference: mean={times_ms.mean():.1f}ms, p50={np.median(times_ms):.1f}ms")
    print(f"FPS: {1000/times_ms.mean():.0f}")
    print(f"Full pipeline (ViT + KIT): ~{times_ms.mean() + 1:.0f}ms per frame")

    return times_ms.mean()


def main():
    # ViT backbone benchmark
    vit_ms = benchmark_vit_backbone()

    # Train & evaluate SKiT
    accuracy, kit_ms = train_and_evaluate()

    # Summary
    print(f"\n{'='*60}")
    print("SKiT PHASE RECOGNITION SUMMARY")
    print(f"{'='*60}")
    print(f"ViT-B/16 backbone:  {vit_ms:.1f}ms per frame")
    print(f"KIT temporal model: {kit_ms:.2f}ms per sequence")
    print(f"Full pipeline:      ~{vit_ms + kit_ms:.0f}ms per frame")
    print(f"Phase accuracy:     {100*accuracy:.1f}%")
    print(f"Target > 85%:       {'PASS' if accuracy >= 0.85 else 'FAIL'}")


if __name__ == '__main__':
    main()
