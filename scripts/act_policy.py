"""
ACT (Action Chunking with Transformers) Policy for Surgical Robot
STARK Physical AI - C3 Motion Commander

Simplified ACT implementation:
- Encoder: MLP (state-based, no vision for PoC speed)
- Decoder: Transformer with action chunking
- CVAE for multi-modal action distribution
- Temporal ensembling for smooth execution

Target: peg_transfer task, 50 demos → success rate > 60%
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'SurRoL'))

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
CHUNK_SIZE = 10  # predict 10 future actions at once
STATE_DIM = 19   # SurRoL peg_transfer observation dim
ACTION_DIM = 5   # SurRoL PSM action dim
HIDDEN_DIM = 256
LATENT_DIM = 32
N_HEADS = 4
N_LAYERS = 3


# ============================================================
# 1. Data Collection from SurRoL Oracle
# ============================================================

def collect_demonstrations(n_demos=50, task_name='peg_transfer'):
    """Collect expert demonstrations using oracle policy."""
    from surrol.tasks.peg_transfer import PegTransfer
    from surrol.tasks.needle_pick import NeedlePick

    TaskClass = PegTransfer if task_name == 'peg_transfer' else NeedlePick

    all_states = []
    all_actions = []
    successes = 0

    print(f"Collecting {n_demos} demonstrations from {task_name} oracle...")

    for i in range(n_demos):
        env = TaskClass()
        obs = env.reset()
        states, actions = [], []

        for step in range(50):
            state = obs['observation']
            action = env.get_oracle_action(obs)
            states.append(state)
            actions.append(action)
            obs, reward, done, info = env.step(action)
            if info.get('is_success', False):
                successes += 1
                break

        # Pad to fixed length
        while len(states) < 50:
            states.append(states[-1])
            actions.append(np.zeros(ACTION_DIM))

        all_states.append(np.array(states[:50]))
        all_actions.append(np.array(actions[:50]))
        env.close()

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_demos}] success rate so far: {successes}/{i+1}")

    print(f"Oracle success rate: {successes}/{n_demos} ({100*successes/n_demos:.0f}%)")
    return np.array(all_states), np.array(all_actions)


class DemoDataset(Dataset):
    def __init__(self, states, actions, chunk_size=CHUNK_SIZE):
        self.states = torch.FloatTensor(states)
        self.actions = torch.FloatTensor(actions)
        self.chunk_size = chunk_size
        self.n_demos, self.seq_len, _ = states.shape

        # Create (state_t, action_chunk[t:t+chunk]) pairs
        self.indices = []
        for d in range(self.n_demos):
            for t in range(self.seq_len - chunk_size):
                self.indices.append((d, t))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        d, t = self.indices[idx]
        state = self.states[d, t]
        action_chunk = self.actions[d, t:t + self.chunk_size]
        return state, action_chunk


# ============================================================
# 2. ACT Model Architecture
# ============================================================

class ACTEncoder(nn.Module):
    """State encoder + CVAE encoder for action distribution."""

    def __init__(self):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
        )
        # CVAE: encode (state, action_chunk) → latent z
        self.cvae_encoder = nn.Sequential(
            nn.Linear(HIDDEN_DIM + ACTION_DIM * CHUNK_SIZE, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.logvar_head = nn.Linear(HIDDEN_DIM, LATENT_DIM)

    def forward(self, state, action_chunk=None):
        state_feat = self.state_encoder(state)

        if action_chunk is not None:
            # Training: encode with ground truth actions
            action_flat = action_chunk.reshape(action_chunk.shape[0], -1)
            cvae_input = torch.cat([state_feat, action_flat], dim=-1)
            h = self.cvae_encoder(cvae_input)
            mu = self.mu_head(h)
            logvar = self.logvar_head(h)
            z = self.reparameterize(mu, logvar)
            return state_feat, z, mu, logvar
        else:
            # Inference: sample from prior N(0, I)
            z = torch.randn(state.shape[0], LATENT_DIM, device=state.device)
            return state_feat, z, None, None

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


class ACTDecoder(nn.Module):
    """Transformer decoder: (state_feat, z) → action_chunk."""

    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(HIDDEN_DIM + LATENT_DIM, HIDDEN_DIM)

        # Learnable action queries (one per chunk step)
        self.action_queries = nn.Parameter(torch.randn(CHUNK_SIZE, HIDDEN_DIM) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=HIDDEN_DIM, nhead=N_HEADS,
            dim_feedforward=HIDDEN_DIM * 2, dropout=0.1,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, N_LAYERS)
        self.action_head = nn.Linear(HIDDEN_DIM, ACTION_DIM)

    def forward(self, state_feat, z):
        # Combine state feature and latent code
        combined = self.input_proj(torch.cat([state_feat, z], dim=-1))
        memory = combined.unsqueeze(1)  # (B, 1, H)

        # Action queries
        queries = self.action_queries.unsqueeze(0).expand(state_feat.shape[0], -1, -1)

        decoded = self.transformer_decoder(queries, memory)
        actions = self.action_head(decoded)  # (B, chunk_size, action_dim)
        return actions


class ACTPolicy(nn.Module):
    """Full ACT model: encoder + decoder with CVAE training."""

    def __init__(self):
        super().__init__()
        self.encoder = ACTEncoder()
        self.decoder = ACTDecoder()
        self.kl_weight = 10.0

    def forward(self, state, action_chunk=None):
        state_feat, z, mu, logvar = self.encoder(state, action_chunk)
        pred_actions = self.decoder(state_feat, z)
        return pred_actions, mu, logvar

    def compute_loss(self, pred_actions, target_actions, mu, logvar):
        # Reconstruction loss
        recon_loss = F.mse_loss(pred_actions, target_actions)

        # KL divergence
        if mu is not None and logvar is not None:
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        else:
            kl_loss = torch.tensor(0.0)

        return recon_loss + self.kl_weight * kl_loss, recon_loss, kl_loss

    def predict(self, state):
        """Inference: predict action chunk from state."""
        self.eval()
        with torch.no_grad():
            if not isinstance(state, torch.Tensor):
                state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            pred_actions, _, _ = self.forward(state)
        return pred_actions.squeeze(0).cpu().numpy()


# ============================================================
# 3. Training
# ============================================================

def train_act(states, actions, epochs=100, batch_size=64, lr=1e-4):
    """Train ACT policy on demonstration data."""
    dataset = DemoDataset(states, actions)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = ACTPolicy().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nACT Model: {n_params:,} parameters")
    print(f"Device: {DEVICE}")
    print(f"Dataset: {len(dataset)} samples from {len(states)} demos")
    print(f"Training for {epochs} epochs...\n")

    best_loss = float('inf')
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss, total_recon, total_kl = 0, 0, 0
        n_batches = 0

        for batch_state, batch_actions in dataloader:
            batch_state = batch_state.to(DEVICE)
            batch_actions = batch_actions.to(DEVICE)

            pred_actions, mu, logvar = model(batch_state, batch_actions)
            loss, recon_loss, kl_loss = model.compute_loss(pred_actions, batch_actions, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        avg_recon = total_recon / max(n_batches, 1)
        avg_kl = total_kl / max(n_batches, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss

        if (epoch + 1) % 20 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(f"Epoch {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} "
                  f"(recon={avg_recon:.4f}, kl={avg_kl:.4f}) | "
                  f"best={best_loss:.4f} | {elapsed:.1f}s")

    print(f"\nTraining complete in {time.time()-t0:.1f}s")
    return model


# ============================================================
# 4. Evaluation with Temporal Ensembling
# ============================================================

def evaluate_policy(model, n_episodes=20, task_name='peg_transfer', use_ensembling=True):
    """Evaluate ACT policy on SurRoL with temporal ensembling."""
    from surrol.tasks.peg_transfer import PegTransfer
    from surrol.tasks.needle_pick import NeedlePick

    TaskClass = PegTransfer if task_name == 'peg_transfer' else NeedlePick

    successes = 0
    total_rewards = []
    inference_times = []

    # Temporal ensembling parameters
    ensemble_weight = 0.01  # exponential weight decay

    print(f"\nEvaluating on {task_name} ({n_episodes} episodes)...")

    for ep in range(n_episodes):
        env = TaskClass()
        obs = env.reset()

        action_buffer = None  # for temporal ensembling
        ep_reward = 0
        success = False

        for step in range(50):
            state = obs['observation']

            t0 = time.perf_counter()
            pred_chunk = model.predict(state)  # (chunk_size, action_dim)
            inf_time = time.perf_counter() - t0
            inference_times.append(inf_time)

            if use_ensembling and action_buffer is not None:
                # Temporal ensembling: weighted average of overlapping chunks
                w_new = ensemble_weight
                w_old = 1 - ensemble_weight
                action = w_old * action_buffer[0] + w_new * pred_chunk[0]
                # Shift buffer
                action_buffer = np.roll(action_buffer, -1, axis=0)
                action_buffer[-1] = pred_chunk[-1]
                # Blend with new predictions
                for i in range(min(len(action_buffer), len(pred_chunk))):
                    wi = np.exp(-ensemble_weight * i)
                    action_buffer[i] = wi * pred_chunk[i] + (1 - wi) * action_buffer[i]
            else:
                action = pred_chunk[0]
                action_buffer = pred_chunk.copy()

            action = np.clip(action, -1, 1)
            obs, reward, done, info = env.step(action)
            ep_reward += reward

            if info.get('is_success', False):
                success = True
                break

        if success:
            successes += 1
        total_rewards.append(ep_reward)
        env.close()

    success_rate = successes / n_episodes
    avg_inf_ms = np.mean(inference_times) * 1000

    print(f"\n{'='*60}")
    print(f"ACT Policy Evaluation Results")
    print(f"{'='*60}")
    print(f"Success rate:       {successes}/{n_episodes} ({100*success_rate:.1f}%)")
    print(f"Target > 60%:       {'PASS' if success_rate >= 0.6 else 'FAIL'}")
    print(f"Avg reward:         {np.mean(total_rewards):.3f}")
    print(f"Inference time:     {avg_inf_ms:.2f}ms ({1000/avg_inf_ms:.0f} FPS)")
    print(f"Temporal ensemble:  {'ON' if use_ensembling else 'OFF'}")

    return success_rate, avg_inf_ms


# ============================================================
# 5. Main
# ============================================================

def main():
    print("=" * 60)
    print("ACT Policy Training & Evaluation")
    print("STARK Physical AI - C3 Motion Commander")
    print("=" * 60)

    # Collect demonstrations
    demo_path = '/Users/jsy/work/AI/feasibility_study/data/act_demos.npz'
    if os.path.exists(demo_path):
        print(f"\nLoading cached demos from {demo_path}")
        data = np.load(demo_path)
        states, actions = data['states'], data['actions']
    else:
        states, actions = collect_demonstrations(n_demos=50, task_name='peg_transfer')
        os.makedirs(os.path.dirname(demo_path), exist_ok=True)
        np.savez(demo_path, states=states, actions=actions)
        print(f"Demos saved to {demo_path}")

    print(f"Demo data: states={states.shape}, actions={actions.shape}")

    # Train
    model = train_act(states, actions, epochs=100, batch_size=64, lr=1e-4)

    # Save model
    model_path = '/Users/jsy/work/AI/feasibility_study/runs/act_policy.pt'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved: {model_path}")

    # Evaluate
    success_rate, inf_time = evaluate_policy(model, n_episodes=20, use_ensembling=True)

    return success_rate


if __name__ == '__main__':
    main()
