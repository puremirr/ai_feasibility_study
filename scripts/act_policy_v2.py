"""
ACT Policy v2 - Improved with DAgger-style correction & better training
Key changes:
1. Action normalization to [-1, 1] range
2. Noise injection during data collection for robustness
3. DAgger: collect correction data from policy rollouts
4. More aggressive KL to encourage exploration
5. Execute full chunk (not just first action) with ensembling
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
CHUNK_SIZE = 5     # shorter chunks for better tracking
STATE_DIM = 19
ACTION_DIM = 5
HIDDEN_DIM = 128
LATENT_DIM = 16
N_HEADS = 4
N_LAYERS = 2


def collect_demonstrations(n_demos=50, noise_level=0.0):
    from surrol.tasks.peg_transfer import PegTransfer
    all_states, all_actions = [], []
    successes = 0

    for i in range(n_demos):
        env = PegTransfer()
        obs = env.reset()
        states, actions = [], []
        for step in range(50):
            state = obs['observation']
            action = env.get_oracle_action(obs)
            # Add noise for robustness
            if noise_level > 0:
                action = action + np.random.normal(0, noise_level, size=action.shape)
                action = np.clip(action, -1, 1)
            states.append(state)
            actions.append(action)
            obs, reward, done, info = env.step(action)
            if info.get('is_success', False):
                successes += 1
                break
        while len(states) < 50:
            states.append(states[-1])
            actions.append(np.zeros(ACTION_DIM))
        all_states.append(np.array(states[:50]))
        all_actions.append(np.array(actions[:50]))
        env.close()
    print(f"  Oracle: {successes}/{n_demos} ({100*successes/n_demos:.0f}%)")
    return np.array(all_states), np.array(all_actions)


def compute_action_stats(actions):
    """Compute normalization statistics."""
    flat = actions.reshape(-1, ACTION_DIM)
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6


class DemoDataset(Dataset):
    def __init__(self, states, actions, act_mean, act_std):
        self.chunk_size = CHUNK_SIZE
        # Normalize actions
        self.act_mean = torch.FloatTensor(act_mean)
        self.act_std = torch.FloatTensor(act_std)
        norm_actions = (actions - act_mean) / (act_std + 1e-6)
        self.states = torch.FloatTensor(states)
        self.actions = torch.FloatTensor(norm_actions)
        self.n_demos, self.seq_len, _ = states.shape
        self.indices = [(d, t) for d in range(self.n_demos)
                        for t in range(self.seq_len - self.chunk_size)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        d, t = self.indices[idx]
        return self.states[d, t], self.actions[d, t:t+self.chunk_size]


class ACTPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
        )
        # CVAE encoder
        self.cvae_enc = nn.Sequential(
            nn.Linear(HIDDEN_DIM + ACTION_DIM * CHUNK_SIZE, HIDDEN_DIM), nn.ReLU(),
        )
        self.mu_head = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.logvar_head = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        # Decoder
        self.dec_proj = nn.Linear(HIDDEN_DIM + LATENT_DIM, HIDDEN_DIM)
        self.action_queries = nn.Parameter(torch.randn(CHUNK_SIZE, HIDDEN_DIM) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=HIDDEN_DIM, nhead=N_HEADS,
            dim_feedforward=HIDDEN_DIM * 2, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(dec_layer, N_LAYERS)
        self.action_head = nn.Linear(HIDDEN_DIM, ACTION_DIM)

        # Normalization stats (set after data collection)
        self.register_buffer('act_mean', torch.zeros(ACTION_DIM))
        self.register_buffer('act_std', torch.ones(ACTION_DIM))

    def encode(self, state_feat, action_chunk=None):
        if action_chunk is not None:
            af = action_chunk.reshape(action_chunk.shape[0], -1)
            h = self.cvae_enc(torch.cat([state_feat, af], -1))
            mu, logvar = self.mu_head(h), self.logvar_head(h)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            return z, mu, logvar
        else:
            z = torch.randn(state_feat.shape[0], LATENT_DIM, device=state_feat.device)
            return z, None, None

    def decode(self, state_feat, z):
        combined = self.dec_proj(torch.cat([state_feat, z], -1)).unsqueeze(1)
        queries = self.action_queries.unsqueeze(0).expand(state_feat.shape[0], -1, -1)
        decoded = self.transformer(queries, combined)
        return self.action_head(decoded)

    def forward(self, state, action_chunk=None):
        sf = self.state_enc(state)
        z, mu, logvar = self.encode(sf, action_chunk)
        pred = self.decode(sf, z)
        return pred, mu, logvar

    def predict(self, state):
        self.eval()
        with torch.no_grad():
            if not isinstance(state, torch.Tensor):
                state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            pred, _, _ = self.forward(state)
            # Denormalize
            pred = pred * self.act_std.unsqueeze(0) + self.act_mean.unsqueeze(0)
        return pred.squeeze(0).cpu().numpy()


def train(model, dataset, epochs=150, batch_size=64, lr=3e-4, kl_weight=1.0):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    print(f"Training: {sum(p.numel() for p in model.parameters()):,} params, "
          f"{len(dataset)} samples, {epochs} epochs")

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        losses = []
        for s, a in loader:
            s, a = s.to(DEVICE), a.to(DEVICE)
            pred, mu, logvar = model(s, a)
            recon = F.mse_loss(pred, a)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()) if mu is not None else 0
            loss = recon + kl_weight * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        if (epoch + 1) % 30 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d} | loss={np.mean(losses):.5f} | {time.time()-t0:.0f}s")

    return model


def evaluate(model, n_episodes=20):
    from surrol.tasks.peg_transfer import PegTransfer
    successes = 0
    inf_times = []

    for ep in range(n_episodes):
        env = PegTransfer()
        obs = env.reset()
        chunk_idx = 0
        current_chunk = None

        for step in range(50):
            state = obs['observation']

            if current_chunk is None or chunk_idx >= CHUNK_SIZE:
                t0 = time.perf_counter()
                current_chunk = model.predict(state)
                inf_times.append(time.perf_counter() - t0)
                chunk_idx = 0

            action = np.clip(current_chunk[chunk_idx], -1, 1)
            chunk_idx += 1

            obs, reward, done, info = env.step(action)
            if info.get('is_success', False):
                successes += 1
                break
        env.close()

    rate = successes / n_episodes
    avg_ms = np.mean(inf_times) * 1000
    print(f"\nSuccess: {successes}/{n_episodes} ({100*rate:.1f}%) | "
          f"Inference: {avg_ms:.2f}ms | Target>60%: {'PASS' if rate>=0.6 else 'FAIL'}")
    return rate, avg_ms


def dagger_round(model, n_episodes=20):
    """Collect DAgger correction data: run policy, but label with oracle."""
    from surrol.tasks.peg_transfer import PegTransfer
    all_states, all_actions = [], []

    for ep in range(n_episodes):
        env = PegTransfer()
        obs = env.reset()
        states, actions = [], []
        chunk_idx, current_chunk = 0, None

        for step in range(50):
            state = obs['observation']
            oracle_action = env.get_oracle_action(obs)

            # Use policy action for rollout (to visit policy's states)
            if current_chunk is None or chunk_idx >= CHUNK_SIZE:
                current_chunk = model.predict(state)
                chunk_idx = 0
            policy_action = np.clip(current_chunk[chunk_idx], -1, 1)
            chunk_idx += 1

            # Mix: 50% policy, 50% oracle
            if np.random.random() < 0.5:
                exec_action = policy_action
            else:
                exec_action = oracle_action

            states.append(state)
            actions.append(oracle_action)  # Always label with oracle
            obs, reward, done, info = env.step(exec_action)
            if info.get('is_success', False):
                break

        while len(states) < 50:
            states.append(states[-1])
            actions.append(np.zeros(ACTION_DIM))
        all_states.append(np.array(states[:50]))
        all_actions.append(np.array(actions[:50]))
        env.close()

    return np.array(all_states), np.array(all_actions)


def main():
    print("=" * 60)
    print("ACT Policy v2 (DAgger + Improved Training)")
    print("=" * 60)

    # Collect demonstrations with noise augmentation
    demo_path = '/Users/jsy/work/AI/feasibility_study/data/act_demos_v2.npz'
    if os.path.exists(demo_path):
        data = np.load(demo_path)
        states, actions = data['states'], data['actions']
        print(f"Loaded cached demos: {states.shape}")
    else:
        print("\nCollecting clean demos...")
        s1, a1 = collect_demonstrations(40, noise_level=0.0)
        print("Collecting noisy demos...")
        s2, a2 = collect_demonstrations(20, noise_level=0.05)
        states = np.concatenate([s1, s2])
        actions = np.concatenate([a1, a2])
        np.savez(demo_path, states=states, actions=actions)

    act_mean, act_std = compute_action_stats(actions)

    # Initial training
    model = ACTPolicy().to(DEVICE)
    model.act_mean = torch.FloatTensor(act_mean).to(DEVICE)
    model.act_std = torch.FloatTensor(act_std).to(DEVICE)

    dataset = DemoDataset(states, actions, act_mean, act_std)
    model = train(model, dataset, epochs=150, kl_weight=0.5)

    print("\n--- Initial Evaluation ---")
    rate, _ = evaluate(model, n_episodes=20)

    # DAgger rounds
    for dag_round in range(3):
        print(f"\n--- DAgger Round {dag_round+1} ---")
        new_s, new_a = dagger_round(model, n_episodes=15)
        states = np.concatenate([states, new_s])
        actions = np.concatenate([actions, new_a])
        act_mean, act_std = compute_action_stats(actions)
        model.act_mean = torch.FloatTensor(act_mean).to(DEVICE)
        model.act_std = torch.FloatTensor(act_std).to(DEVICE)
        dataset = DemoDataset(states, actions, act_mean, act_std)
        model = train(model, dataset, epochs=80, kl_weight=0.5)
        rate, _ = evaluate(model, n_episodes=20)
        if rate >= 0.6:
            break

    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION (30 episodes)")
    print("=" * 60)
    rate, inf_ms = evaluate(model, n_episodes=30)

    torch.save({
        'model': model.state_dict(),
        'act_mean': act_mean,
        'act_std': act_std,
    }, '/Users/jsy/work/AI/feasibility_study/runs/act_policy_v2.pt')

    return rate


if __name__ == '__main__':
    main()
