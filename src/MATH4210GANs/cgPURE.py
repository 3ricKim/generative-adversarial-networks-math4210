import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ctgan import CTGAN
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

d_columns = ["sex", "cp", "fbs", "restecg", "exang",
                    "slope", "ca", "thal", "num", "dataset"]
c_columns = ["age", "trestbps", "chol", "thalach", "oldpeak"]
randomness = 1
decimalRound = 1
discriminateStrength = 1
hardy = True
testingSum = False
penalizeSum = False
sumPenalty = 1.0
GRID_COLS = 3   # panels per row in the snapshot windows (3 gives a roughly square window)

df = pd.read_csv(Path(__file__).parent / "flambyREAL.csv")
device = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS, BATCH, N_CRITIC, LAMBDA = 300, 64, 5, 10
CHECK = 10  # report critic AUC every CHECK epochs (0 = never)
snapshot_epochs = {1, 10, 50, 100, 200, 300}  # save generated data at these epochs

#Configure these above lines; make sure to list all discrete and continuous columns
 
data = df[c_columns + d_columns].copy()
 
# NaN values are filled with medians; less susceptible to outliers
data[c_columns] = data[c_columns].fillna(data[c_columns].median())
if decimalRound is not None:
    data[c_columns] = data[c_columns].round(decimalRound)
for c in d_columns:
    # turns missing data into its own category
    data[c] = data[c].fillna(-1).astype(int).astype(str)
 
mu = data[c_columns].mean()
sd = data[c_columns].std() + 1e-6
mu_t = torch.tensor(mu.values, dtype=torch.float32, device=device)
sd_t = torch.tensor(sd.values, dtype=torch.float32, device=device)
# standardization of values / z-scores
cont_part = ((data[c_columns] - mu) / sd).to_numpy(np.float32)
 
# unique values in each categorical column
cats = {c: sorted(data[c].unique(), key=int) for c in d_columns}  # numeric order, not string order
sizes = [len(cats[c]) for c in d_columns]
disc_parts = []
for c in d_columns:
    # map each category to an index, then one-hot encode
    idx = data[c].map({v: i for i, v in enumerate(cats[c])}).to_numpy()
    disc_parts.append(np.eye(len(cats[c]), dtype=np.float32)[idx])
 
X = torch.tensor(np.hstack([cont_part] + disc_parts)).to(device)
continuousColumnNumber, in_dim = len(c_columns), X.shape[1]
 
idx = np.arange(len(X))
train_idx, test_idx = train_test_split(idx, test_size=0.15, random_state=randomness)
X_train, X_test = X[train_idx], X[test_idx]
 
# length of the noise vector fed into the generator
z_dim = 64
 
 
class Generator(nn.Module):
    def __init__(self, h=128):
        # h = neurons in each hidden layer
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, in_dim))
 
    def forward(self, z, hard=False):
        # hard=True -> one-hot vectors; hard=False -> soft (softmax-like) vectors
        noise = self.net(z)
        # continuous columns are rounded to decimalRound places (straight-through)
        cont = noise[:, :continuousColumnNumber]
        if decimalRound is not None:
            scale = 10 ** decimalRound
            cont_r = (torch.round((cont * sd_t + mu_t) * scale) / scale - mu_t) / sd_t
            cont = cont + (cont_r - cont).detach()
        parts, i = [cont], continuousColumnNumber
        # one Gumbel-softmax block per categorical column
        for k in sizes:
            parts.append(F.gumbel_softmax(noise[:, i:i+k], tau=0.5, hard=hard))
            i += k
        return torch.cat(parts, 1)
 
 
class Critic(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.LeakyReLU(0.2),
            nn.Linear(h, h), nn.LeakyReLU(0.2),
            nn.Linear(h, 1))
 
    def forward(self, x):
        return self.net(x)
 
 
def grad_penalty(Discriminator, real, fake):
    # a: random number in [0, 1] per row
    a = torch.rand(real.size(0), 1, device=device)
    # mix: random point on the line between real and fake
    mix = (a * real + (1 - a) * fake).requires_grad_(True)
    # gradient of the critic's output with respect to the mixed input
    g = torch.autograd.grad(Discriminator(mix).sum(), mix, create_graph=True)[0]
    # penalize gradient norms away from 1 (pushes toward the Lipschitz constraint)
    return ((g.norm(2, dim=1) - 1) ** 2).mean()
 
if penalizeSum:
    ci = {c: i for i, c in enumerate(c_columns)}
    cat_vals, cat_slices, i0 = {}, {}, continuousColumnNumber
    for c, k in zip(d_columns, sizes):
        cat_vals[c] = torch.tensor(np.array(cats[c], dtype=float), dtype=torch.float32, device=device)
        cat_slices[c] = slice(i0, i0 + k); i0 += k
 
    def identity_gap(x):
        """sum - (normal + exponential + binomial + poisson), in original units."""
        cont = x[:, :continuousColumnNumber] * sd_t + mu_t
        b = x[:, cat_slices["binomial"]] @ cat_vals["binomial"]
        p = x[:, cat_slices["poisson"]] @ cat_vals["poisson"]
        return cont[:, ci["sum"]] - cont[:, ci["normal"]] - cont[:, ci["exponential"]] - b - p
 
    print("real gap check:", identity_gap(X).abs().mean().item())   # should be about 0.025
 
 
@torch.no_grad()
def critic_auc(Discriminator, Generator, real_batch):
    Discriminator.eval()
    Generator.eval()
    n = len(real_batch)
    # same kind of samples the critic sees during training (set by hardy)
    fake = Generator(torch.randn(n, z_dim, device=device), hard=hardy)
    score_real = Discriminator(real_batch).squeeze(1)
    score_fake = Discriminator(fake).squeeze(1)
 
    # AUC: chance a random real row outscores a random fake row (0.5 = can't tell)
    diff = score_real.unsqueeze(1) - score_fake.unsqueeze(0)
    auc = (diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()
 
    Discriminator.train(); Generator.train()
    return auc.item()
 
 
@torch.no_grad()
def generateFakeData(Generator, n, save_csv=False, filename=None):
    Generator.eval()
    output = Generator(torch.randn(n, z_dim, device=device), hard=True).cpu().numpy()
    Generator.train()
    s = pd.DataFrame(output[:, :continuousColumnNumber] * sd.values + mu.values, columns=c_columns)
    i = continuousColumnNumber
    for c, k in zip(d_columns, sizes):
        s[c] = np.array(cats[c])[output[:, i:i+k].argmax(1)]
        i += k
    s = s[data.columns]  # same column order as the real data
    if decimalRound is not None:
        s[c_columns] = s[c_columns].round(decimalRound)
    if save_csv:
        s.to_csv(Path(__file__).parent / filename, index=False)
        print(f"Saved {len(s)} synthetic rows to {filename}")
    return s
 
 
torch.manual_seed(randomness)
Generate, Discriminate = Generator().to(device), Critic().to(device)
optG = torch.optim.Adam(Generate.parameters(), lr=2e-4, betas=(0.5, 0.9))
optD = torch.optim.Adam(Discriminate.parameters(), lr=2e-4, betas=(0.5, 0.9))
 
snapshots, d_hist, g_hist = {}, [], []
w_hist, gp_hist = [], []   # per-epoch averages: pure Wasserstein term, raw gradient penalty
auc_hist = []
 
for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(len(X_train), device=device)  # shuffle rows
    w_sum, gp_sum, n_steps = 0.0, 0.0, 0
    for b in range(0, len(X_train) - BATCH + 1, BATCH):  # train in batches
        real = X_train[perm[b:b+BATCH]]
 
        # critic: several steps per generator step
        for _ in range(N_CRITIC):
            for i in range(discriminateStrength):
                fake = Generate(torch.randn(BATCH, z_dim, device=device), hard=hardy).detach()
                w_loss = Discriminate(fake).mean() - Discriminate(real).mean()   # pure Wasserstein term
                gp = grad_penalty(Discriminate, real, fake)                       # raw penalty (before * LAMBDA)
                d_loss = w_loss + LAMBDA * gp
                optD.zero_grad(); d_loss.backward(); optD.step()
                w_sum += w_loss.item(); gp_sum += gp.item(); n_steps += 1
 
        # generator: learn to make fakes the critic scores as real
        fake_g = Generate(torch.randn(BATCH, z_dim, device=device), hard=hardy)
        g_loss = -Discriminate(fake_g).mean()
        loss = g_loss
        if penalizeSum:
            # penalty uses the generator's own output (fake_g), so gradients reach the generator
            loss = g_loss + sumPenalty * identity_gap(fake_g).abs().mean()
        optG.zero_grad(); loss.backward(); optG.step()
 
    w_avg, gp_avg = w_sum / max(n_steps, 1), gp_sum / max(n_steps, 1)
    d_hist.append(d_loss.item()); g_hist.append(g_loss.item())
    w_hist.append(w_avg); gp_hist.append(gp_avg)
 
    if CHECK > 0 and ep % CHECK == 0:
        auc_tr = critic_auc(Discriminate, Generate, X_train)
        auc_te = critic_auc(Discriminate, Generate, X_test)
        auc_hist.append((ep, auc_tr, auc_te))
        print(f"epoch {ep:4d} | train AUC={auc_tr:.3f} | test AUC={auc_te:.3f} | W loss={w_avg:.4f} | penalty={gp_avg:.4f}")
 
    if ep in snapshot_epochs:
        snapshots[ep] = generateFakeData(Generate, 1000)
 
final = generateFakeData(Generate, 1000, save_csv=True, filename="flamblyFake_final.csv")
 
# how far each row is from the exact identity sum = exponential + normal + binomial + poisson
def sum_gap(t):
    return (t["sum"] - t["exponential"] - t["normal"] - t["binomial"].astype(int) - t["poisson"].astype(int)).abs()
 
 
if testingSum:
    print("real sum gap:\n", sum_gap(data).describe())
    print("synthetic sum gap:\n", sum_gap(final).describe())
 
 
def make_grid(n_panels, ncols=GRID_COLS, cell=(3.0, 2.5), **kw):
    """One window with a roughly square grid of panels instead of one long row."""
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows), squeeze=False, **kw)
    flat = axes.ravel()
    for ax in flat[n_panels:]:
        ax.axis("off")   # hide unused slots
    return fig, flat[:n_panels]
 
 
eps = sorted(snapshots)
 
# real vs. synthetic histograms per snapshot (continuous columns)
for col in c_columns:
    fig, axes = make_grid(len(eps) + 1, sharex=True)
    axes[0].hist(data[col], bins=30); axes[0].set_title(f"real {col}", fontsize=10)
    for ax, ep in zip(axes[1:], eps):
        ax.hist(snapshots[ep][col], bins=30); ax.set_title(f"epoch {ep}", fontsize=10)
    plt.tight_layout(); plt.show()
 
# category proportions per snapshot (discrete columns), as bar charts instead of printed tables
for col in d_columns:
    labels = cats[col]
    props = [data[col].value_counts(normalize=True).reindex(labels).fillna(0)] + \
            [snapshots[e][col].value_counts(normalize=True).reindex(labels).fillna(0) for e in eps]
    titles = [f"real {col}"] + [f"epoch {e}" for e in eps]
    ymax = max(p.max() for p in props) * 1.1   # same y-range on every panel so bars are comparable
    fig, axes = make_grid(len(eps) + 1)
    for ax, p, t in zip(axes, props, titles):
        ax.bar(labels, p.values)
        ax.set_ylim(0, ymax); ax.set_title(t, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    plt.tight_layout(); plt.show()
 
# critic AUC over training
if auc_hist:
    ep_c, tr, te = zip(*auc_hist)
    plt.figure(figsize=(6, 4.5))
    plt.plot(ep_c, tr, label="train AUC")
    plt.plot(ep_c, te, label="test AUC")
    plt.axhline(0.5, color="gray", linestyle="--")
    plt.xlabel("epoch"); plt.ylabel("critic AUC"); plt.legend()
    plt.tight_layout(); plt.show()
 
# Wasserstein loss on its own graph (every epoch)
plt.figure(figsize=(6, 4.5))
plt.plot(range(1, EPOCHS + 1), w_hist)
plt.xlabel("epoch"); plt.ylabel("Wasserstein loss  D(fake) - D(real)")
plt.tight_layout(); plt.show()