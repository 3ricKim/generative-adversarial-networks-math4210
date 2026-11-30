import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import BayesianGaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import cross_val_score
import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import warnings

d_columns = ["sex", "cp", "fbs", "restecg", "exang",
                    "slope", "ca", "thal", "num", "dataset",]
c_columns = ["age", "trestbps", "chol", "thalach", "oldpeak"]
randomness = 3290
decimalRound = 1
discriminateStrength = 1
hardy = True
clipToRealRange = False  # keep generated continuous values inside the real min/max
testingSum = False
penalizeSum = False
sumPenalty = 1.0
GRID_COLS = 3   # panels per row in the snapshot windows (3 gives a roughly square window)
creationNumber = 1000
zeroMeansMissing = ["chol", "trestbps"]  # in this data a 0 here is a missing-value code, not a measurement
matchRealValues = False  # map each generated column onto the real column's values by rank (quantile matching)
missingFlags = True  # add a "<column>_missing" category so the generator learns where values are missing

df = pd.read_csv(Path(__file__).parent / "flambyREAL.csv")
device = "cuda" if torch.cuda.is_available() else "cpu"
outputLocation = "flambyCTGANFAKE.csv"

EPOCHS, BATCH, N_CRITIC, LAMBDA = 300, 100, 1, 10   # CTGAN defaults: batch 100, 1 critic step
PAC = 10  # Packages(considers 10 rows when the critic is done), must be a factor of BATCH
modeCount = 10  # Fixes everything turning to a bell curve by layering several n bell curve densities; max Gaussian modes per continuous column (mode-specific normalization)
CHECK = 10  # report critic AUC every CHECK epochs (0 = never)
snapshot_epochs = {1, 10, 50, 100, 200, 300}  # save generated data at these epochs

#Configure these above lines; make sure to list all discrete and continuous columns

data = df[c_columns + d_columns].copy()
original_columns = list(data.columns)  # the real columns (without the _missing flags), used for evaluation

for c in zeroMeansMissing:
    data.loc[data[c] == 0, c] = np.nan  # 0 = "not measured", so treat it as missing

# missing values: remember where they were, as their own category column, before filling
fill_values = data[c_columns].median()
if missingFlags:
    for c in c_columns:
        if data[c].isna().any():
            data[c + "_missing"] = data[c].isna().astype(int).astype(str)
            d_columns = d_columns + [c + "_missing"]

# NaN values are filled with medians; less susceptible to outliers
data[c_columns] = data[c_columns].fillna(fill_values)
if decimalRound is not None:
    data[c_columns] = data[c_columns].round(decimalRound)
# decimals each column really has (age, trestbps, chol, thalach are whole numbers; oldpeak has 1 decimal)
col_decimals = {c: 0 if (data[c] % 1 == 0).all() else decimalRound for c in c_columns}
for c in d_columns:
    # turns missing data into its own category
    data[c] = data[c].fillna(-1).astype(int).astype(str)

rng = np.random.default_rng(randomness)

# mode-specific normalization (CTGAN): fit a Gaussian mixture to each continuous column,
# then turn each value into [alpha, one-hot(mode)] where alpha = (x - mode mean) / (4 * mode std)
# TURNING EVERYTHING TO A Z SCORE- SUPER MODE
modes = {}
cont_parts = []
for c in c_columns:
    x = data[c].to_numpy(float).reshape(-1, 1)
    with warnings.catch_warnings(): #catch if it turns into another god damn bell curve
        warnings.simplefilter("ignore")  # convergence warnings are harmless here
        bgm = BayesianGaussianMixture(n_components=modeCount, weight_concentration_prior_type="dirichlet_process",
                                      weight_concentration_prior=0.001, max_iter=200, random_state=randomness).fit(x)
    keep = bgm.weights_ > 0.005  # drop modes with almost no weight
    means, stds = bgm.means_.ravel()[keep], np.sqrt(bgm.covariances_.ravel()[keep])
    modes[c] = (means, stds)
    # each value's mode is sampled from the mixture's probabilities
    probs = bgm.predict_proba(x)[:, keep] + 1e-6
    probs /= probs.sum(1, keepdims=True)
    m = (probs.cumsum(1) > rng.random((len(x), 1))).argmax(1)
    alpha = np.clip((x.ravel() - means[m]) / (4 * stds[m]), -0.99, 0.99)
    cont_parts.append(np.hstack([alpha[:, None], np.eye(len(means))[m]]).astype(np.float32))
contSizes = [1 + len(modes[c][0]) for c in c_columns]  # encoded width of each continuous column

# unique values in each categorical column
cats = {c: sorted(data[c].unique(), key=int) for c in d_columns}  # numeric order, not string order
sizes = [len(cats[c]) for c in d_columns]
disc_parts, cat_idx = [], {}
for c in d_columns:
    # map each category to an index, then one-hot encode
    idx = data[c].map({v: i for i, v in enumerate(cats[c])}).to_numpy()
    cat_idx[c] = idx
    disc_parts.append(np.eye(len(cats[c]), dtype=np.float32)[idx])

X = torch.tensor(np.hstack(cont_parts + disc_parts)).to(device)
continuousColumnNumber, in_dim = sum(contSizes), X.shape[1]

idx = np.arange(len(X))
train_idx, test_idx = train_test_split(idx, test_size=0.15, random_state=randomness)
X_train, X_test = X[train_idx], X[test_idx]

# conditional vector + training-by-sampling (CTGAN)
# a condition is a one-hot over every category of every discrete column, e.g. "poisson = 7"
cond_dim = sum(sizes)
cond_start = np.cumsum([0] + sizes[:-1])  # where each discrete column starts in the condition
train_cats = np.stack([cat_idx[c][train_idx] for c in d_columns], 1)
rows_with = [[np.flatnonzero(train_cats[:, j] == v) for v in range(k)] for j, k in enumerate(sizes)]
counts = [np.bincount(train_cats[:, j], minlength=k) for j, k in enumerate(sizes)]
log_freq = [np.log1p(n) / np.log1p(n).sum() for n in counts]   # training: rare categories get picked more
real_freq = [n / n.sum() for n in counts]                       # generating: the real proportions


def make_cond(col, cat):
    cond = torch.zeros(len(col), cond_dim, device=device)
    cond[torch.arange(len(col)), torch.as_tensor(cond_start[col] + cat)] = 1
    return cond


def sample_cond(n, freq):
    # pick a discrete column for each row, then a category of that column
    col = rng.integers(len(d_columns), size=n)
    cat = np.array([rng.choice(sizes[j], p=freq[j]) for j in col])
    return make_cond(col, cat), col, cat


def cond_for_rows(rows):
    # condition from each real row's own category in a random discrete column (for the AUC check)
    col = rng.integers(len(d_columns), size=len(rows))
    cat = np.array([cat_idx[d_columns[j]][r] for j, r in zip(col, rows)])
    return make_cond(col, cat)


# length of the noise vector fed into the generator
z_dim = 128


class Residual(nn.Module): #one layer
    # CTGAN generator block: Linear -> BatchNorm -> ReLU, then keep the input alongside the output
    def __init__(self, i, o):
        super().__init__()
        self.fc, self.bn = nn.Linear(i, o), nn.BatchNorm1d(o)

    def forward(self, x):
        return torch.cat([F.relu(self.bn(self.fc(x))), x], 1)


class Generator(nn.Module):
    def __init__(self, h=256):
        # h = neurons in each hidden layer
        super().__init__()
        self.net = nn.Sequential(
            Residual(z_dim + cond_dim, h),
            Residual(z_dim + cond_dim + h, h),
            nn.Linear(z_dim + cond_dim + 2 * h, in_dim))

    def forward(self, z, cond, hard=False):
        # hard=True -> one-hot vectors; hard=False -> soft (softmax-like) vectors
        noise = self.net(torch.cat([z, cond], 1))
        self.noise = noise  # raw outputs, used by the condition loss
        parts, i = [], 0
        # continuous columns: tanh for alpha, Gumbel-softmax for which mode
        for k in contSizes:
            parts.append(torch.tanh(noise[:, i:i+1]))
            parts.append(F.gumbel_softmax(noise[:, i+1:i+k], tau=0.2, hard=hard))
            i += k
        # one Gumbel-softmax block per categorical column
        for k in sizes:
            parts.append(F.gumbel_softmax(noise[:, i:i+k], tau=0.2, hard=hard))
            i += k
        return torch.cat(parts, 1)


class Critic(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        # PacGAN: each input is PAC rows (plus their conditions) glued together
        self.pack = (in_dim + cond_dim) * PAC
        self.net = nn.Sequential(
            nn.Linear(self.pack, h), nn.LeakyReLU(0.2), nn.Dropout(0.5),
            nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Dropout(0.5),
            nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x.view(-1, self.pack))


def grad_penalty(Discriminator, real, fake):
    # a: random number in [0, 1] per pack (shared by the PAC rows in it)
    a = torch.rand(real.size(0) // PAC, 1, 1, device=device).repeat(1, PAC, real.size(1)).view(-1, real.size(1))
    # mix: random point on the line between real and fake
    mix = (a * real + (1 - a) * fake).requires_grad_(True)
    # gradient of the critic's output with respect to the mixed input
    g = torch.autograd.grad(Discriminator(mix).sum(), mix, create_graph=True)[0]
    # penalize gradient norms away from 1 (pushes toward the Lipschitz constraint), measured per pack
    return ((g.view(-1, PAC * real.size(1)).norm(2, dim=1) - 1) ** 2).mean()


def cond_loss(noise, col, cat):
    # cross-entropy that makes the generator produce the category it was asked for
    loss = 0.0
    for j, k in enumerate(sizes):
        start = continuousColumnNumber + sum(sizes[:j])
        rows = np.flatnonzero(col == j)
        if len(rows):
            loss = loss + F.cross_entropy(noise[rows, start:start+k], torch.as_tensor(cat[rows], device=device), reduction="sum")
    return loss / len(col)

if penalizeSum:
    ci = {c: i for i, c in enumerate(c_columns)}
    cat_vals, cat_slices, i0 = {}, {}, continuousColumnNumber
    for c, k in zip(d_columns, sizes):
        cat_vals[c] = torch.tensor(np.array(cats[c], dtype=float), dtype=torch.float32, device=device)
        cat_slices[c] = slice(i0, i0 + k); i0 += k
    mode_means = [torch.tensor(modes[c][0], dtype=torch.float32, device=device) for c in c_columns]
    mode_stds = [torch.tensor(modes[c][1], dtype=torch.float32, device=device) for c in c_columns]

    def decode_cont(x):
        # back to original units: alpha * 4 * (mode std) + (mode mean)
        cols, i = [], 0
        for k, m, s in zip(contSizes, mode_means, mode_stds):
            onehot = x[:, i+1:i+k]
            cols.append(x[:, i] * 4 * (onehot @ s) + onehot @ m)
            i += k
        return torch.stack(cols, 1)

    def identity_gap(x):
        """sum - (normal + exponential + binomial + poisson), in original units."""
        cont = decode_cont(x)
        b = x[:, cat_slices["binomial"]] @ cat_vals["binomial"]
        p = x[:, cat_slices["poisson"]] @ cat_vals["poisson"]
        return cont[:, ci["sum"]] - cont[:, ci["normal"]] - cont[:, ci["exponential"]] - b - p

    print("real gap check:", identity_gap(X).abs().mean().item())   # should be about 0.025


@torch.no_grad()
def critic_auc(Discriminator, Generator, rows):
    Discriminator.eval()
    Generator.eval()
    rows = rng.permutation(rows)[:len(rows) // PAC * PAC]  # whole packs only
    n = len(rows)
    cond = cond_for_rows(rows)
    # same kind of samples the critic sees during training (set by hardy)
    fake = Generator(torch.randn(n, z_dim, device=device), cond, hard=hardy)
    score_real = Discriminator(torch.cat([X[rows], cond], 1)).squeeze(1)
    score_fake = Discriminator(torch.cat([fake, cond], 1)).squeeze(1)

    # AUC: chance a random real pack outscores a random fake pack (0.5 = can't tell)
    diff = score_real.unsqueeze(1) - score_fake.unsqueeze(0)
    auc = (diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()

    Discriminator.train(); Generator.train()
    return auc.item()


@torch.no_grad()
def generateFakeData(Generator, n, save_csv=False, filename=None):
    Generator.eval()
    cond, _, _ = sample_cond(n, real_freq)  # categories at their real proportions
    output = Generator(torch.randn(n, z_dim, device=device), cond, hard=True).cpu().numpy()
    Generator.train()
    s = pd.DataFrame(index=range(n))
    i = 0
    for c, k in zip(c_columns, contSizes):
        # pick the mode, then undo the normalization: alpha * 4 * std + mean
        means, stds = modes[c]
        m = output[:, i+1:i+k].argmax(1)
        s[c] = output[:, i] * 4 * stds[m] + means[m]
        i += k
    for c, k in zip(d_columns, sizes):
        s[c] = np.array(cats[c])[output[:, i:i+k].argmax(1)]
        i += k
    s = s[data.columns]  # same column order as the real data
    if matchRealValues:
        # keep the generator's ordering (which rows are high or low), but give each column the real values:
        # the k-th smallest fake value becomes the real value at the same quantile (training rows only)
        for c in c_columns:
            flag = c + "_missing"
            fake_obs = (s[flag] != "1").to_numpy() if flag in s else np.ones(n, bool)
            real_obs = (data[flag] != "1").to_numpy() if flag in data else np.ones(len(data), bool)
            real_vals = np.sort(data[c].to_numpy()[train_idx][real_obs[train_idx]])
            q = (s.loc[fake_obs, c].rank(method="first").to_numpy() - 0.5) / fake_obs.sum()
            s.loc[fake_obs, c] = np.quantile(real_vals, q, method="inverted_cdf")
    elif clipToRealRange:
        s[c_columns] = s[c_columns].clip(data[c_columns].min(), data[c_columns].max(), axis=1)
    if missingFlags:
        # rows the generator marked as missing get the same fill value the real data used
        for c in c_columns:
            if c + "_missing" in s:
                s.loc[s[c + "_missing"] == "1", c] = fill_values[c]
    if decimalRound is not None:
        # match each column's real precision, so decimals don't give the fakes away
        for c in c_columns:
            s[c] = s[c].round(col_decimals[c])
    if save_csv:
        s.to_csv(Path(__file__).parent / filename, index=False)
        print(f"Saved {len(s)} synthetic rows to {filename}")
    return s


torch.manual_seed(randomness)
Generate, Discriminate = Generator().to(device), Critic().to(device)
optG = torch.optim.Adam(Generate.parameters(), lr=2e-4, betas=(0.5, 0.9), weight_decay=1e-6)
optD = torch.optim.Adam(Discriminate.parameters(), lr=2e-4, betas=(0.5, 0.9), weight_decay=1e-6)

snapshots, d_hist, g_hist = {}, [], []
w_hist, gp_hist = [], []   # per-epoch averages: pure Wasserstein term, raw gradient penalty
auc_hist = []

for ep in range(1, EPOCHS + 1):
    w_sum, gp_sum, n_steps = 0.0, 0.0, 0
    for b in range(0, len(X_train) - BATCH + 1, BATCH):  # train in batches
        # critic: several steps per generator step
        for _ in range(N_CRITIC):
            for i in range(discriminateStrength):
                cond, col, cat = sample_cond(BATCH, log_freq)
                fake = Generate(torch.randn(BATCH, z_dim, device=device), cond, hard=hardy).detach()
                # training-by-sampling: real rows that have the same categories as the conditions
                real = X_train[[rng.choice(rows_with[j][v]) for j, v in zip(col, cat)]]
                fake, real = torch.cat([fake, cond], 1), torch.cat([real, cond], 1)
                w_loss = Discriminate(fake).mean() - Discriminate(real).mean()   # pure Wasserstein term
                gp = grad_penalty(Discriminate, real, fake)                       # raw penalty (before * LAMBDA)
                d_loss = w_loss + LAMBDA * gp
                optD.zero_grad(); d_loss.backward(); optD.step()
                w_sum += w_loss.item(); gp_sum += gp.item(); n_steps += 1

        # generator: learn to make fakes the critic scores as real
        cond, col, cat = sample_cond(BATCH, log_freq)
        fake_g = Generate(torch.randn(BATCH, z_dim, device=device), cond, hard=hardy)
        g_loss = -Discriminate(torch.cat([fake_g, cond], 1)).mean()
        # condition loss: also make the category each row was asked for
        loss = g_loss + cond_loss(Generate.noise, col, cat)
        if penalizeSum:
            # penalty uses the generator's own output (fake_g), so gradients reach the generator
            loss = loss + sumPenalty * identity_gap(fake_g).abs().mean()
        optG.zero_grad(); loss.backward(); optG.step()

    w_avg, gp_avg = w_sum / max(n_steps, 1), gp_sum / max(n_steps, 1)
    d_hist.append(d_loss.item()); g_hist.append(g_loss.item())
    w_hist.append(w_avg); gp_hist.append(gp_avg)

    if CHECK > 0 and ep % CHECK == 0:
        auc_tr = critic_auc(Discriminate, Generate, train_idx)
        auc_te = critic_auc(Discriminate, Generate, test_idx)
        auc_hist.append((ep, auc_tr, auc_te))
        print(f"epoch {ep:4d} | train AUC={auc_tr:.3f} | test AUC={auc_te:.3f} | W loss={w_avg:.4f} | penalty={gp_avg:.4f}")

    if ep in snapshot_epochs:
        snapshots[ep] = generateFakeData(Generate, creationNumber)

final = generateFakeData(Generate, creationNumber, save_csv=True, filename=outputLocation)

def detection_scores(real_df, fake_df, seed=randomness, folds=5):
    """Train classifiers to tell real rows (1) from fake rows (0). AUC 0.5 = can't tell."""
    n = min(len(real_df), len(fake_df))  # same number of real and fake rows
    both = pd.concat([real_df.sample(n, random_state=seed),
                      fake_df.sample(n, random_state=seed)], ignore_index=True)
    both = pd.get_dummies(both, columns=[c for c in d_columns if c in both]).astype(float)
    y = np.r_[np.ones(n), np.zeros(n)]

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=seed),
        "k-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Neural net (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=500,
                                                                          early_stopping=True, random_state=seed)),
    }
    # 5 folds, repeated 3 times with different shuffles: one unlucky split can't swing the result
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=3, random_state=seed + 1)  # different seed from .sample(), or folds line up with hospitals
    results = {}
    print("\ndetection AUC (0.5 = indistinguishable, 1.0 = obviously fake)")
    for name, model in models.items():
        s = cross_val_score(model, both, y, cv=cv, scoring="roc_auc")
        results[name] = (s.mean(), s.std())
        print(f"  {name:<20} {s.mean():.3f} ± {s.std():.3f}")
    worst = max(results, key=lambda k: results[k][0])
    print(f"  strongest detector: {worst} ({results[worst][0]:.3f})")
    return results
det = detection_scores(data[original_columns], final[original_columns])

# how far each row is from the exact identity sum = exponential + normal + binomial + poisson
def sum_gap(t):
    return (t["sum"] - t["exponential"] - t["normal"]
            - pd.to_numeric(t["binomial"]).round().astype(int) - pd.to_numeric(t["poisson"]).round().astype(int)).abs()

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
    # same bins for real and fake; whole-number columns get bins centered on integers (no comb pattern)
    lo, hi = data[col].min(), data[col].max()
    if col_decimals[col] == 0:
        width = max(1, np.ceil((hi - lo) / 30))
        bins = np.arange(lo - 0.5, hi + width, width)
    else:
        bins = np.histogram_bin_edges(data[col], bins=30)
    fig, axes = make_grid(len(eps) + 1, sharex=True, sharey=False)
    axes[0].hist(data[col], bins=bins, density=True); axes[0].set_title(f"real {col}", fontsize=10)
    for ax, ep in zip(axes[1:], eps):
        ax.hist(snapshots[ep][col], bins=bins, density=True)
        ax.hist(data[col], bins=bins, density=True, histtype="step", color="black", linewidth=0.8)  # real outline
        ax.set_title(f"epoch {ep} (black = real)", fontsize=10)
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

# detection AUC per classifier
names = list(det)
means = [det[k][0] for k in names]; stds = [det[k][1] for k in names]
plt.figure(figsize=(6, 4.5))
plt.barh(names, means, xerr=stds, capsize=4)
plt.axvline(0.5, color="gray", linestyle="--", label="can't tell (0.5)")
plt.xlim(0.4, 1.0); plt.xlabel("detection AUC (real vs. fake)"); plt.legend()
plt.tight_layout(); plt.show()