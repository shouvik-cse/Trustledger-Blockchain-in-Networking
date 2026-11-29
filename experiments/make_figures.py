"""Produce all paper figures (PDF + PNG) from results/*.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, F = "results", "figures"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
                     "font.family": "serif", "pdf.fonttype": 42})
# validated categorical palette (fixed order) + distinct markers/dashes as secondary encoding
STY = {
    "trustledger": dict(c="#2a78d6", m="o", ls="-", label="TrustLedger (proposed)"),
    "cbr_offchain": dict(c="#eb6834", m="s", ls="--", label="CBR off-chain"),
    "avg": dict(c="#1baf7a", m="^", ls="-.", label="Shared average"),
    "local": dict(c="#eda100", m="D", ls=":", label="Local watchdog"),
    "none": dict(c="#8a8a85", m="x", ls=(0, (1, 1)), label="No defense"),
    "tl_nocred": dict(c="#e87ba4", m="v", ls="--", label="TL w/o credibility"),
    "tl_noforget": dict(c="#008300", m="P", ls="-.", label="TL w/o forgetting"),
}
TITLES = {"greyhole": "(a) Grey-hole+bad-mouth", "onoff": "(b) On-off attack",
          "smartliar": "(c) Smart liars", "sybil": "(d) 40 Sybils"}


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(f"{F}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def line(ax, x, ys, key, every=5):
    s = STY[key]
    y = np.array(ys)
    m, sd = y.mean(0), y.std(0)
    ax.plot(x, m, color=s["c"], ls=s["ls"], marker=s["m"], ms=3.5, markevery=every, label=s["label"])
    ax.fill_between(x, m - sd, m + sd, color=s["c"], alpha=0.12, lw=0)


sec = json.load(open(f"{R}/security.json"))
main = ["trustledger", "cbr_offchain", "avg", "local", "none"]

# ---- Fig: PDR over epochs, 4 scenarios
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.95), sharey=True)
for ax, sc in zip(axs, TITLES):
    for k in main:
        ys = [r["pdr"] for r in sec[sc][k]]
        line(ax, np.arange(1, len(ys[0]) + 1), ys, k)
    ax.set_title(TITLES[sc]); ax.set_xlabel("Epoch"); ax.set_ylim(-0.02, 1.04)
axs[0].set_ylabel("Packet delivery ratio")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=0.6)
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), frameon=False)
save(fig, "pdr_epochs")

# ---- Fig: ablation detection curves
fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.95))
for ax, sc, tt in zip(axs[:2], ["onoff", "smartliar"], ["(a) On-off: detection", "(b) Smart liars: detection"]):
    for k in ["trustledger", "tl_nocred", "tl_noforget", "local"]:
        ys = [r["tpr_exposed"] for r in sec[sc][k]]
        line(ax, np.arange(1, len(ys[0]) + 1), ys, k)
    ax.set_title(tt); ax.set_xlabel("Epoch"); ax.set_ylim(-0.02, 1.02)
axs[0].set_ylabel("TPR (exposed insiders)")
ax = axs[2]
for k in ["trustledger", "tl_nocred", "tl_noforget", "local"]:
    ys = [r["fpr"] for r in sec["smartliar"][k]]
    line(ax, np.arange(1, len(ys[0]) + 1), ys, k)
ax.set_title("(c) Smart liars: false isolation"); ax.set_xlabel("Epoch"); ax.set_ylabel("FPR (honest isolated)")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=1.0)
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12), frameon=False)
save(fig, "ablation")

# ---- Fig: sweeps
sw = json.load(open(f"{R}/sweep.json"))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.95))
fr = sorted(sw["frac"], key=float)
for k in main:
    m = [np.mean([x["pdr"] for x in sw["frac"][f][k]]) for f in fr]
    sd = [np.std([x["pdr"] for x in sw["frac"][f][k]]) for f in fr]
    s = STY[k]
    axs[0].errorbar([float(f) * 100 for f in fr], m, yerr=sd, color=s["c"], ls=s["ls"], marker=s["m"], ms=4,
                    capsize=2, label=s["label"])
    fp = [np.mean([x["fpr"] for x in sw["frac"][f][k]]) for f in fr]
    axs[1].plot([float(f) * 100 for f in fr], fp, color=s["c"], ls=s["ls"], marker=s["m"], ms=4)
axs[0].set_xlabel("Malicious insiders (%)"); axs[0].set_ylabel("PDR (last 10 epochs)"); axs[0].set_title("(a) Delivery vs. insiders")
axs[1].set_xlabel("Malicious insiders (%)"); axs[1].set_ylabel("FPR"); axs[1].set_title("(b) False isolation")
sy = sorted(sw["sybil"], key=int)
for k in ["trustledger", "cbr_offchain", "avg"]:
    s = STY[k]
    fp = [np.mean([x["fpr"] for x in sw["sybil"][v][k]]) for v in sy]
    axs[2].plot([int(v) for v in sy], fp, color=s["c"], ls=s["ls"], marker=s["m"], ms=4, label=s["label"])
axs[2].set_xlabel("Sybil identities"); axs[2].set_ylabel("FPR"); axs[2].set_title("(c) Sybil bad-mouthing")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=1.0)
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), frameon=False)
save(fig, "sweeps")

# ---- Fig: consensus & authentication
cs = json.load(open(f"{R}/consensus.json"))
au = json.load(open(f"{R}/auth.json"))
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
n = [r["n"] for r in cs["scale"]]
axs[0].plot(n, [r["lat_mean"] for r in cs["scale"]], color="#2a78d6", marker="o", ms=3.5, label="mean")
axs[0].plot(n, [r["lat_p95"] for r in cs["scale"]], color="#2a78d6", ls="--", marker="s", ms=3.5, label="p95")
axs[0].set_xlabel("Validators n"); axs[0].set_ylabel("Commit latency (ms)"); axs[0].set_title("(a) Latency (100 tx/blk)")
axs[0].set_ylim(0, 50); axs[0].legend(frameon=False)
axs[1].plot(n, [r["msgs"] for r in cs["scale"]], color="#2a78d6", marker="o", ms=3.5)
axs[1].set_xlabel("Validators n"); axs[1].set_ylabel("Messages per block"); axs[1].set_title("(b) Messages/block")
nt = [r["ntx"] for r in cs["blocksize"]]
axs[2].plot(nt, [r["tps"] for r in cs["blocksize"]], color="#2a78d6", marker="o", ms=3.5)
axs[2].set_xscale("log"); axs[2].set_xlabel("Transactions per block"); axs[2].set_ylabel("Throughput (tx/s)")
axs[2].set_title("(c) Throughput, n=7")
rho = [r["rho"] * 100 for r in au]
axs[3].plot(rho, [r["tl_success"] * 100 for r in au], **{k: v for k, v in dict(color="#2a78d6", marker="o", ms=3.5).items()}, label="TrustLedger replicas")
axs[3].plot(rho, [r["central_success"] * 100 for r in au], color="#eb6834", ls="--", marker="s", ms=3.5, label="Central CA/OCSP")
axs[3].set_xlabel("DoS drop rate at target (%)"); axs[3].set_ylabel("Auth. success (%)"); axs[3].set_title("(d) Auth. under DoS")
axs[3].legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42))
fig.tight_layout(w_pad=1.0)
save(fig, "consensus_auth")
print("figures written")
