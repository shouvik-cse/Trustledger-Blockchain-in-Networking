"""Generate LaTeX tables (paper/tables.tex) directly from results/*.json."""
import json
import os

import numpy as np

R = "results"
sec = json.load(open(f"{R}/security.json"))
NAMES = {"none": "No defense", "local": "Local watchdog", "avg": "Shared average",
         "cbr_offchain": "CBR off-chain", "trustledger": "\\textbf{TrustLedger}",
         "tl_nocred": "\\quad w/o credibility", "tl_noforget": "\\quad w/o forgetting"}
SC = ["greyhole", "onoff", "smartliar", "sybil"]


def ms(rs, k):
    v = [np.mean(r[k][-10:]) for r in rs]
    return np.mean(v), np.std(v)


lines = []
lines.append(r"\begin{table*}[t]\centering\caption{Steady-state security results (mean over the last 10 epochs, "
             r"10 seeds; PDR shown as mean$\pm$std). TPR is measured over insiders that carried transit traffic.}"
             r"\label{tab:security}\setlength{\tabcolsep}{3.4pt}\footnotesize")
lines.append(r"\begin{tabular}{l" + "ccc" * 4 + "}\\toprule")
lines.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{t}}}" for t in
             ["Grey-hole + bad-mouthing", "On-off", "Smart liars (30\\%)", "Sybil (40 ids)"]) + r"\\")
lines.append("".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(4)))
lines.append("Scheme & " + " & ".join(["PDR & TPR & FPR"] * 4) + r"\\\midrule")
for k in ["none", "local", "avg", "cbr_offchain", "trustledger", "tl_nocred", "tl_noforget"]:
    cells = []
    for sc in SC:
        rs = sec[sc][k]
        p, ps = ms(rs, "pdr"); t, _ = ms(rs, "tpr_exposed"); f, _ = ms(rs, "fpr")
        cells += [f"{p:.3f}$\\pm${ps:.2f}", f"{t:.2f}", f"{f:.3f}"]
    if k == "tl_nocred":
        lines.append(r"\midrule")
    lines.append(NAMES[k] + " & " + " & ".join(cells) + r"\\")
lines.append(r"\bottomrule\end{tabular}\end{table*}")

c = json.load(open(f"{R}/crypto.json"))
lines.append(r"\begin{table}[t]\centering\caption{Measured ledger costs (Python~3.13, \texttt{cryptography} ECDSA P-256, single core).}"
             r"\label{tab:crypto}\footnotesize\begin{tabular}{rrrrr}\toprule")
lines.append(r"Tx/block & Build (ms) & Validate (ms) & Block (KB) & Merkle proof (B)\\\midrule")
for r in c["blocks"]:
    lines.append(f"{r['ntx']} & {r['build_ms']:.2f} & {r['validate_ms']:.1f} & {r['block_bytes']/1e3:.1f} & {r['merkle_proof_bytes']}\\\\")
lines.append(r"\midrule\multicolumn{5}{l}{ECDSA sign %.3f ms, verify %.3f ms; ledger authentication %.3f ms}\\" %
             (c["sign_ms"], c["verify_ms"], c["auth_local_ms"]))
lines.append(r"\bottomrule\end{tabular}\end{table}")

cs = json.load(open(f"{R}/consensus.json"))
lines.append(r"\begin{table}[t]\centering\caption{PBFT under Byzantine validators ($n=7$, $f=2$, 100 tx/block, 200 runs).}"
             r"\label{tab:byz}\footnotesize\begin{tabular}{lccc}\toprule Case & Commit rate & Latency (ms) & View changes\\\midrule")
for r in cs["byz"]:
    lat = f"{r['lat_mean']:.1f}" if r["lat_mean"] else "--"
    lines.append(f"{r['case']} & {r['commit_rate']*100:.0f}\\% & {lat} & {r['view_changes']:.0f}\\\\")
lines.append(r"\bottomrule\end{tabular}\end{table}")
os.makedirs("paper", exist_ok=True)
open("paper/tables.tex", "w").write("\n".join(lines) + "\n")

# key numbers for the text
au = json.load(open(f"{R}/auth.json"))
e2e = json.load(open(f"{R}/ledger_e2e.json"))
sw = json.load(open(f"{R}/sweep.json"))
key = {"auth": au, "e2e": e2e, "pow": cs["pow"], "pow_rate": c["pow_hashrate_hs"],
       "frac40_tl_pdr": float(np.mean([x["pdr"] for x in sw["frac"]["0.4"]["trustledger"]])),
       "frac40_local_pdr": float(np.mean([x["pdr"] for x in sw["frac"]["0.4"]["local"]])),
       "scale": cs["scale"], "blocksize": cs["blocksize"]}
json.dump(key, open(f"{R}/key_numbers.json", "w"), indent=1)
print(open("paper/tables.tex").read()[:1500])
print(json.dumps({k: key[k] for k in ["frac40_tl_pdr", "frac40_local_pdr", "pow_rate"]}))
