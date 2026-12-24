"""Generate figures for the report from results/ (run after run_experiments.py)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else "results"; F = os.path.join(out, "figures"); os.makedirs(F, exist_ok=True)
R = json.load(open(os.path.join(out, "results.json")))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
BLUE, ORG, GRN, GRY, RED = "#2F5D8A", "#D9822B", "#3A8F5C", "#8A8A8A", "#B8473E"

# Fig 1 architecture
fig, ax = plt.subplots(figsize=(9.2, 5.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, t, c="#EAF1F8", ec=BLUE, fs=7.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=c, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
def arr(x1, y1, x2, y2, c="#444", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, ls=ls))
ax.text(1, 60, "Hospital-hosted boundary (NFR-01): no external network calls", fontsize=8, color=GRY, style="italic")
ax.add_patch(FancyBboxPatch((0.5, 1), 99, 57.5, boxstyle="round,pad=0.2", fc="none", ec=GRY, lw=1, ls="--"))
box(2, 42, 15, 10, "Discharge records\n(synthetic cohort)", "#F3F3F3", GRY)
box(22, 42, 16, 10, "Ingest & validate\nFR-01", c="#EAF1F8")
box(22, 27, 16, 8, "Quarantine store\n(reasons logged)", "#FBEDEA", RED)
box(43, 42, 16, 10, "Feature builder +\nimputation", "#EAF1F8")
box(64, 42, 16, 10, "Risk model\n(versioned) FR-02", "#EAF1F8", BLUE, bold=True)
box(64, 27, 16, 8, "Explanations +\nintervals FR-05", "#EAF1F8")
box(43, 27, 16, 8, "Safety-net rules\nSR-01 (B1)", "#FDF1E3", ORG)
box(43, 12, 16, 9, "Capacity allocator\nFR-04 (top-K)", "#FDF1E3", ORG)
box(84, 42, 14, 10, "Navigator API /\ndashboard NFR-03", "#E8F4EC", GRN)
box(84, 27, 14, 8, "Navigators\n(accept/override)", "#E8F4EC", GRN)
box(84, 12, 14, 9, "Audit store\nFR-06", "#E8F4EC", GRN)
box(64, 12, 16, 9, "Monitoring store +\nalerts NFR-04", "#F2ECF8", "#7B5EA7")
box(22, 12, 16, 9, "Recalibration engine\nFR-03 (CV-accepted)", "#F2ECF8", "#7B5EA7")
box(2, 12, 16, 9, "Subgroup gate MR-02\n+ model registry", "#F2ECF8", "#7B5EA7")
box(2, 27, 16, 8, "Governance board\n(approves releases)", "#F3F3F3", GRY)
arr(17, 47, 22, 47); arr(38, 47, 43, 47); arr(59, 47, 64, 47); arr(30, 42, 30, 35, RED)
arr(72, 42, 72, 35); arr(80, 47, 84, 47); arr(91, 42, 91, 35); arr(91, 27, 91, 21)
arr(51, 42, 51, 35, ORG); arr(51, 27, 51, 21, ORG); arr(59, 16.5, 64, 16.5, "#7B5EA7", "--")
arr(72, 27, 72, 21, "#7B5EA7", "--"); ax.plot([72, 72, 30], [12, 8, 8], c="#7B5EA7", ls="--", lw=1.1); arr(30, 8, 30, 12, "#7B5EA7", "--"); arr(22, 16.5, 18, 16.5, "#7B5EA7")
arr(10, 21, 10, 27, GRY); arr(18, 31, 22, 31, GRY, "--")
ax.text(50, 3.2, "Solid: scoring path   |   Dashed: monitoring/governance path\nFallback (NFR-02): if no released model or gate BLOCK, serve previous release, else safety-net rules only.", ha="center", fontsize=7.4, color="#333")
fig.savefig(os.path.join(F, "fig1_architecture.png"), bbox_inches="tight"); plt.close(fig)

# Fig 2 calibration + replicates
d = pd.read_csv(os.path.join(out, "calibration_deciles.csv")); fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5))
ax[0].plot([0, .2], [0, .2], "k:", lw=1); ax[0].plot(d.b2, d.obs, "o-", c=RED, label="B2 unmodified"); ax[0].plot(d["eq"], d.obs, "s-", c=BLUE, label="EquiPP (recalibrated)")
ax[0].set_xlabel("Mean predicted risk (decile)"); ax[0].set_ylabel("Observed PHU rate"); ax[0].legend(frameon=False); ax[0].set_title("(a) Calibration by decile, test set")
rp = pd.read_csv(os.path.join(out, "replicates_calibration.csv"))
for m_, c_ in (("B2", RED), ("EquiPP", BLUE)):
    x = rp[rp.model == m_]; ax[1].scatter(x.citl, x.slope, c=c_, label=m_, s=18, alpha=.8)
ax[1].axhspan(.9, 1.1, xmin=0, xmax=1, color=GRN, alpha=.12); ax[1].axvspan(-.05, .05, color=GRN, alpha=.12)
ax[1].set_xlabel("Calibration intercept (CITL)"); ax[1].set_ylabel("Calibration slope"); ax[1].legend(frameon=False); ax[1].set_title(f"(b) {len(rp)//2} replicate cohorts; green = FR-03 region")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_calibration.png")); plt.close(fig)

# Fig 3 gate power
g = pd.read_csv(os.path.join(out, "gate_power.csv")); order = ["none", "mild", "moderate", "severe"]
fig, ax = plt.subplots(figsize=(6.6, 3.4)); w = .2
for i, (rule, col, lab, key) in enumerate([("point", RED, "Point rule: BLOCK", lambda x: (x.decision == "BLOCK").mean()), ("ci", BLUE, "CI rule: BLOCK", lambda x: (x.decision == "BLOCK").mean()),
                                            ("ci", "#7FA6CC", "CI rule: BLOCK or REVIEW (Black)", lambda x: x.black_flagged.mean())]):
    v = [key(g[(g.rule == rule) & (g.scenario == s)]) for s in order]; ax.bar(np.arange(4) + (i - 1) * w * 1.1, v, w, color=col, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels(["none", "mild", "moderate", "severe"]); ax.set_xlabel("Injected Black-subgroup shift"); ax.set_ylabel("Proportion of replicates"); ax.legend(frameon=False, fontsize=7, loc="center left")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig3_gate_power.png")); plt.close(fig)

# Fig 4 equity
f = pd.read_csv(os.path.join(out, "fairness_by_group.csv")); e4 = R["E4_flagging"]; fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.5)); gr = ["Black", "Hispanic", "White", "Other"]
x = np.arange(4); ax[0].bar(x - .2, [e4["B1_rule"][f"capture_{k}"] for k in gr], .4, color=GRY, label="B1 rule (10.3% flagged)"); ax[0].bar(x + .2, [e4["EquiPP_K15"][f"capture_{k}"] for k in gr], .4, color=BLUE, label="EquiPP K=15%")
ax[0].set_xticks(x); ax[0].set_xticklabels(gr); ax[0].set_ylabel("Share of PHU events captured"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Capture by race group")
ff = f.set_index("group").loc[gr]; ax[1].bar(x - .2, ff.citl_B2, .4, color=RED, label="B2 unmodified"); ax[1].bar(x + .2, ff.citl_EquiPP, .4, color=BLUE, label="EquiPP")
ax[1].axhline(0, c="k", lw=.8); ax[1].axhspan(-.2, .2, color=GRN, alpha=.12); ax[1].set_xticks(x); ax[1].set_xticklabels(gr); ax[1].set_ylabel("Calibration intercept (CITL)"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) Group calibration-in-the-large")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig4_equity.png")); plt.close(fig)

# Fig 5 monitoring
m = pd.read_csv(os.path.join(out, "monitoring_runs.csv")); fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3))
for sc, c in (("none", GRY), ("prior_shift", ORG), ("slope_decay", RED), ("subgroup_shift", BLUE), ("coding", GRN)):
    s = m[m.scenario == sc].groupby("month")[["calibration_slope", "calibration_intercept"]].mean()
    ax[0].plot(s.index, s.calibration_slope, c=c, label=sc); ax[1].plot(s.index, s.calibration_intercept, c=c, label=sc)
for a, (lo, hi), yl in ((ax[0], (.8, 1.2), "Monthly calibration slope"), (ax[1], (-.15, .15), "Monthly calibration intercept")):
    a.axhspan(lo, hi, color=GRN, alpha=.12); a.axvline(6.5, c="k", ls=":", lw=1); a.set_xlabel("Month (drift from month 7)"); a.set_ylabel(yl)
ax[0].legend(frameon=False, fontsize=6.5, ncol=2); fig.tight_layout(); fig.savefig(os.path.join(F, "fig5_monitoring.png")); plt.close(fig)

# Fig 6 scalability
s = pd.read_csv(os.path.join(out, "scalability.csv")); fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
for col, c in (("ingest", BLUE), ("explain", ORG), ("audit", GRN), ("total", "k")): ax[0].loglog(s.n, s[col], "o-", c=c, label=col, ms=4)
ax[0].set_xlabel("Records per batch"); ax[0].set_ylabel("Median time (s)"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Stage time (1 vCPU)")
ax[1].plot(s.n, s.peak_rss_mb, "o-", c=RED, ms=4); ax[1].set_xscale("log"); ax[1].set_xlabel("Records per batch"); ax[1].set_ylabel("Peak RSS (MB)"); ax[1].set_title("(b) Peak process memory")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig6_scalability.png")); plt.close(fig)
print("figures written to", F)
