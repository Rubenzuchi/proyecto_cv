"""Draws the figure of the report from the logged results (values copied from results/summary.md)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

epochs = [0, 1, 2, 3, 4, 5]
val_cer = [38.89, 33.22, 29.38, 27.66, 28.98, 30.07]
val_wer = [87.00, 69.68, 64.98, 60.29, 61.01, 60.65]
levels = ["Original", "Easy", "Medium", "Hard"]
before = [42.0, 41.3, 54.4, 66.6]
after = [30.4, 29.7, 40.6, 61.0]

fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.6))
ax[0].plot(epochs, val_cer, "o-", label="capped CER")
ax[0].plot(epochs, val_wer, "s--", label="WER")
ax[0].axvline(3, color="gray", ls=":", lw=1)
ax[0].set_xlabel("epoch (0 = before fine-tuning)")
ax[0].set_ylabel("error [%]")
ax[0].set_title("(a) Validation, 13 paragraphs", fontsize=9)
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

x = range(len(levels))
w = 0.38
ax[1].bar([i - w / 2 for i in x], before, w, label="before")
ax[1].bar([i + w / 2 for i in x], after, w, label="after")
ax[1].set_xticks(list(x))
ax[1].set_xticklabels(levels)
ax[1].set_ylabel("capped CER [%]")
ax[1].set_title("(b) Held-out, 36 paragraphs", fontsize=9)
ax[1].legend(fontsize=8)
ax[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig_results.pdf")
