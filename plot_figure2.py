import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

results = {
    "SNLI": {
        "thresholds": [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00],
        "coverage":   [0.9980, 0.9980, 0.9673, 0.9673, 0.8753, 0.8753, 0.8753],
        "accuracy":   [0.6673, 0.6673, 0.6747, 0.6747, 0.7001, 0.7001, 0.7001],
    },
    "MNLI": {
        "thresholds": [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00],
        "coverage":   [1.0000, 1.0000, 0.9747, 0.9747, 0.9247, 0.9247, 0.9247],
        "accuracy":   [0.6653, 0.6653, 0.6689, 0.6689, 0.6835, 0.6835, 0.6835],
    },
    "BoolQ": {
        "thresholds": [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00],
        "coverage":   [0.9993, 0.9993, 0.9247, 0.9233, 0.8220, 0.8220, 0.8220],
        "accuracy":   [0.7872, 0.7872, 0.8061, 0.8073, 0.8225, 0.8225, 0.8225],
    }
}

# Only annotate these thresholds
label_thresholds = {0.50, 0.70, 0.90}

# Manual offsets tuned to avoid overlap
offsets = {
    "SNLI": {
        0.50: (8, -2),
        0.70: (6, -10),
        0.90: (6, -14),
    },
    "MNLI": {
        0.50: (8, -12),
        0.70: (6, -10),
        0.90: (8, 4),
    },
    "BoolQ": {
        0.50: (8, 6),
        0.70: (8, 6),
        0.90: (8, 6),
    }
}

fig, ax = plt.subplots(figsize=(6.8, 4.8))

for dataset_name, vals in results.items():
    x = vals["coverage"]
    y = vals["accuracy"]
    t = vals["thresholds"]

    ax.plot(
        x, y,
        marker="o",
        linewidth=1.5,
        markersize=4.5,
        label=dataset_name
    )

    # label only selected thresholds
    for xi, yi, ti in zip(x, y, t):
        if ti not in label_thresholds:
            continue
        dx, dy = offsets[dataset_name][ti]
        ax.annotate(
            f"{ti:.2f}",
            (xi, yi),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="left",
            fontsize=8
        )

ax.set_xlabel("Coverage")
ax.set_ylabel("Accuracy")
ax.set_xlim(0.81, 1.005)
ax.set_ylim(0.66, 0.83)

ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.3)
ax.legend(loc="upper right", frameon=True)

fig.tight_layout()
fig.savefig("figure2_accuracy_coverage_ieee_clean.png", bbox_inches="tight")
fig.savefig("figure2_accuracy_coverage_ieee_clean.pdf", bbox_inches="tight")
# plt.show()