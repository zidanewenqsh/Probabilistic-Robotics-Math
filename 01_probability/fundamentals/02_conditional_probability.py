
"""
Week 01 · Day 02
Conditional Probability, Independence and Total Probability

File:
    01_probability/fundamentals/02_conditional_probability.py

Mathematical model:
    H: obstacle existence (0 or 1)
    C: camera alarm (0 or 1)
    L: LiDAR alarm (0 or 1)

Assumption:
    C and L are conditionally independent given H.

Outputs:
    Symbolic derivations
    Conditional probability matrices
    Sensor fusion metrics
    Monte Carlo verification
    Four visualization panels
"""

from pathlib import Path

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt


# ============================================================
# Experiment parameters
# ============================================================

SEED = 42
NUM_SAMPLES = 100_000

P_OBSTACLE = 0.20

CAMERA_TPR = 0.90
CAMERA_FPR = 0.10

LIDAR_TPR = 0.80
LIDAR_FPR = 0.05

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# ============================================================
# Experiment 01: Symbolic derivation
# ============================================================

def symbolic_derivation():
    """Derive key probability formulas with SymPy."""

    print("\n=== Experiment 01: Symbolic Derivation ===")

    pi, tc, fc, tl, fl = sp.symbols(
        "pi t_C f_C t_L f_L",
        real=True
    )

    # Law of total probability
    p_camera = pi * tc + (1 - pi) * fc

    p_lidar = pi * tl + (1 - pi) * fl

    # Conditional independence given H
    p_both = (
        pi * tc * tl
        + (1 - pi) * fc * fl
    )

    # Covariance of two Bernoulli variables
    covariance = sp.factor(
        p_both - p_camera * p_lidar
    )

    expected_covariance = (
        pi * (1 - pi) * (tc - fc) * (tl - fl)
    )

    assert sp.simplify(
        covariance - expected_covariance
    ) == 0

    # Fusion strategies
    or_tpr = sp.expand(
        1 - (1 - tc) * (1 - tl)
    )

    or_fpr = sp.expand(
        1 - (1 - fc) * (1 - fl)
    )

    and_tpr = tc * tl
    and_fpr = fc * fl

    formulas = {
        "P(Camera=1)": p_camera,
        "P(LiDAR=1)": p_lidar,
        "P(Camera=1, LiDAR=1)": p_both,
        "Cov(Camera, LiDAR)": covariance,
        "OR TPR": or_tpr,
        "OR FPR": or_fpr,
        "AND TPR": and_tpr,
        "AND FPR": and_fpr,
    }

    for name, formula in formulas.items():
        print(f"{name}:")
        sp.pprint(formula)

    # Exact rational substitution
    values = {
        pi: sp.Rational(1, 5),
        tc: sp.Rational(9, 10),
        fc: sp.Rational(1, 10),
        tl: sp.Rational(4, 5),
        fl: sp.Rational(1, 20),
    }

    exact_covariance = covariance.subs(values)

    print("\nExact covariance:", exact_covariance)
    print("Decimal covariance:", exact_covariance.evalf())

    assert exact_covariance == sp.Rational(12, 125)


# ============================================================
# Experiment 02: Joint probability tensor
# ============================================================

def conditional_joint(p_camera, p_lidar):
    """
    Construct P(C,L | H=h).

    Rows: Camera = 0,1
    Columns: LiDAR = 0,1
    """

    camera_distribution = np.array([
        1 - p_camera,
        p_camera
    ])

    lidar_distribution = np.array([
        1 - p_lidar,
        p_lidar
    ])

    # Conditional independence
    joint = np.outer(
        camera_distribution,
        lidar_distribution
    )

    assert np.isclose(joint.sum(), 1.0)

    return joint


def build_probability_model():
    """
    Construct T[h,c,l] = P(H=h,C=c,L=l).
    """

    parameters = [
        P_OBSTACLE,
        CAMERA_TPR,
        CAMERA_FPR,
        LIDAR_TPR,
        LIDAR_FPR
    ]

    if not all(0 <= x <= 1 for x in parameters):
        raise ValueError(
            "All probability parameters must be in [0,1]."
        )

    print("\n=== Experiment 02: Joint Probability Tensor ===")

    # H = 0: no obstacle
    joint_given_h0 = conditional_joint(
        CAMERA_FPR,
        LIDAR_FPR
    )

    # H = 1: obstacle exists
    joint_given_h1 = conditional_joint(
        CAMERA_TPR,
        LIDAR_TPR
    )

    tensor = np.stack([
        (1 - P_OBSTACLE) * joint_given_h0,
        P_OBSTACLE * joint_given_h1
    ])

    assert tensor.shape == (2, 2, 2)
    assert np.isclose(tensor.sum(), 1.0)

    print("P(C,L | H=0):")
    print(joint_given_h0)

    print("\nP(C,L | H=1):")
    print(joint_given_h1)

    print("\nP(H,C,L):")
    print(tensor)

    return tensor


# ============================================================
# Experiment 03: Marginalization and conditioning
# ============================================================

def analyze_probability_model(tensor):
    """Compute marginal and conditional distributions."""

    print("\n=== Experiment 03: Marginalization ===")

    # Sum out Camera and LiDAR
    p_h = tensor.sum(axis=(1, 2))

    # Sum out hidden state H
    p_cl = tensor.sum(axis=0)

    # Sum out LiDAR
    p_c = p_cl.sum(axis=1)

    # Sum out Camera
    p_l = p_cl.sum(axis=0)

    # P(C | L): normalize each column
    p_c_given_l = np.divide(
        p_cl,
        p_l[None, :],
        out=np.full_like(p_cl, np.nan),
        where=p_l[None, :] > 0
    )

    # P(L | C): normalize each row
    p_l_given_c = np.divide(
        p_cl,
        p_c[:, None],
        out=np.full_like(p_cl, np.nan),
        where=p_c[:, None] > 0
    )

    print("P(H):", p_h)
    print("P(C,L):\n", p_cl)
    print("P(C):", p_c)
    print("P(L):", p_l)

    print("\nP(C | L):")
    print(p_c_given_l)

    print("\nP(L | C):")
    print(p_l_given_c)

    # Check normalization
    assert np.allclose(
        p_c_given_l.sum(axis=0),
        np.ones(2)
    )

    assert np.allclose(
        p_l_given_c.sum(axis=1),
        np.ones(2)
    )

    # Covariance of Bernoulli variables
    covariance = (
        p_cl[1, 1]
        - p_c[1] * p_l[1]
    )

    print("\nP(C=1,L=1):", p_cl[1, 1])
    print("P(C=1)P(L=1):", p_c[1] * p_l[1])
    print("Cov(C,L):", covariance)

    assert np.isclose(covariance, 0.096)

    return {
        "p_h": p_h,
        "p_cl": p_cl,
        "p_c": p_c,
        "p_l": p_l,
        "covariance": covariance,
    }


# ============================================================
# Experiment 04: Sensor fusion
# ============================================================

def calculate_fusion_metrics(tensor):
    """Compute TPR, FPR and overall alarm probability."""

    print("\n=== Experiment 04: Sensor Fusion ===")

    # Conditional matrices P(C,L | H)
    conditional_h0 = tensor[0] / (1 - P_OBSTACLE)
    conditional_h1 = tensor[1] / P_OBSTACLE

    # Each mask identifies alarm outcomes
    masks = np.zeros((4, 2, 2), dtype=bool)

    # Camera alarm
    masks[0, 1, :] = True

    # LiDAR alarm
    masks[1, :, 1] = True

    # OR fusion
    masks[2, :, :] = True
    masks[2, 0, 0] = False

    # AND fusion
    masks[3, 1, 1] = True

    names = [
        "Camera",
        "LiDAR",
        "OR Fusion",
        "AND Fusion"
    ]

    tpr = np.array([
        conditional_h1[mask].sum()
        for mask in masks
    ])

    fpr = np.array([
        conditional_h0[mask].sum()
        for mask in masks
    ])

    # Law of total probability
    alarm_probability = (
        P_OBSTACLE * tpr
        + (1 - P_OBSTACLE) * fpr
    )

    print(
        f"{'Strategy':<15}"
        f"{'TPR':>10}"
        f"{'FPR':>10}"
        f"{'Alarm P':>12}"
    )

    for name, t, f, a in zip(
        names, tpr, fpr, alarm_probability
    ):
        print(
            f"{name:<15}"
            f"{t:>10.4f}"
            f"{f:>10.4f}"
            f"{a:>12.4f}"
        )

    expected_tpr = np.array([
        0.90, 0.80, 0.98, 0.72
    ])

    expected_fpr = np.array([
        0.10, 0.05, 0.145, 0.005
    ])

    assert np.allclose(tpr, expected_tpr)
    assert np.allclose(fpr, expected_fpr)

    return names, tpr, fpr, alarm_probability


# ============================================================
# Experiment 05: Monte Carlo sampling
# ============================================================

def monte_carlo_experiment(tensor):
    """
    Sample from the full joint distribution.

    Each trial is an independent draw of (H,C,L).
    C and L are not assumed marginally independent.
    """

    print("\n=== Experiment 05: Monte Carlo ===")

    rng = np.random.default_rng(SEED)

    # Flatten 2x2x2 tensor into 8 probabilities
    probabilities = tensor.ravel()

    outcomes = rng.choice(
        8,
        size=NUM_SAMPLES,
        p=probabilities
    )

    # Decode binary state (H,C,L)
    h = outcomes // 4
    c = (outcomes // 2) % 2
    l = outcomes % 2

    counts = np.bincount(
        outcomes,
        minlength=8
    )

    empirical_tensor = (
        counts.reshape(2, 2, 2) / NUM_SAMPLES
    )

    print("Theoretical tensor:")
    print(tensor)

    print("\nEmpirical tensor:")
    print(empirical_tensor)

    max_error = np.max(
        np.abs(empirical_tensor - tensor)
    )

    print("\nMaximum absolute cell error:", max_error)

    decisions = {
        "Camera": c == 1,
        "LiDAR": l == 1,
        "OR Fusion": (c == 1) | (l == 1),
        "AND Fusion": (c == 1) & (l == 1),
    }

    for name, alarm in decisions.items():

        empirical_tpr = alarm[h == 1].mean()
        empirical_fpr = alarm[h == 0].mean()

        print(
            f"{name:<12}"
            f"TPR={empirical_tpr:.4f}, "
            f"FPR={empirical_fpr:.4f}"
        )

    # A statistical tolerance for this seeded simulation
    assert max_error < 0.01

    return empirical_tensor


# ============================================================
# Experiment 06: Visualization
# ============================================================

def visualize(tensor, stats, metrics, empirical_tensor):

    print("\n=== Experiment 06: Visualization ===")

    names, tpr, fpr, alarm_probability = metrics

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 10),
        constrained_layout=True
    )

    fig.suptitle(
        "Conditional Probability and Robot Sensor Detection",
        fontsize=17,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Plot 01: Marginal joint distribution
    # --------------------------------------------------------

    ax = axes[0, 0]

    matrix = stats["p_cl"]

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=0.7
    )

    ax.set_xticks(
        [0, 1],
        ["LiDAR = 0", "LiDAR = 1"]
    )

    ax.set_yticks(
        [0, 1],
        ["Camera = 0", "Camera = 1"]
    )

    for (i, j), value in np.ndenumerate(matrix):
        ax.text(
            j, i,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=14
        )

    ax.set_title(
        "01. Marginal Joint Distribution P(C,L)"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Probability"
    )

    # --------------------------------------------------------
    # Plot 02: TPR and FPR comparison
    # --------------------------------------------------------

    ax = axes[0, 1]

    x = np.arange(len(names))
    width = 0.36

    ax.bar(
        x - width / 2,
        tpr,
        width,
        label="TPR"
    )

    ax.bar(
        x + width / 2,
        fpr,
        width,
        label="FPR"
    )

    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Probability")

    ax.set_title(
        "02. Detection and False Alarm Rates"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    # --------------------------------------------------------
    # Plot 03: Law of total probability
    # --------------------------------------------------------

    ax = axes[1, 0]

    prior_values = np.linspace(
        0, 1, 201
    )

    for i, name in enumerate(names):

        overall_alarm = (
            prior_values * tpr[i]
            + (1 - prior_values) * fpr[i]
        )

        ax.plot(
            prior_values,
            overall_alarm,
            label=name,
            linewidth=2
        )

    ax.axvline(
        P_OBSTACLE,
        linestyle="--",
        color="gray",
        label="Selected prior"
    )

    ax.set_xlabel(
        "Obstacle prevalence P(H=1)"
    )

    ax.set_ylabel(
        "Overall alarm probability"
    )

    ax.set_title(
        "03. Law of Total Probability"
    )

    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)

    # --------------------------------------------------------
    # Plot 04: Monte Carlo verification
    # --------------------------------------------------------

    ax = axes[1, 1]

    theoretical = tensor.ravel()
    empirical = empirical_tensor.ravel()

    x = np.arange(8)

    labels = [
        f"{h}{c}{l}"
        for h in range(2)
        for c in range(2)
        for l in range(2)
    ]

    ax.bar(
        x - 0.18,
        theoretical,
        0.36,
        label="Theory"
    )

    ax.bar(
        x + 0.18,
        empirical,
        0.36,
        label="Monte Carlo"
    )

    ax.set_xticks(x, labels)
    ax.set_xlabel("Joint outcome (H,C,L)")
    ax.set_ylabel("Probability")

    ax.set_title(
        "04. Eight Joint Outcomes"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    # Save figure
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "02_conditional_probability.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    print("Figure saved:", output_path)

    plt.show()
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():

    symbolic_derivation()

    tensor = build_probability_model()

    stats = analyze_probability_model(tensor)

    metrics = calculate_fusion_metrics(tensor)

    empirical_tensor = monte_carlo_experiment(tensor)

    visualize(
        tensor,
        stats,
        metrics,
        empirical_tensor
    )

    print("\nAll mathematical checks passed.")


if __name__ == "__main__":
    main()