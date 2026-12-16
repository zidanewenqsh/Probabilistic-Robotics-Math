
"""
Week 01 - Day 01
Probability Space and Probability Axioms

Topics:
    1. Sample space and random events
    2. Probability axioms
    3. Inclusion-exclusion principle
    4. Symbolic probability derivation
    5. Joint probability model
    6. Monte Carlo simulation
    7. Robot sensor fusion

Dependencies:
    SymPy, NumPy, Matplotlib
"""

from pathlib import Path
from itertools import combinations

import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Circle, Rectangle


# ============================================================
# Global Configuration
# ============================================================

RANDOM_SEED = 42
NUM_SAMPLES = 100_000

CAMERA_PROBABILITY = 0.80
LIDAR_PROBABILITY = 0.90
JOINT_PROBABILITY = 0.75

SAVE_FIGURE = True

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# ============================================================
# Utility Functions
# ============================================================

def print_section(title):
    """Print experiment section."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# Experiment 01
# Sample Space and Event Operations
# ============================================================

def experiment_01_sample_space():
    """
    公平骰子实验。

    Omega: 样本空间
    A: 骰子点数为偶数
    B: 骰子点数大于 3
    """

    print_section("Experiment 01: Sample Space and Events")

    omega = sp.FiniteSet(1, 2, 3, 4, 5, 6)

    A = sp.FiniteSet(2, 4, 6)
    B = sp.FiniteSet(4, 5, 6)

    events = {
        "Sample Space": omega,
        "Event A": A,
        "Event B": B,
        "A Union B": A.union(B),
        "A Intersection B": A.intersect(B),
        "A Complement": omega - A,
        "B Complement": omega - B,
        "A Difference B": A - B,
        "B Difference A": B - A,
        "Empty Set": sp.S.EmptySet,
    }

    def probability(event):
        # 仅适用于有限且等概率的样本空间
        return sp.Rational(len(event), len(omega))

    for name, event in events.items():

        p = probability(event)

        print(
            f"{name:<20}"
            f"{str(event):<24}"
            f"P = {str(p):<6}"
            f"({float(p):.4f})"
        )

    # 德摩根定律验证
    de_morgan_1 = (
        omega - A.union(B)
        == (omega - A).intersect(omega - B)
    )

    de_morgan_2 = (
        omega - A.intersect(B)
        == (omega - A).union(omega - B)
    )

    print("\nDe Morgan's Laws:")
    print("First law :", de_morgan_1)
    print("Second law:", de_morgan_2)

    assert de_morgan_1
    assert de_morgan_2

    return omega, A, B


# ============================================================
# Experiment 02
# Probability Axioms
# ============================================================

def experiment_02_probability_axioms():
    """
    使用精确有理数验证有限概率空间的概率公理。

    注意：
    数值或有限集合验证不是一般概率公理的证明。
    """

    print_section("Experiment 02: Probability Axioms")

    omega = frozenset(range(1, 7))

    # 不等概率样本空间：六面有偏骰子
    weights = {
        1: sp.Rational(1, 20),
        2: sp.Rational(2, 20),
        3: sp.Rational(3, 20),
        4: sp.Rational(4, 20),
        5: sp.Rational(5, 20),
        6: sp.Rational(5, 20),
    }

    def probability(event):

        if not event.issubset(omega):
            raise ValueError("Invalid event.")

        return sum(
            (weights[x] for x in event),
            sp.Integer(0)
        )

    # 构建幂集：包含所有可能的事件
    all_events = [
        frozenset(event)
        for size in range(len(omega) + 1)
        for event in combinations(omega, size)
    ]

    # 公理 1：非负性
    non_negativity = all(
        probability(event) >= 0
        for event in all_events
    )

    # 公理 2：归一性
    normalization = probability(omega) == 1

    # 公理 3：验证有限空间中的互斥事件可加性
    additivity = all(
        probability(A | B)
        == probability(A) + probability(B)
        for A in all_events
        for B in all_events
        if A.isdisjoint(B)
    )

    # 验证容斥原理
    inclusion_exclusion = all(
        probability(A | B)
        == probability(A)
        + probability(B)
        - probability(A & B)
        for A in all_events
        for B in all_events
    )

    # 验证补集公式
    complement_rule = all(
        probability(omega - A)
        == 1 - probability(A)
        for A in all_events
    )

    # 验证概率单调性
    monotonicity = all(
        probability(A) <= probability(B)
        for A in all_events
        for B in all_events
        if A.issubset(B)
    )

    results = {
        "Non-negativity": non_negativity,
        "Normalization": normalization,
        "Finite additivity": additivity,
        "Inclusion-exclusion": inclusion_exclusion,
        "Complement rule": complement_rule,
        "Monotonicity": monotonicity,
    }

    print("Number of elementary outcomes:", len(omega))
    print("Number of possible events:", len(all_events))

    print("\nProbability weights:")

    for outcome, p in weights.items():
        print(f"Outcome {outcome}: {p}")

    print("\nVerification results:")

    for name, result in results.items():
        print(f"{name:<25}: {result}")

    assert all(results.values())

    # 对比有偏骰子与公平骰子
    A = frozenset({2, 4, 6})

    print("\nEvent A = {2, 4, 6}")
    print("Fair dice probability:", sp.Rational(3, 6))
    print("Biased dice probability:", probability(A))


# ============================================================
# Experiment 03
# Symbolic Derivation Using SymPy
# ============================================================

def experiment_03_symbolic_derivation():
    """
    从三个已知概率推导四种联合结果的概率。

    a = P(A)
    b = P(B)
    c = P(A intersection B)

    p00: 两种传感器均未检测到
    p01: 仅 LiDAR 检测到
    p10: 仅 Camera 检测到
    p11: 两种传感器均检测到
    """

    print_section("Experiment 03: Symbolic Probability Derivation")

    a, b, c = sp.symbols(
        "a b c",
        real=True
    )

    p00, p01, p10, p11 = sp.symbols(
        "p00 p01 p10 p11",
        real=True
    )

    # 根据概率模型建立四个方程
    equations = [
        sp.Eq(p10 + p11, a),
        sp.Eq(p01 + p11, b),
        sp.Eq(p11, c),
        sp.Eq(p00 + p01 + p10 + p11, 1),
    ]

    print("\nProbability equations:")

    for equation in equations:
        sp.pprint(equation)

    # 转换为矩阵方程 M * p = rhs
    M, rhs = sp.linear_eq_to_matrix(
        equations,
        [p00, p01, p10, p11]
    )

    print("\nCoefficient matrix M:")
    sp.pprint(M)

    print("\nRight-hand-side vector:")
    sp.pprint(rhs)

    # 使用符号线性代数求解
    solution_vector = M.LUsolve(rhs)

    print("\nSymbolic solution:")

    for name, expression in zip(
        [p00, p01, p10, p11],
        solution_vector
    ):
        sp.pprint(
            sp.Eq(name, sp.simplify(expression))
        )

    # 联合概率矩阵
    joint_matrix = sp.Matrix([
        [solution_vector[0], solution_vector[1]],
        [solution_vector[2], solution_vector[3]]
    ])

    print("\nSymbolic joint probability matrix:")
    sp.pprint(joint_matrix)

    # 推导不同事件概率
    p_union = sp.simplify(
        solution_vector[1]
        + solution_vector[2]
        + solution_vector[3]
    )

    p_exactly_one = sp.simplify(
        solution_vector[1]
        + solution_vector[2]
    )

    p_neither = sp.simplify(solution_vector[0])

    p_total = sp.simplify(sum(solution_vector))

    print("\nDerived probability formulas:")

    print("P(A union B)       =", p_union)
    print("P(Exactly one)     =", p_exactly_one)
    print("P(Neither detects) =", p_neither)
    print("Total probability  =", p_total)

    # 精确符号验证
    assert sp.simplify(
        p_union - (a + b - c)
    ) == 0

    assert p_total == 1

    # 代入具体参数，保持精确分数
    parameters = {
        a: sp.Rational(4, 5),
        b: sp.Rational(9, 10),
        c: sp.Rational(3, 4),
    }

    exact_matrix = joint_matrix.subs(parameters)

    print("\nExact numerical probability matrix:")
    sp.pprint(exact_matrix)

    print("\nFloating-point probability matrix:")
    sp.pprint(exact_matrix.evalf(4))

    # 联合概率的合法范围
    lower_bound = sp.Max(0, a + b - 1)
    upper_bound = sp.Min(a, b)

    print("\nFrechet bounds:")

    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)

    print("\nSubstituted bounds:")

    print("Lower:", lower_bound.subs(parameters))
    print("Upper:", upper_bound.subs(parameters))


# ============================================================
# Experiment 04
# Numerical Probability Model
# ============================================================

def build_joint_probability(a, b, c):
    """
    构建双传感器联合概率矩阵。

    行：Camera 状态
    列：LiDAR 状态

             LiDAR=0   LiDAR=1
    Cam=0      p00       p01
    Cam=1      p10       p11
    """

    parameters = np.array([a, b, c], dtype=float)

    if not np.all(np.isfinite(parameters)):
        raise ValueError("Probabilities must be finite.")

    if not (0.0 <= a <= 1.0):
        raise ValueError("Invalid Camera probability.")

    if not (0.0 <= b <= 1.0):
        raise ValueError("Invalid LiDAR probability.")

    lower_bound = max(0.0, a + b - 1.0)
    upper_bound = min(a, b)

    tolerance = 1e-12

    if not (
        lower_bound - tolerance
        <= c
        <= upper_bound + tolerance
    ):
        raise ValueError(
            f"Invalid joint probability: {c}. "
            f"Expected [{lower_bound:.4f}, "
            f"{upper_bound:.4f}]."
        )

    joint = np.array([
        [1.0 - a - b + c, b - c],
        [a - c, c],
    ])

    # 消除边界上的微小浮点误差
    joint = np.maximum(joint, 0.0)

    joint /= joint.sum()

    assert np.all(joint >= 0.0)
    assert np.isclose(joint.sum(), 1.0)
    assert np.isclose(joint[1, :].sum(), a)
    assert np.isclose(joint[:, 1].sum(), b)

    return joint


def experiment_04_probability_model():

    print_section("Experiment 04: Joint Probability Model")

    joint = build_joint_probability(
        CAMERA_PROBABILITY,
        LIDAR_PROBABILITY,
        JOINT_PROBABILITY
    )

    print("\nJoint probability matrix:")
    print(joint)

    print("\nCamera marginal probabilities:")
    print(joint.sum(axis=1))

    print("\nLiDAR marginal probabilities:")
    print(joint.sum(axis=0))

    print("\nFusion probabilities:")

    print(f"OR fusion     : {1.0 - joint[0, 0]:.4f}")
    print(f"AND fusion    : {joint[1, 1]:.4f}")
    print(f"Both miss     : {joint[0, 0]:.4f}")

    print(
        f"Exactly one   : "
        f"{joint[0, 1] + joint[1, 0]:.4f}"
    )

    # 非法概率模型测试
    print("\nInvalid model test:")

    try:
        build_joint_probability(0.8, 0.9, 0.4)

    except ValueError as error:
        print(error)

    else:
        raise AssertionError(
            "Invalid model was not rejected."
        )

    return joint


# ============================================================
# Experiment 05
# Monte Carlo Simulation
# ============================================================

def experiment_05_monte_carlo(joint):
    """
    对联合样本空间进行随机采样。

    不额外假设 Camera 和 LiDAR 独立。
    不同次试验之间采用独立同分布假设。
    """

    print_section("Experiment 05: Monte Carlo Simulation")

    rng = np.random.default_rng(RANDOM_SEED)

    probabilities = joint.ravel()

    # 联合结果编码：
    # 0 -> (0, 0)
    # 1 -> (0, 1)
    # 2 -> (1, 0)
    # 3 -> (1, 1)

    outcomes = rng.choice(
        4,
        size=NUM_SAMPLES,
        p=probabilities
    )

    camera = outcomes // 2
    lidar = outcomes % 2

    # 各种事件的示性函数
    event_camera = camera == 1
    event_lidar = lidar == 1

    event_union = event_camera | event_lidar

    event_intersection = event_camera & event_lidar

    event_neither = ~event_union

    event_exactly_one = event_camera ^ event_lidar

    event_masks = {
        "Camera detects": event_camera,
        "LiDAR detects": event_lidar,
        "At least one detects": event_union,
        "Both detect": event_intersection,
        "Neither detects": event_neither,
        "Exactly one detects": event_exactly_one,
    }

    theoretical = {
        "Camera detects": joint[1, :].sum(),
        "LiDAR detects": joint[:, 1].sum(),
        "At least one detects": 1.0 - joint[0, 0],
        "Both detect": joint[1, 1],
        "Neither detects": joint[0, 0],
        "Exactly one detects": joint[0, 1] + joint[1, 0],
    }

    empirical = {
        name: mask.mean()
        for name, mask in event_masks.items()
    }

    print(f"\nNumber of trials: {NUM_SAMPLES:,}")

    print(
        f"\n{'Event':<24}"
        f"{'Theory':>12}"
        f"{'Empirical':>12}"
        f"{'Abs Error':>12}"
    )

    for name in event_masks:

        true_p = theoretical[name]
        estimated_p = empirical[name]

        error = abs(true_p - estimated_p)

        print(
            f"{name:<24}"
            f"{true_p:>12.6f}"
            f"{estimated_p:>12.6f}"
            f"{error:>12.6f}"
        )

    # 联合概率经验分布
    counts = np.bincount(
        outcomes,
        minlength=4
    )

    empirical_joint = (
        counts.reshape(2, 2) / NUM_SAMPLES
    )

    # 逐步计算实验频率
    sample_indices = np.arange(
        1,
        NUM_SAMPLES + 1
    )

    running_camera = (
        np.cumsum(event_camera) / sample_indices
    )

    running_lidar = (
        np.cumsum(event_lidar) / sample_indices
    )

    running_union = (
        np.cumsum(event_union) / sample_indices
    )

    running_intersection = (
        np.cumsum(event_intersection) / sample_indices
    )

    return {
        "theoretical": theoretical,
        "empirical": empirical,
        "empirical_joint": empirical_joint,
        "counts": counts,
        "sample_indices": sample_indices,
        "running_camera": running_camera,
        "running_lidar": running_lidar,
        "running_union": running_union,
        "running_intersection": running_intersection,
    }


# ============================================================
# Experiment 06 & 07
# Mathematical Visualization
# ============================================================

def visualize_experiments(joint, results):

    print_section("Experiment 06 & 07: Visualization")

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15, 16),
        constrained_layout=True
    )

    fig.suptitle(
        "Probability Fundamentals and Robot Sensor Fusion",
        fontsize=20,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Plot 01: Sample Space and Venn Diagram
    # --------------------------------------------------------

    ax = axes[0, 0]

    ax.add_patch(
        Rectangle(
            (0, 0),
            10,
            6,
            fill=False,
            linewidth=1.5
        )
    )

    ax.add_patch(
        Circle(
            (3.7, 3),
            2.25,
            alpha=0.25,
            linewidth=2,
            label="Event A: Even"
        )
    )

    ax.add_patch(
        Circle(
            (6.3, 3),
            2.25,
            alpha=0.25,
            linewidth=2,
            label="Event B: Greater than 3"
        )
    )

    ax.text(2.7, 3, "2", fontsize=19, ha="center")
    ax.text(5.0, 3.5, "4", fontsize=19, ha="center")
    ax.text(5.0, 2.5, "6", fontsize=19, ha="center")
    ax.text(7.3, 3, "5", fontsize=19, ha="center")

    ax.text(0.7, 0.6, "1", fontsize=19)
    ax.text(9.0, 0.6, "3", fontsize=19)

    ax.text(
        0.3,
        5.5,
        r"$\Omega$",
        fontsize=18
    )

    ax.text(2.7, 4.1, "A", fontsize=16)
    ax.text(7.0, 4.1, "B", fontsize=16)

    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 6.2)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title("01. Sample Space and Events")
    ax.legend(loc="upper center", fontsize=9)

    # --------------------------------------------------------
    # Plot 02: Joint Probability Matrix
    # --------------------------------------------------------

    ax = axes[0, 1]

    image = ax.imshow(
        joint,
        vmin=0,
        vmax=1
    )

    outcome_names = [
        ["Neither", "LiDAR only"],
        ["Camera only", "Both"]
    ]

    for row in range(2):
        for col in range(2):

            p = joint[row, col]

            ax.text(
                col,
                row,
                f"{outcome_names[row][col]}\n{p:.3f}",
                ha="center",
                va="center",
                fontsize=14,
                bbox=dict(
                    facecolor="white",
                    alpha=0.75,
                    edgecolor="none"
                )
            )

    ax.set_xticks([0, 1], ["LiDAR = 0", "LiDAR = 1"])
    ax.set_yticks([0, 1], ["Camera = 0", "Camera = 1"])

    ax.set_title("02. Joint Probability Matrix")

    fig.colorbar(
        image,
        ax=ax,
        label="Probability"
    )

    # --------------------------------------------------------
    # Plot 03: Theoretical vs Empirical Distribution
    # --------------------------------------------------------

    ax = axes[1, 0]

    x = np.arange(4)
    width = 0.36

    theory = joint.ravel()
    empirical = results["empirical_joint"].ravel()

    ax.bar(
        x - width / 2,
        theory,
        width,
        label="Theoretical"
    )

    ax.bar(
        x + width / 2,
        empirical,
        width,
        label="Monte Carlo"
    )

    ax.set_xticks(
        x,
        ["Neither", "LiDAR only", "Camera only", "Both"]
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Probability")

    ax.set_title(
        "03. Theoretical vs Empirical Distribution"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # --------------------------------------------------------
    # Plot 04: Monte Carlo Convergence
    # --------------------------------------------------------

    ax = axes[1, 1]

    n = results["sample_indices"]

    # 对数间隔下采样仅用于绘图，提高绘制效率
    plot_indices = np.unique(
        np.geomspace(
            1,
            NUM_SAMPLES,
            min(NUM_SAMPLES, 3000)
        ).astype(int) - 1
    )

    curves = [
        ("Camera", "running_camera",
         joint[1, :].sum()),

        ("LiDAR", "running_lidar",
         joint[:, 1].sum()),

        ("OR fusion", "running_union",
         1.0 - joint[0, 0]),

        ("AND fusion", "running_intersection",
         joint[1, 1])
    ]

    for label, key, true_p in curves:

        line, = ax.plot(
            n[plot_indices],
            results[key][plot_indices],
            linewidth=1.4,
            label=label
        )

        ax.axhline(
            true_p,
            linestyle="--",
            color=line.get_color(),
            alpha=0.65
        )

    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)

    ax.set_xlabel("Number of trials")
    ax.set_ylabel("Empirical probability")

    ax.set_title("04. Monte Carlo Convergence")

    ax.grid(alpha=0.25)
    ax.legend()

    # --------------------------------------------------------
    # Plot 05: Frechet Bounds
    # --------------------------------------------------------

    ax = axes[2, 0]

    a = CAMERA_PROBABILITY
    b = LIDAR_PROBABILITY
    c = JOINT_PROBABILITY

    lower_bound = max(0.0, a + b - 1.0)
    upper_bound = min(a, b)

    c_values = np.linspace(
        lower_bound,
        upper_bound,
        300
    )

    union_values = a + b - c_values
    intersection_values = c_values

    miss_values = 1.0 - a - b + c_values

    exactly_one_values = a + b - 2.0 * c_values

    ax.plot(
        c_values,
        union_values,
        label="At least one detects"
    )

    ax.plot(
        c_values,
        intersection_values,
        label="Both detect"
    )

    ax.plot(
        c_values,
        miss_values,
        label="Both miss"
    )

    ax.plot(
        c_values,
        exactly_one_values,
        label="Exactly one detects"
    )

    ax.axvline(
        c,
        linestyle="--",
        label="Selected model"
    )

    ax.set_xlabel(
        r"$P(A \cap B)$"
    )

    ax.set_ylabel("Probability")

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "05. Effect of Joint Detection Probability"
    )

    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # --------------------------------------------------------
    # Plot 06: Robot Sensor Fusion Strategies
    # --------------------------------------------------------

    ax = axes[2, 1]

    labels = [
        "OR Fusion",
        "LiDAR Only",
        "Camera Only",
        "AND Fusion"
    ]

    values = [
        1.0 - joint[0, 0],
        joint[:, 1].sum(),
        joint[1, :].sum(),
        joint[1, 1]
    ]

    bars = ax.barh(
        labels,
        values
    )

    ax.invert_yaxis()

    for bar, value in zip(bars, values):

        ax.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            fontsize=12
        )

    ax.set_xlim(0, 1.12)

    ax.set_xlabel("Detection probability")

    ax.set_title(
        "06. Robot Sensor Fusion Strategies"
    )

    ax.grid(axis="x", alpha=0.25)

    # --------------------------------------------------------
    # Save and Show
    # --------------------------------------------------------

    if SAVE_FIGURE:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            OUTPUT_DIR / "01_probability_space.png"
        )

        fig.savefig(
            output_file,
            dpi=180,
            bbox_inches="tight"
        )

        print("\nFigure saved to:")
        print(output_file)

    plt.show()

    plt.close(fig)


# ============================================================
# Main Program
# ============================================================

def main():

    if NUM_SAMPLES < 1:
        raise ValueError("NUM_SAMPLES must be positive.")

    experiment_01_sample_space()

    experiment_02_probability_axioms()

    experiment_03_symbolic_derivation()

    joint = experiment_04_probability_model()

    results = experiment_05_monte_carlo(joint)

    visualize_experiments(joint, results)

    print_section("All Experiments Completed")

    print("Probability model validation passed.")
    print("Symbolic derivation completed.")
    print("Monte Carlo simulation completed.")


if __name__ == "__main__":
    main()