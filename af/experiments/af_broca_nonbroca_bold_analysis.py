"""Diagnose why fMRI doesn't help in Broca vs non-Broca classification.

Key questions:
1. Do Broca and non-Broca endpoints have different BOLD responses?
2. Are misclassified samples at spatial boundaries?
3. Is XYZ alone sufficient?
"""
import numpy as np
import json
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt

# Assuming you have access to these data structures from your experiment
# This is a template - adjust paths and variable names to your actual data

def analyze_bold_distribution(oof_predictions_path, h5_data_path):
    """
    Analyze BOLD signal distributions for Broca vs non-Broca endpoints.

    Parameters
    ----------
    oof_predictions_path : Path to out-of-fold predictions with labels
    h5_data_path : Path to H5 files with BOLD signals
    """

    # Load predictions and true labels
    # Format depends on your actual save format
    # predictions = load_oof_predictions(oof_predictions_path)

    results = {
        "bold_analysis": {},
        "spatial_analysis": {},
        "error_analysis": {}
    }

    # === Analysis 1: BOLD signal comparison ===
    print("=" * 60)
    print("Analysis 1: BOLD Signal Distribution")
    print("=" * 60)

    # Group by true label
    # broca_bold_story = extract_bold(label="Broca", condition="Story")
    # broca_bold_math = extract_bold(label="Broca", condition="Math")
    # nonbroca_bold_story = extract_bold(label="non-Broca", condition="Story")
    # nonbroca_bold_math = extract_bold(label="non-Broca", condition="Math")

    # Statistical tests
    # t_story, p_story = stats.ttest_ind(broca_bold_story, nonbroca_bold_math)
    # t_math, p_math = stats.ttest_ind(broca_bold_math, nonbroca_bold_math)
    # t_contrast_broca, _ = stats.ttest_ind(
    #     broca_bold_story - broca_bold_math,
    #     nonbroca_bold_story - nonbroca_bold_math
    # )

    # results["bold_analysis"] = {
    #     "story_ttest": {"t": float(t_story), "p": float(p_story)},
    #     "math_ttest": {"t": float(t_math), "p": float(p_math)},
    #     "contrast_ttest": {"t": float(t_contrast_broca), "p": float(p_contrast)},
    #     "broca_story_mean": float(np.mean(broca_bold_story)),
    #     "broca_math_mean": float(np.mean(broca_bold_math)),
    #     "nonbroca_story_mean": float(np.mean(nonbroca_bold_story)),
    #     "nonbroca_math_mean": float(np.mean(nonbroca_bold_math)),
    # }

    print("\n核心问题：Broca和non-Broca的BOLD响应有差异吗？")
    print("如果p > 0.05，说明两类BOLD信号没有显著差异")
    print("那么fMRI当然无法帮助分类！")

    # === Analysis 2: Spatial boundary analysis ===
    print("\n" + "=" * 60)
    print("Analysis 2: Error Cases Spatial Distribution")
    print("=" * 60)

    # Extract misclassified samples
    # errors = predictions[predictions["true_label"] != predictions["pred_label"]]
    # error_xyz = extract_endpoint_xyz(errors)

    # Distance to Broca boundary
    # distances = compute_distance_to_broca_boundary(error_xyz)

    # results["spatial_analysis"] = {
    #     "errors_within_2mm": int(np.sum(distances < 2)),
    #     "errors_within_5mm": int(np.sum(distances < 5)),
    #     "total_errors": len(errors),
    #     "median_distance": float(np.median(distances)),
    # }

    print("\n错误案例是否集中在边界？")
    print("如果大部分错误在边界2-5mm内，说明：")
    print("1. 标签本身可能有歧义")
    print("2. 或者边界区域功能混杂")

    # === Analysis 3: XYZ-only baseline ===
    print("\n" + "=" * 60)
    print("Analysis 3: Coordinate-only Classification")
    print("=" * 60)

    # Train simple MLP on XYZ only
    # from sklearn.neural_network import MLPClassifier
    # xyz_only_model = MLPClassifier(hidden_layer_sizes=(64, 32))
    # xyz_only_model.fit(train_xyz, train_labels)
    # xyz_acc = xyz_only_model.score(test_xyz, test_labels)

    # results["xyz_only_accuracy"] = float(xyz_acc)

    print("\n如果XYZ-only准确率 > 92%，说明：")
    print("位置信息已经基本决定了分类，几何和BOLD都是锦上添花")

    return results


def compare_bold_in_error_vs_correct(predictions):
    """
    Compare BOLD signals in correctly vs incorrectly classified samples.

    If Evidence uses BOLD effectively, we expect:
    - Correct predictions: BOLD signal matches the label
    - Incorrect predictions: BOLD signal is ambiguous or contradicts geometry
    """

    correct = predictions[predictions["correct"] == True]
    errors = predictions[predictions["correct"] == False]

    # For Broca class:
    broca_correct_story = correct[correct["label"] == "Broca"]["story_bold_mean"]
    broca_error_story = errors[errors["label"] == "Broca"]["story_bold_mean"]

    # If BOLD is useful, errors should have different BOLD patterns
    t, p = stats.ttest_ind(broca_correct_story, broca_error_story)

    print("\n错误案例的BOLD信号是否与正确案例不同？")
    print(f"Broca类，Story BOLD: t={t:.3f}, p={p:.4f}")

    if p > 0.05:
        print("→ 错误案例和正确案例的BOLD信号没有差异")
        print("→ 说明模型并没有利用BOLD来纠正几何的错误")


def visualize_bold_distributions(data_dict):
    """
    Visualize BOLD distributions for Broca vs non-Broca.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Story BOLD
    axes[0, 0].hist(data_dict["broca_story"], bins=50, alpha=0.6, label="Broca")
    axes[0, 0].hist(data_dict["nonbroca_story"], bins=50, alpha=0.6, label="non-Broca")
    axes[0, 0].set_xlabel("Story BOLD (mean)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("Story BOLD Distribution")
    axes[0, 0].legend()

    # Math BOLD
    axes[0, 1].hist(data_dict["broca_math"], bins=50, alpha=0.6, label="Broca")
    axes[0, 1].hist(data_dict["nonbroca_math"], bins=50, alpha=0.6, label="non-Broca")
    axes[0, 1].set_xlabel("Math BOLD (mean)")
    axes[0, 1].set_title("Math BOLD Distribution")
    axes[0, 1].legend()

    # Story - Math contrast
    broca_contrast = data_dict["broca_story"] - data_dict["broca_math"]
    nonbroca_contrast = data_dict["nonbroca_story"] - data_dict["nonbroca_math"]

    axes[1, 0].hist(broca_contrast, bins=50, alpha=0.6, label="Broca")
    axes[1, 0].hist(nonbroca_contrast, bins=50, alpha=0.6, label="non-Broca")
    axes[1, 0].set_xlabel("Story - Math (% signal change)")
    axes[1, 0].set_title("Story-Math Contrast")
    axes[1, 0].legend()

    # Scatter: Story vs Math
    axes[1, 1].scatter(data_dict["broca_story"], data_dict["broca_math"],
                      alpha=0.3, s=1, label="Broca")
    axes[1, 1].scatter(data_dict["nonbroca_story"], data_dict["nonbroca_math"],
                      alpha=0.3, s=1, label="non-Broca")
    axes[1, 1].set_xlabel("Story BOLD")
    axes[1, 1].set_ylabel("Math BOLD")
    axes[1, 1].set_title("Story vs Math BOLD")
    axes[1, 1].legend()
    axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.3)

    plt.tight_layout()
    return fig


# Template for checking class imbalance effect
def analyze_class_imbalance_effect(predictions):
    """
    Check if the slight accuracy improvement is just due to
    predicting majority class more often.
    """

    # Confusion matrices for dMRI vs Evidence
    # dmri_cm = confusion_matrix(y_true, dmri_pred)
    # evidence_cm = confusion_matrix(y_true, evidence_pred)

    # Changes in prediction distribution
    # dmri_broca_rate = (dmri_pred == "Broca").mean()
    # evidence_broca_rate = (evidence_pred == "Broca").mean()

    print("\n预测类别分布变化：")
    print(f"dMRI预测Broca比例: {dmri_broca_rate:.2%}")
    print(f"Evidence预测Broca比例: {evidence_broca_rate:.2%}")

    if evidence_broca_rate > dmri_broca_rate:
        print("→ Evidence更倾向预测多数类（Broca）")
        print("→ 这解释了为什么Accuracy提升但BA下降")


if __name__ == "__main__":
    # Adjust these paths to your actual data
    experiment_dir = Path("/path/to/af_broca_nonbroca_200_results")

    print("""
    ========================================================================
    诊断分析：为什么fMRI对Broca vs non-Broca分类没有帮助？
    ========================================================================

    本脚本检查三个关键假设：

    1. BOLD信号差异假设
       - H0: Broca和non-Broca端点的Story/Math BOLD响应没有显著差异
       - 如果成立，fMRI当然无法帮助分类

    2. 空间边界假设
       - H0: 错误案例主要集中在Broca和non-Broca的空间边界
       - 如果成立，问题是标签歧义，不是模型问题

    3. 位置充分性假设
       - H0: 端点XYZ坐标已经足够预测标签（>92%准确率）
       - 如果成立，几何和BOLD都是冗余信息

    如果以上三个假设都成立，说明：
    → 当前的"解剖标签 + 通用任务fMRI"框架无法产生fMRI增益
    → 需要重新设计研究问题
    ========================================================================
    """)

    # Run analyses
    # results = analyze_bold_distribution(
    #     oof_predictions_path=experiment_dir / "oof_predictions.npz",
    #     h5_data_path=experiment_dir / "data"
    # )

    # Save results
    # with open(experiment_dir / "diagnostic_analysis.json", "w") as f:
    #     json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("下一步建议")
    print("=" * 60)
    print("""
    基于诊断结果：

    如果BOLD在两类之间没有显著差异：
    → 问题不在实验设计，在于研究假设
    → Broca和non-Broca在解剖上不同，但在Story/Math任务上可能响应相似
    → 解决方案：改用功能定义的标签（见下面的建议）

    如果XYZ-only就达到92%+：
    → 标签高度空间可预测
    → 几何和BOLD都是锦上添花，不是必需
    → 解决方案：在同一空间区域内定义功能分化

    如果错误案例集中在边界：
    → 标签本身有歧义
    → 可以排除边界样本，或用更严格的ROI定义

    推荐的新方向：
    1. 功能定义标签：在Broca区域内，按Story-Math contrast分类
    2. CST条件匹配验证：只保留Face/Hand/Leg，剔除Trunk
    3. 或者，接受当前结果，转向解释性分析而非分类
    """)
