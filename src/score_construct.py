
import warnings
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier
from scipy import stats

warnings.simplefilter(action = 'ignore', category = pd.errors.PerformanceWarning)
warnings.filterwarnings('ignore', category = RuntimeWarning)
warnings.filterwarnings('ignore', category = UserWarning)

# Helper functions
# Class weight shift
def _class_weight_shift(
    base_model: CatBoostClassifier
) -> float:

    """
    Log of the weight given to the bad class during training.

    Description:
        Training with class_weights (or scale_pos_weight) multiplies the odds of bad
        by the weight w, so raw log-odds are shifted up by log(w).
        Subtracting this shift restores log-odds that match the actual bad rate,
        which is what the base odds in the PDO formula assume.

    Args:
        base_model (catboost.CatBoostClassifier)    : The trained model from best parameters.

    Returns:
        float: log(w), 0.0 when the model was trained without class weights.
    """

    params = base_model.get_params()
    class_weights = params.get("class_weights")
    if class_weights is not None:
        if isinstance(class_weights, dict):
            class_weights = [class_weights[k] for k in sorted(class_weights)]
        weight = class_weights[1] / class_weights[0]
    else:
        weight = params.get("scale_pos_weight", 1.0)

    return float(np.log(weight))

# Log-odds of good
def _log_odds_good(
    base_model: CatBoostClassifier,
    X: pd.DataFrame
) -> np.ndarray:

    """
    Class-weight-corrected log-odds of good.

    Description:
        CatBoost raw formula value is log(P(Bad) / P(Good)) under the training weights.
        The class weight shift is removed and the sign is flipped to give
        log(P(Good) / P(Bad)), so high values mean low risk.

    Args:
        base_model (catboost.CatBoostClassifier)    : The trained model from best parameters.
        X (pd.DataFrame)                            : The input of features for scoring.

    Returns:
        np.ndarray: Log-odds of good for each row.
    """

    raw = base_model.predict(X, prediction_type = "RawFormulaVal")

    return -(raw - _class_weight_shift(base_model))

# Cutpoint calculation
def _compute_cutpoints(
    scores: pd.Series,
    n_bins: int,
    method: str = 'normal',
) -> list:

    """
    Computation of scoring cut-points.

    Description:
        Ramdomly report credit score from given input.

    Args:
        scores (pd.Series)   : The input of calculated score.
        n_bins (int)         : The number of bins for score bands.
        method (str)         : The cut-points method. Default = 'normal' using normal distribution to define cut-points.

    Returns:
        list: List of cutting points.

    Notes:
        - The method can be defined as 'equal' that will be given equal range of scores.
        - The method can be defined as 'quantile' that will be considered by equal population of score bands.
    """

    lo = scores.min()
    hi = scores.max()

    if method == "equal":
        cutpoints = np.linspace(lo, hi, n_bins + 1)
    elif method == "quantile":
        quantiles = np.linspace(0, 100, n_bins + 1)
        cutpoints = np.percentile(scores, quantiles)
    else:
        # For normal distribution cut-points
        mean = scores.mean()
        std = scores.std()
        prob_cuts  = np.linspace(0, 1, n_bins + 1) #Probability cutpoints around 0.5
        cutpoints  = stats.norm.ppf(
            np.clip(prob_cuts, 0.001, 0.999),
            loc = mean,
            scale = std,
        )
        cutpoints[0] = lo
        cutpoints[-1] = hi

    cutpoints = np.unique(cutpoints.round(1)) #Avoid duplicate cutpoints
    
    return cutpoints.tolist()

# Find base odds
def find_base_odds(
    y: pd.Series
) -> int:
    
    """
    To find the base odds.   

    Description:
        Computing the actual odds from the actual data.

    Args:
        y (pd.Series): The input of target for scoring.

    Returns:
        int: Actual base odds.

    Notes:
        - N/A.
    """

    actual_default = y.mean()
    
    return int((1 - actual_default) / actual_default)

# Find PDO
def find_best_pdo(
    base_model: CatBoostClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    base_odds: int,
    base_score: int = 600,
    score_range: tuple = (0, 850),
    max_clipped: float = 1.0
) -> int:

    """
    To find the best PDO.

    Description:
        Computing the best PDO from actual data not assumed.
        Scores are built from class-weight-corrected log-odds and clipped to score_range,
        the same way as compute_feature_scores().
        Among PDOs that clip at most max_clipped percent of rows, the PDO with the largest
        spread of the narrower class (min of std of good and std of bad) is chosen,
        so that both good and bad scores are spread out.

    Args:
        base_model (catboost.CatBoostClassifier)    : The trained model from best parameters.
        X (pd.DataFrame)                            : The input of features for scoring.
        y (pd.Series)                               : The input of target for scoring.
        base_odds (int)                             : Base odds represent the reference odds of being Good vs Bad at the base score.
        base_score (int)                            : The base score is the score assigned when the odds equal the base odds (Default: 600).
        score_range (tuple)                         : Lower and upper bound of the score (Default: (0, 850)).
        max_clipped (float)                         : Maximum percent of rows allowed at the bounds (Default: 1.0).

    Returns:
        int: The best PDO.
    """

    log_odds = _log_odds_good(base_model, X)
    y = np.asarray(y)
    lo, hi = score_range
    pdo_range = np.arange(10, 105, 5)

    results = []
    for pdo in pdo_range:
        factor = pdo / np.log(2)
        offset = base_score - factor * np.log(base_odds)
        scores = np.clip(offset + factor * log_odds, lo, hi)
        results.append(
            {
                "pdo": int(pdo),
                "std_good": scores[y == 0].std(),
                "std_bad": scores[y == 1].std(),
                "pct_clipped": ((scores <= lo) | (scores >= hi)).mean() * 100,
                "ks_statistic": stats.ks_2samp(scores[y == 0], scores[y == 1]).statistic
            }
        )
    result_df = pd.DataFrame(results)
    result_df["min_std"] = result_df[["std_good", "std_bad"]].min(axis = 1)

    # Best PDO: widest spread of both classes within the clipping limit
    candidates = result_df.query("pct_clipped <= @max_clipped")
    if candidates.empty:
        candidates = result_df.loc[[result_df["pct_clipped"].idxmin()]]
    best = candidates.loc[candidates["min_std"].idxmax()]

    print(f"=== Result ===\nPDO: {int(best['pdo'])}")
    print(f"Standard Deviation (Good / Bad): {best['std_good']:.2f} / {best['std_bad']:.2f}")
    print(f"Outbound: {best['pct_clipped']:.2f}%")

    return int(best["pdo"])

# Features score
def compute_feature_scores(
    base_model: CatBoostClassifier,
    X: pd.DataFrame,
    pdo: int,
    base_score: int,
    base_odds: int
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:

    """
    Function to compute any input datasets and compare output from model and features.   

    Description:
        Computing the scorecard from input features.
        Comparing the computed scorecard from features and model.

    Args:
        base_model (catboost.CatBoostClassifier)    : The trained model from best parameters.
        X (pd.DataFrame)                            : The input of features for scoring.
        y (pd.Series)                               : The input of target for scoring.
        pdo (int)                                   : PDO is the number of scorecard points required to double the odds.
        base_score (int)                            : The base score is the score assigned when the odds equal the base odds.
        base_odds (int)                             : Base odds represent the reference odds of being Good vs Bad at the base score.

    Returns:
        pd.DataFrame    : Calculated score of each feature with adjustment scalar with shape (n, n_features).
        pd.Series       : Calculated total score from features.
        pd.Series       : Calculated total score from model.

    Notes:
        - The outputs are for validating the results that two sources of calculation gives the same results.
        - It can be very small difference between those two scores.
    """

    print("=== Processing ===\n[Score construction]")
    print(f"Total input: {X.shape[0]}")

    explainer = shap.TreeExplainer(base_model)
    shap_vals = explainer.shap_values(X)
    base_value = explainer.expected_value
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    # Class-weight-corrected log-odds of good from base model
    log_odds = _log_odds_good(base_model, X)
    shift = _class_weight_shift(base_model)

    # Feature points from SHAP
    # Negative because CatBoost predict default --> SHAP (+) means high risk --> Score (-)
    feature_points = pd.DataFrame(
        -shap_vals * factor, #Negative SHAP --> high score = low risk
        columns = X.columns,
        index = X.index,
    )

    # Base points (Class weight shift removed so scores match the actual base odds)
    base_points = offset + factor * (-(base_value - shift))

    # Total score
    total_score_shap = (
        base_points + feature_points.sum(axis = 1)
    ).round()
    total_score_shap = np.clip(total_score_shap, 0, 850)

    total_score_model = pd.Series(
        (offset + factor * log_odds).round(),
        index = X.index,
    )
    total_score_model = np.clip(total_score_model, 0, 850)

    feature_points.columns = ['score_' + str(c) for c in feature_points.columns]
    feature_points['score_base'] = base_points

    feature_points['score_from_shap'] = total_score_shap
    feature_points['score_from_model'] = total_score_model

    return feature_points

# Plot distribution
def plot_score_distribution(
    scores: pd.Series,
    target: pd.Series,
    good_label: int = 0,
    bad_label: int = 1,
    bins: int = 30,
    title: str = "Score Distribution",
) -> None:

    """
    Plot score distribution for good and bad using histogram overlay.

    Description:
        Plot dendrogram of hierarchical clustering to show features containing in each cluster.

    Args:
        scores (pd.Series)  : The computed score from the model.
        target (pd.Series)  : The actual target.
        good_label (int)    : The label to define good (0).
        bad_label (int)     : The label to define bad (1).
        bins (int)          : Number of bins for the plot
        title (str)         : The title for the plot

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    good_scores = scores[target == good_label]
    bad_scores  = scores[target == bad_label]

    fig, ax = plt.subplots(figsize = (10,6))

    ax.hist(
        good_scores,
        bins = bins,
        density = True,
        alpha = 0.7,
        color = "#2ca02c",
        label = "Good",
    )
    ax.hist(
        bad_scores,
        bins = bins,
        density = True,
        alpha = 0.7,
        color = "#d62728",
        label = "Bad",
    )

    # Mean lines
    ax.axvline(good_scores.mean(), color = "#2ca02c", linestyle = "--", linewidth = 1.5)
    ax.axvline(bad_scores.mean(),  color = "#d62728", linestyle = "--", linewidth = 1.5)
    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Density")
    plt.gca().set_yticklabels([f'{y * 100:.2f}%' for y in plt.gca().get_yticks()])
    ax.legend()
    plt.tight_layout()
    
    return plt.show()

# Reporting
def sample_scorecard_report(
    X: pd.DataFrame,
    base_model: CatBoostClassifier,
    pdo: int,
    base_score: int,
    base_odds: int
) -> None:

    """
    Report credit score.

    Description:
        Ramdomly report credit score from given input.

    Args:
        X (pd.DataFrame)                            : The input of features for reporting scoring.
        base_model (catboost.CatBoostClassifier)    : The trained model from best parameters.
        pdo (int)                                   : PDO is the number of scorecard points required to double the odds.
        base_score (int)                            : The base score is the score assigned when the odds equal the base odds.
        base_odds (int)                             : Base odds represent the reference odds of being Good vs Bad at the base score.

    Returns:
        Print: Showing scoring report.

    Notes:
        - N/A.
    """
    
    X_sample = X.sample(n = 1)

    explainer  = shap.TreeExplainer(base_model)
    shap_vals = explainer.shap_values(X_sample)
    base_value = explainer.expected_value
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    # Score calculation (Class weight shift removed so scores match the actual base odds)
    base_points = offset + factor * (-(base_value - _class_weight_shift(base_model)))
    feature_points = -shap_vals * factor # Negative because CatBoost predict default --> SHAP (+) means high risk --> Score (-)
    total_score_shap = base_points + np.sum(feature_points)

    # Reporting
    report = pd.DataFrame(
        {
            "feature": X_sample.columns,
            "raw_value": X_sample.values.ravel().round(2),
            "feature_score": feature_points.ravel().round(2),
        }
    )

    # Print
    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  Credit Score                  : {total_score_shap:.2f}")
    print(f"  Base Score                    : {base_points:.2f}")
    print(sep)
    print(report.to_string(index=False))
    print(sep)
    print(f"  Base + ΣFeature Scores       : {base_points:.2f} + {np.sum(feature_points):.2f}")
    print(sep)

# Score band cut-points
def find_cutpoints(
    scores: pd.Series,
    n_bins: int = 10,
    method: str = "normal",
    score_range: tuple = (0, 850)
) -> list:

    """
    Fix score band cut-points from the development (training) scores.

    Description:
        Computes cut-points on the given scores (normally the training set) with the chosen method,
        then widens the outer edges to the full score range.
        The same cut-points are then passed to assign_score_bands(bins = ...) for the testing set,
        the combined data and new data, so a score falls into the same band everywhere,
        including scores below or above the range seen in training.

    Args:
        scores (pd.Series)  : The calculated score of the development data.
        n_bins (int)        : The number of bins for score bands (Default: 10).
        method (str)        : The cut-points method, 'equal', 'quantile' or 'normal' (Default: 'normal').
        score_range (tuple) : Lower and upper bound of the score (Default: (0, 850)).

    Returns:
        list: Sorted cut-points from score_range[0] to score_range[1].
    """

    cutpoints = _compute_cutpoints(scores, n_bins, method = method)
    cutpoints[0] = score_range[0]
    cutpoints[-1] = score_range[1]

    return cutpoints

# Score bands
def assign_score_bands(
    scores: pd.Series,
    bins: list = None,
    n_bins: int = 10,
    method: str = 'normal'
) -> pd.Series:
    
    """
    Assign score bands.

    Description:
        Assign score bands B1 is the best --> B(n) is the worst.

    Args:
        scores (pd.Series)   : The input of calculated score.
        bins (list)          : List of own designed cut-points. If None, using methodologies for calcualtion.
        n_bins (int)         : The number of bins for score bands.

    Returns:
        pd.Series: The series of bin labels (B1, B2, ...).

    Notes:
        - N/A.
    """

    if bins is not None:
        cutpoints = sorted(bins)
    else:
        cutpoints = _compute_cutpoints(scores, n_bins, method = method)
    
    # Create labels B1 (Best) → Bn (Worst)
    n = len(cutpoints) - 1
    labels = [f"B{i}" for i in range(1, n + 1)]
    result = pd.cut(
        scores,
        bins = cutpoints,
        labels = labels[::-1], #Inverse high score B1
        include_lowest = True,
    )

    return result
