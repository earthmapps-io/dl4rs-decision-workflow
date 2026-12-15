"""Model evaluation over the leave-one-year-out folds: macro F1 of a
confusion matrix pooled over years and seeds, its bootstrap over years and seeds, and the
corrected t-test of Nadeau and Bengio (2003) over the yearly values.

Confusion matrices are indexed by class id as metrics.confusion_matrix: (K+1, K+1), rows = true,
columns = predicted, column 0 = predicted as no class (an error), row 0 empty.
"""
import numpy as np
from scipy import stats


def macro_f1(cm: np.ndarray) -> np.ndarray:
    """Macro F1 of one or a stack of confusion matrices (..., K+1, K+1) -> (...).

    F1_k = 2 TP_k / (2 TP_k + FP_k + FN_k) = 2 TP_k / (true_k + predicted_k), averaged over the classes
    with true pixels; a class that is present but never predicted right scores 0 (as metrics.summarize).
    """
    cm = np.asarray(cm)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)[..., 1:].astype(np.float64)
    true, predicted = cm.sum(axis=-1)[..., 1:], cm.sum(axis=-2)[..., 1:]
    denominator = (true + predicted).astype(np.float64)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    present = true > 0
    return (f1 * present).sum(axis=-1) / present.sum(axis=-1)


def year_seed_draws(n_years: int, n_seeds: int, n_boot: int, n_experiments: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap draws over years and seeds: (years (n_boot, n_years), seeds (n_experiments, n_boot, n_years)).

    Every sample draws `n_years` years with replacement, the same for all experiments (paired), and
    for every drawn year one seed per experiment, uniformly and independently per experiment.
    """
    years = rng.integers(0, n_years, size=(n_boot, n_years))
    seeds = rng.integers(0, n_seeds, size=(n_experiments, n_boot, n_years))
    return years, seeds


def pooled_bootstrap(cms: np.ndarray, years: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """(n_boot,) macro F1 of the summed confusion matrices of the drawn (year, seed) pairs.

    cms: (n_years, n_seeds, K+1, K+1) of one experiment; years, seeds: (n_boot, n_years) indices.
    """
    return macro_f1(cms[years, seeds].sum(axis=1))


def corrected_t_test(values: np.ndarray, test_train_ratio: float, confidence: float) -> dict[str, float]:
    """Corrected resampled t-test of Nadeau and Bengio (2003) on one value per fold: mean, low, high
    (interval of the mean), t and p (two-sided, mean = 0).

    The folds share training years, so their values are correlated and s^2 / J underestimates the
    variance of the mean. The correction uses (1 / J + n_test / n_train) s^2, with J folds, s^2 the
    sample variance over the folds and `test_train_ratio` = n_test / n_train; df = J - 1. A ratio of 0
    gives the plain t-test. Derived for random train/test splits; for cross-validation it is a heuristic.
    """
    v = np.asarray(values, dtype=np.float64)
    df = len(v) - 1
    se = np.sqrt((1 / len(v) + test_train_ratio) * v.var(ddof=1))
    half, t = stats.t.ppf(0.5 + confidence / 2, df) * se, v.mean() / se
    return {"mean": float(v.mean()), "low": float(v.mean() - half), "high": float(v.mean() + half),
            "t": float(t), "p": float(2 * stats.t.sf(abs(t), df))}
