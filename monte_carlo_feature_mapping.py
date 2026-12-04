# Monte Carlo study of surrogate feature mappings over randomly generated one-dimensional black-box functions.
# Install: pip install numpy pandas matplotlib scikit-learn
# Run: python monte_carlo_feature_mapping.py
# Outputs: CSV result tables and PNG plots in the current directory.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline

REGION = (-2.5, 2.5)
N_TRIALS, N_TRAIN, N_EVAL = 100, 40, 800
METHODS = ["Linear", "Piecewise-linear", "Polynomial (degree 3)", "Polynomial (degree 5)", "Gaussian RBF", "Cubic spline"]
KNOTS = np.linspace(-2.0, 2.0, 7)
RBF_CENTERS = np.linspace(-2.5, 2.5, 11)
RBF_WIDTH = 0.65

def make_random_blackbox(rng):
    family = rng.choice(
        ["smooth_saturating", "periodic_mixed", "localized_bumps",
         "piecewise_kinks", "mixed_composition"],
        p=[0.22, 0.18, 0.18, 0.20, 0.22])
    if family == "smooth_saturating":
        a, b = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.5)
        c, d = rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3)
        def f(x): return a*np.tanh(b*(x-c)) + d*x
    elif family == "periodic_mixed":
        a1, a2 = rng.uniform(0.2, 1.2, 2)
        w1, w2 = rng.uniform(0.5, 3.0, 2)
        p1, p2 = rng.uniform(-np.pi, np.pi, 2)
        slope = rng.uniform(-0.3, 0.3)
        def f(x): return a1*np.sin(w1*x+p1)+a2*np.cos(w2*x+p2)+slope*x
    elif family == "localized_bumps":
        n = int(rng.integers(1, 4))
        centers, widths, amps = (rng.uniform(-2.2, 2.2, n),
                                 rng.uniform(0.18, 0.85, n),
                                 rng.uniform(-1.2, 1.2, n))
        slope = rng.uniform(-0.25, 0.25)
        def f(x):
            y = slope*x
            for c, w, a in zip(centers, widths, amps):
                y = y + a*np.exp(-0.5*((x-c)/w)**2)
            return y
    elif family == "piecewise_kinks":
        n = int(rng.integers(1, 5))
        knots, slopes = np.sort(rng.uniform(-2.0, 2.0, n)), rng.uniform(-1, 1, n+1)
        def f(x):
            y = slopes[0]*x
            for j, knot in enumerate(knots):
                y = y + (slopes[j+1]-slopes[j])*np.maximum(0, x-knot)
            return y
    else:
        a, b, w = rng.uniform(0.3, 1.0), rng.uniform(0.5, 2.0), rng.uniform(0.6, 2.2)
        phase, c, width = rng.uniform(-np.pi, np.pi), rng.uniform(-1.5, 1.5), rng.uniform(0.3, 1.0)
        amp, slope = rng.uniform(-0.8, 0.8), rng.uniform(-0.25, 0.25)
        def f(x):
            return a*np.tanh(b*x)+0.45*np.sin(w*x+phase)+amp*np.exp(-0.5*((x-c)/width)**2)+slope*x
    return family, f

def piecewise_features(x):
    x = np.asarray(x).reshape(-1)
    return np.column_stack([x] + [np.maximum(0, x-k) for k in KNOTS])

def rbf_features(x):
    x = np.asarray(x).reshape(-1)
    return np.column_stack([np.exp(-0.5*((x-c)/RBF_WIDTH)**2) for c in RBF_CENTERS])

def fit_predict(method, xt, yt, xe):
    if method == "Linear":
        model = Ridge(alpha=1e-4).fit(xt.reshape(-1,1), yt)
        return model.predict(xe.reshape(-1,1))
    if method == "Piecewise-linear":
        model = Ridge(alpha=1e-4).fit(piecewise_features(xt), yt)
        return model.predict(piecewise_features(xe))
    if method in ("Polynomial (degree 3)", "Polynomial (degree 5)"):
        degree = 3 if "3" in method else 5
        alpha = 1e-3 if degree == 3 else 1e-2
        model = make_pipeline(PolynomialFeatures(degree, include_bias=False), Ridge(alpha=alpha))
        model.fit(xt.reshape(-1,1), yt)
        return model.predict(xe.reshape(-1,1))
    if method == "Gaussian RBF":
        model = Ridge(alpha=1e-3).fit(rbf_features(xt), yt)
        return model.predict(rbf_features(xe))
    if method == "Cubic spline":
        model = make_pipeline(SplineTransformer(n_knots=8, degree=3, knots="uniform", extrapolation="linear"),
                              Ridge(alpha=1e-3))
        model.fit(xt.reshape(-1,1), yt)
        return model.predict(xe.reshape(-1,1))
    raise ValueError(method)

def main():
    output_dir = Path(__file__).resolve().parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    rng_master = np.random.default_rng(20261125)
    eval_x = np.linspace(*REGION, N_EVAL)
    rows = []
    example = None
    for trial in range(N_TRIALS):
        rng = np.random.default_rng(9000 + trial)
        family, f = make_random_blackbox(rng)
        xt = rng.uniform(*REGION, N_TRAIN)
        yt = f(xt)
        ye = f(eval_x)
        scale = max(np.std(ye), 1e-8)
        for method in METHODS:
            yp = fit_predict(method, xt, yt, eval_x)
            rows.append({"trial":trial, "family":family, "method":method,
                         "NRMSE":np.sqrt(mean_squared_error(ye,yp))/scale,
                         "NMAE":mean_absolute_error(ye,yp)/scale,
                         "R2":r2_score(ye,yp)})
        if trial == 4:
            example = (family, f, xt.copy(), yt.copy(), eval_x.copy(), ye.copy())
    df = pd.DataFrame(rows)
    df.to_csv("monte_carlo_trial_results.csv", index=False)
    summary = df.groupby("method").agg(
        mean_NRMSE=("NRMSE","mean"), std_NRMSE=("NRMSE","std"),
        median_NRMSE=("NRMSE","median"), mean_NMAE=("NMAE","mean"),
        mean_R2=("R2","mean")).sort_values("mean_NRMSE")
    summary.to_csv("monte_carlo_summary.csv")
    print("\\nAggregate results (lower NRMSE is better):")
    print(summary.to_string())

    family_summary = df.groupby(["family","method"])["NRMSE"].mean().unstack()
    family_summary.to_csv("monte_carlo_by_family.csv")
    ax = summary.reindex(METHODS)["mean_NRMSE"].plot(kind="bar", figsize=(10,5), title="Monte Carlo mapping comparison")
    ax.set_ylabel("Mean normalised region RMSE"); ax.grid(axis="y", alpha=.25)
    plt.tight_layout(); plt.savefig(output_dir / "monte_carlo_mapping_comparison.png", dpi=180)

    family_summary.plot(kind="bar", figsize=(11,6), title="Performance by black-box family")
    plt.ylabel("Mean normalised region RMSE"); plt.tight_layout()
    plt.savefig(output_dir / "monte_carlo_by_function_family.png", dpi=180)

    # Count how often each method is best on a paired trial.
    wide = df.pivot(index="trial", columns="method", values="NRMSE")
    wins = wide.idxmin(axis=1).value_counts().reindex(METHODS, fill_value=0)
    wins.rename("lowest_RMSE_trials").to_csv("monte_carlo_win_counts.csv")

    if example is not None:
        fam, f, xt, yt, xe, ye = example
        plt.figure(figsize=(10,5))
        plt.plot(xe,ye,label="Black-box",linewidth=2.5)
        for method in METHODS: plt.plot(xe,fit_predict(method,xt,yt,xe),label=method)
        plt.scatter(xt,yt,s=20,label="Queried samples")
        plt.title("Random black-box example: "+fam); plt.legend(ncol=2)
        plt.tight_layout(); plt.savefig(output_dir / "random_blackbox_example.png", dpi=180)

        # Focused comparison: Black-box vs Piecewise-linear vs Linear
        plt.figure(figsize=(10, 5))

        plt.plot(
            xe, ye,
            label="Black-box",
            linewidth=2.5
        )

        plt.plot(
            xe, fit_predict("Piecewise-linear", xt, yt, xe),
            label="Piecewise-linear",
            linewidth=2
        )

        plt.plot(
            xe, fit_predict("Linear", xt, yt, xe),
            label="Linear",
            linewidth=2
        )

        plt.scatter(
            xt, yt,
            s=20,
            label="Queried samples",
            zorder=3
        )

        plt.title("Random black-box example: " + fam)
        plt.xlabel("Input feature")
        plt.ylabel("Model output")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(output_dir / "random_blackbox_linear_vs_piecewise.png", dpi=180)
        plt.close()

    # Query-budget curves: same random black-boxes and nested query sets for all methods, so comparisons are paired at each budget.
    budgets = [10, 20, 40, 80]
    budget_rows = []
    for trial in range(N_TRIALS):
        rng = np.random.default_rng(9000 + trial)
        family, f = make_random_blackbox(rng)
        x_pool = rng.uniform(*REGION, max(budgets))
        ye = f(eval_x)
        scale = max(np.std(ye), 1e-8)
        for budget in budgets:
            xt, yt = x_pool[:budget], f(x_pool[:budget])
            for method in METHODS:
                yp = fit_predict(method, xt, yt, eval_x)
                budget_rows.append({"trial":trial, "budget":budget, "method":method,
                                    "NRMSE":np.sqrt(mean_squared_error(ye,yp))/scale})
    budget_df = pd.DataFrame(budget_rows)
    budget_df.to_csv("monte_carlo_query_budget_results.csv", index=False)
    budget_summary = budget_df.groupby(["budget","method"])["NRMSE"].agg(["mean","sem"]).reset_index()
    plt.figure(figsize=(9.5,5.5))
    for method in METHODS:
        sub = budget_summary[budget_summary.method == method]
        plt.errorbar(sub.budget, sub["mean"], yerr=sub["sem"], marker="o",
                     capsize=3, label=method)
    plt.xlabel("Number of black-box queries")
    plt.ylabel("Mean normalised region RMSE")
    plt.title("Query efficiency across random black boxes")
    plt.grid(alpha=.25); plt.legend(ncol=2); plt.tight_layout()
    plt.savefig(output_dir / "monte_carlo_query_budget.png", dpi=180); plt.close()

if __name__ == "__main__":
    main()