# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "matplotlib>=3.8", "numpy>=2.0", "scipy>=1.12"]
# ///

"""Interactive McCall model based on 04_mccall_model_with_separation.ipynb.

Run with:
marimo run apps/e402/mccall_model_separation.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import betabinom

    plt.style.use("seaborn-v0_8-whitegrid")
    return betabinom, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # McCall search with job separation

    ## 1 · Setup

    An employed worker receives wage $w$ and loses the job with probability $\alpha$
    An unemployed worker receives compensation $c$ and a wage offer next period with probability $\gamma$

    $$
    v(w)=u(w)+\beta[(1-\alpha)v(w)+\alpha h]
    $$
    $$
    h=u(c)+\beta(1-\gamma)h+\beta\gamma\sum_{w'}\max\{h,v(w')\}\phi(w')
    $$

    The worker accepts an offer when $v(w)\geq h$  The reservation wage is the lowest acceptable wage on the grid
    """)
    return


@app.cell
def _(mo):
    alpha_input = mo.ui.number(start=0, stop=1, step=0.01, value=0.2, label="Job separation probability α")
    gamma_input = mo.ui.number(start=0, stop=1, step=0.01, value=0.7, label="Job offer probability γ")
    beta_input = mo.ui.number(start=0.5, stop=0.999, step=0.001, value=0.98, label="Discount factor β")
    benefit_input = mo.ui.number(start=0.1, stop=20, step=0.1, value=6, label="Unemployment compensation c")
    sigma_input = mo.ui.number(start=0.5, stop=5, step=0.1, value=2, label="CRRA parameter σ")
    tolerance_input = mo.ui.dropdown(options={"Quick · 1e-4": 1e-4, "Precise · 1e-6": 1e-6, "Very precise · 1e-8": 1e-8}, value="Precise · 1e-6", label="Convergence tolerance")
    mo.vstack([mo.hstack([alpha_input, gamma_input, beta_input], widths="equal"), mo.hstack([benefit_input, sigma_input, tolerance_input], widths="equal")])
    return alpha_input, benefit_input, beta_input, gamma_input, sigma_input, tolerance_input


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Wage-offer distribution

    The notebook defaults use 60 wages from 10 to 20 and a beta-binomial distribution with shape parameters 600 and 400
    """)
    return


@app.cell
def _(mo):
    shape_a_input = mo.ui.number(start=1, stop=1200, step=1, value=600, label="First shape BB_a")
    shape_b_input = mo.ui.number(start=1, stop=1200, step=1, value=400, label="Second shape BB_b")
    mo.hstack([shape_a_input, shape_b_input], widths="equal")
    return shape_a_input, shape_b_input


@app.cell
def _(betabinom, mo, np, plt, shape_a_input, shape_b_input):
    wages = np.linspace(10, 20, 60)
    shape_a = float(shape_a_input.value)
    shape_b = float(shape_b_input.value)
    probabilities = betabinom.pmf(np.arange(60), 59, shape_a, shape_b)
    probabilities /= probabilities.sum()
    distribution_figure, distribution_axis = plt.subplots(figsize=(10, 3.8))
    distribution_axis.bar(wages, probabilities, width=(wages[1] - wages[0]) * 0.85, color="#0072B2")
    distribution_axis.set(title="Wage-offer distribution", xlabel="Wage offer", ylabel="Probability")
    distribution_figure.tight_layout()
    mo.vstack([distribution_figure, mo.callout(f"Expected offer: **{probabilities @ wages:.2f}**  ·  Probabilities sum to **{probabilities.sum():.6f}**", kind="info")])
    return probabilities, shape_a, shape_b, wages


@app.cell
def _(np):
    def utility(x, sigma):
        x = np.asarray(x, dtype=float)
        exponent = 1 - np.asarray(sigma, dtype=float)
        exponent, x = np.broadcast_arrays(exponent, x)
        result = np.array(np.log(x), copy=True)
        np.divide(np.expm1(exponent * np.log(x)), exponent, out=result, where=np.abs(exponent) >= 1e-10)
        return result

    def bellman_path(wages, probabilities, alpha, gamma, beta, benefit, sigma, tolerance, max_steps=20000):
        values = np.ones_like(wages)
        unemployment = 1.0
        value_history = [values.copy()]
        unemployment_history = [unemployment]
        errors = []
        for _step in range(max_steps):
            next_values = utility(wages, sigma) + beta * ((1 - alpha) * values + alpha * unemployment)
            next_unemployment = utility(benefit, sigma) + beta * ((1 - gamma) * unemployment + gamma * (probabilities @ np.maximum(unemployment, values)))
            error = max(float(np.max(np.abs(next_values - values))), abs(float(next_unemployment - unemployment)))
            values, unemployment = next_values, float(next_unemployment)
            value_history.append(values.copy())
            unemployment_history.append(unemployment)
            errors.append(error)
            if error <= tolerance:
                break
        return np.asarray(value_history), np.asarray(unemployment_history), np.asarray(errors)

    def reservation_wages(wages, probabilities, alpha, gamma, beta, benefit, sigma, tolerance=1e-8):
        # Solve the unemployment Bellman equation for all parameter pairs at once
        alpha, gamma, beta, benefit, sigma = np.broadcast_arrays(alpha, gamma, beta, benefit, sigma)
        h = np.ones(alpha.shape)
        wage_utility = utility(wages, sigma[..., None])
        benefit_utility = utility(benefit, sigma)
        for _step in range(20000):
            v = (wage_utility + beta[..., None] * alpha[..., None] * h[..., None]) / (1 - beta[..., None] * (1 - alpha[..., None]))
            updated = benefit_utility + beta * ((1 - gamma) * h + gamma * np.sum(probabilities * np.maximum(h[..., None], v), axis=-1))
            if np.max(np.abs(updated - h)) <= tolerance:
                h = updated
                break
            h = updated
        else:
            raise RuntimeError("Reservation-wage calculation did not converge")
        v = (wage_utility + beta[..., None] * alpha[..., None] * h[..., None]) / (1 - beta[..., None] * (1 - alpha[..., None]))
        acceptable = v >= h[..., None]
        return np.where(np.any(acceptable, axis=-1), wages[np.argmax(acceptable, axis=-1)], np.nan)

    return bellman_path, reservation_wages


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Value-function iteration

    Step through the simultaneous Bellman updates for $v(w)$ and $h$
    """)
    return


@app.cell
def _(alpha_input, bellman_path, benefit_input, beta_input, gamma_input, probabilities, sigma_input, tolerance_input, wages):
    alpha = float(alpha_input.value)
    gamma = float(gamma_input.value)
    beta = float(beta_input.value)
    benefit = float(benefit_input.value)
    sigma = float(sigma_input.value)
    tolerance = float(tolerance_input.value)
    value_path, unemployment_path, errors = bellman_path(wages, probabilities, alpha, gamma, beta, benefit, sigma, tolerance)
    return alpha, benefit, beta, errors, gamma, sigma, tolerance, unemployment_path, value_path


@app.cell
def _(errors, mo):
    iteration_input = mo.ui.number(start=0, stop=len(errors) - 1, step=1, value=min(1, len(errors) - 1), label="Bellman update n → n+1")
    comparison_toggle = mo.ui.switch(value=True, label="Show the n+1 update")
    mo.hstack([iteration_input, comparison_toggle], justify="start", gap=3)
    return comparison_toggle, iteration_input


@app.cell(hide_code=True)
def _(comparison_toggle, errors, iteration_input, mo, np, plt, tolerance, unemployment_path, value_path, wages):
    iteration = min(int(iteration_input.value), len(errors) - 1)
    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.plot(wages, value_path[iteration], color="#0072B2", linewidth=2.5, label=f"v{iteration}(w)")
    axis.axhline(unemployment_path[iteration], color="#0072B2", linestyle=":", linewidth=2, label=f"h{iteration}")
    if comparison_toggle.value:
        axis.plot(wages, value_path[iteration + 1], color="#D55E00", linestyle="--", linewidth=2.5, label=f"v{iteration + 1}(w)")
        axis.axhline(unemployment_path[iteration + 1], color="#D55E00", linestyle="--", linewidth=2, label=f"h{iteration + 1}")
    accepted = np.flatnonzero(value_path[-1] >= unemployment_path[-1])
    threshold = f"{wages[accepted[0]]:.3f}" if len(accepted) else "No acceptable grid wage"
    axis.set(title=f"Bellman update {iteration} → {iteration + 1}", xlabel="Wage offer", ylabel="Lifetime utility")
    axis.legend(ncol=2)
    figure.tight_layout()
    converged = errors[-1] <= tolerance
    mo.vstack([figure, mo.callout(f"Reservation wage: **{threshold}**  ·  Updates: **{len(errors)}**  ·  Final maximum change: **{errors[-1]:.3g}**" + ("" if converged else "  ·  **Iteration limit reached**"), kind="success" if converged else "warn")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Comparative statics

    Choose two different parameters  Other parameters stay at their selected values above
    The grid-based reservation wage changes in steps
    """)
    return


@app.cell
def _(mo):
    parameter_options = {
        "Job separation probability α": "alpha",
        "Job offer probability γ": "gamma",
        "Unemployment compensation c": "benefit",
        "Discount factor β": "beta",
        "CRRA parameter σ": "sigma",
        "First shape BB_a": "shape_a",
        "Second shape BB_b": "shape_b",
    }
    x_parameter_input = mo.ui.dropdown(options=parameter_options, value="Job separation probability α", label="Horizontal parameter")
    y_parameter_input = mo.ui.dropdown(options=parameter_options, value="Job offer probability γ", label="Vertical parameter")
    mo.hstack([x_parameter_input, y_parameter_input], widths="equal")
    return parameter_options, x_parameter_input, y_parameter_input


@app.cell
def _(alpha, benefit, beta, betabinom, gamma, mo, np, reservation_wages, shape_a, shape_b, sigma, wages, x_parameter_input, y_parameter_input):
    x_parameter = x_parameter_input.value
    y_parameter = y_parameter_input.value
    mo.stop(x_parameter == y_parameter, mo.callout("Choose two different parameters for the heatmap", kind="warn"))
    grids = {
        "alpha": np.linspace(0.05, 0.55, 25),
        "gamma": np.linspace(0.05, 1.0, 25),
        "benefit": np.linspace(2, 12, 25),
        "beta": np.linspace(0.8, 0.99, 25),
        "sigma": np.linspace(0.5, 4, 25),
        "shape_a": np.linspace(100, 1000, 25),
        "shape_b": np.linspace(100, 1000, 25),
    }
    defaults = {"alpha": alpha, "gamma": gamma, "benefit": benefit, "beta": beta, "sigma": sigma, "shape_a": shape_a, "shape_b": shape_b}
    x_grid, y_grid = grids[x_parameter], grids[y_parameter]

    def calculate(x_values, y_values):
        parameters = defaults.copy()
        parameters[x_parameter] = x_values
        parameters[y_parameter] = y_values
        distribution = betabinom.pmf(np.arange(len(wages)), len(wages) - 1, np.asarray(parameters["shape_a"])[..., None], np.asarray(parameters["shape_b"])[..., None])
        distribution = distribution / distribution.sum(axis=-1, keepdims=True)
        return reservation_wages(wages, distribution, parameters["alpha"], parameters["gamma"], parameters["beta"], parameters["benefit"], parameters["sigma"])

    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    surface = calculate(x_mesh, y_mesh)
    x_curve = calculate(x_grid, defaults[y_parameter])
    y_curve = calculate(defaults[x_parameter], y_grid)
    return defaults, surface, x_curve, x_grid, x_parameter, y_curve, y_grid, y_parameter


@app.cell(hide_code=True)
def _(defaults, mo, np, parameter_options, plt, surface, x_curve, x_grid, x_parameter, y_curve, y_grid, y_parameter):
    labels = {value: label for label, value in parameter_options.items()}
    comparative_figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    heatmap = axes[0].pcolormesh(x_grid, y_grid, np.ma.masked_invalid(surface), shading="auto", cmap="viridis")
    comparative_figure.colorbar(heatmap, ax=axes[0], label="Reservation wage")
    axes[0].set(title="Reservation wage", xlabel=labels[x_parameter], ylabel=labels[y_parameter])
    axes[1].plot(x_grid, x_curve, color="#0072B2", linewidth=2)
    axes[1].set(title=f"{labels[y_parameter]} = {defaults[y_parameter]:g}", xlabel=labels[x_parameter], ylabel="Reservation wage")
    axes[2].plot(y_grid, y_curve, color="#D55E00", linewidth=2)
    axes[2].set(title=f"{labels[x_parameter]} = {defaults[x_parameter]:g}", xlabel=labels[y_parameter], ylabel="Reservation wage")
    held_fixed = [f"{labels[name]} = {value:g}" for name, value in defaults.items() if name not in (x_parameter, y_parameter)]
    mo.vstack([comparative_figure, mo.callout("Held fixed: **" + "**  ·  **".join(held_fixed) + "**  ·  Blank values mean no wage on the grid is acceptable", kind="info")])
    return


if __name__ == "__main__":
    app.run()
