"""[Member H - مريم هانى احمد محمد]
Member H: runs all seven loops on the same dataset.  python main.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import generate, true_temp, true_power, T_AMB, K
from data_tools import load_data, find_missing, drop_missing, report_error
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import central_diff, forward_diff, backward_diff, second_diff, h_table
from integ import trapz, simpson
from ode import euler_solve, rk4_solve

LIMIT_C = 40.0   # service limit: server considered "cool" at 40 deg C


def title(s):
    print("\n" + "=" * 60 + f"\n{s}\n" + "=" * 60)


def main():
    if not os.path.exists("data.csv"):
        generate()
    os.makedirs("figures", exist_ok=True)
    t, T, P = load_data("data.csv")

    # ---- A: confidence ----
    title("A | Measurement confidence (Lecture 1)")
    r = report_error(104, 100, 5)
    print(f"Case 1: reading 104 vs 100, tol 5%  -> {r['percent']:.2f}% error, accepted={r['accepted']}")
    r30 = report_error(T[30], true_temp(30), 5)
    print(f"Real data, minute 30: abs={r30['absolute']:.3f} C, rel={r30['relative']:.4f}, "
          f"{r30['percent']:.2f}% -> accepted={r30['accepted']}")
    print("Missing readings at minutes:", t[find_missing(T)])

    # ---- B: gap ----
    title("B | Gap filling (Lecture 3)")
    tc, Tc = drop_missing(t, T)
    v_in, k_in = interpolate(tc, Tc, 25)
    v_out, k_out = interpolate(tc, Tc, 52)
    print(f"minute 25: {v_in:.3f} C ({k_in}); model value {true_temp(25):.3f}; error {abs(v_in-true_temp(25)):.3f} C")
    print(f"minute 52: {v_out:.3f} C ({k_out}); model value {true_temp(52):.3f}; error {abs(v_out-true_temp(52)):.3f} C")
    print("Extrapolation error is larger: the curve bends, the line does not.")
    T = T.copy()
    T[25] = v_in                                  # fill gap -> uniform grid again

    # ---- C: trend ----
    title("C | Trend by least squares (Lecture 4)")
    lin = line_fit(t, T)
    print(f"Linear fit T = {lin['a']:.3f} + ({lin['b']:.4f}) t ; SSE = {lin['sse']:.2f}")
    print(f"Slope {lin['b']:.4f} C/min = average cooling rate. SSE is large: cooling is curved, not linear.")
    lg = line_fit(t, np.log(T - T_AMB))           # linearised model ln(T-25)=a+b t
    k_fit = -lg["b"]
    print(f"Log-linear fit: ln(T-25) = {lg['a']:.3f} + ({lg['b']:.4f}) t ; SSE = {lg['sse']:.4f}  -> k = {k_fit:.4f} 1/min")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(t, T, "o", ms=4, label="data"); ax[0].plot(t, lin["y_hat"], "r-", label="linear fit")
    ax[0].set_xlabel("time (min)"); ax[0].set_ylabel("temp (C)"); ax[0].legend()
    ax[1].plot(t, np.log(T - T_AMB), "o", ms=4); ax[1].plot(t, lg["y_hat"], "r-")
    ax[1].set_xlabel("time (min)"); ax[1].set_ylabel("ln(T-25)")
    fig.tight_layout(); fig.savefig("figures/fit.png", dpi=130); plt.close(fig)

    model = lambda x: T_AMB + np.exp(lg["a"] + lg["b"] * x)
    dmodel = lambda x: lg["b"] * np.exp(lg["a"] + lg["b"] * x)

    # ---- D: decision ----
    title("D | Decision point: when does T reach 40 C? (Lecture 5)")
    f = lambda x: model(x) - LIMIT_C
    rb, ib = bisection(f, 0, 48)
    rn, inn = newton(f, dmodel, 10)
    print(f"Bisection: t = {rb:.6f} min in {ib} iterations")
    print(f"Newton   : t = {rn:.6f} min in {inn} iterations")
    print(f"Exact (hidden truth): {np.log(60/15)/K:.4f} min")
    try:
        bisection(f, 30, 48)
    except ValueError as e:
        print("Invalid interval [30,48] rejected:", e)


    # uncertainty from sensor noise: re-draw the 2% noise 300 times, refit, and re-solve for the crossing time
    rng = np.random.default_rng(2026)
    times = []
    for _ in range(300):
        Tn = true_temp(t) * (1 + rng.uniform(-0.02, 0.02, t.size))
        fn = line_fit(t, np.log(Tn - T_AMB))
        times.append(bisection(lambda x: T_AMB + np.exp(fn["a"] + fn["b"] * x) - LIMIT_C, 0, 48)[0])
    times = np.array(times)
    sigma_t = float(times.std(ddof=1))
    print(f"Noise uncertainty (300 simulations): mean {times.mean():.3f} min, std {sigma_t:.3f} min, "
          f"95% range [{np.percentile(times, 2.5):.2f}, {np.percentile(times, 97.5):.2f}] min, "
          f"min-max [{times.min():.2f}, {times.max():.2f}] min")

    # ---- E: rate of change ----
    title("E | Rate of change at t = 10 (Lecture 6)")
    exact = -60 * K * np.exp(-K * 10)
    print(f"Exact dT/dt = {exact:.6f} C/min")
    print("h            err_forward   err_backward  err_central")
    for h, a, b, c in h_table(true_temp, exact, 10.0, [1e-1, 1e-5, 1e-12]):
        print(f"{h:<12.0e} {a:<13.3e} {b:<13.3e} {c:.3e}")
    print("Large h -> truncation error dominates; tiny h -> rounding error dominates.")
    print(f"From DATA, central diff, h=1 min: {central_diff(lambda x: T[int(x)], 10, 1):.4f} C/min")
    print("  (far from exact: differencing NOISY data amplifies the 2% noise - differentiate the fitted model instead)")
    print(f"Second derivative at 10 (model): {second_diff(true_temp, 10.0, 1e-2):.5f} C/min^2")

    # ---- F: accumulated energy ----
    title("F | Accumulated energy (Lecture 7)")
    exact_E = (200 * 48 + 300 * (1 - np.exp(-K * 48)) / K) / 60
    et, es = trapz(t, P) / 60, simpson(t, P) / 60
    print(f"Energy over 48 min (W*min/60 = Wh): trapezoid {et:.3f} Wh, Simpson {es:.3f} Wh, exact {exact_E:.3f} Wh")
    print(f"errors: trapezoid {abs(et-exact_E):.3f} Wh, Simpson {abs(es-exact_E):.3f} Wh (readings carry 2% noise)")
    try:
        simpson(t[:-1], P[:-1])
    except ValueError as e:
        print("Case 4: odd number of intervals rejected:", e)
    # energy until the service limit is reached (the project question): 0 -> t_star
    t_star = rn
    P_star = interpolate(t, P, t_star)[0]
    E_lim_simp = simpson(t[:27], P[:27]) / 60 + trapz([t[26], t[27], t_star], [P[26], P[27], P_star]) / 60
    E_lim_trap = trapz(np.append(t[:28], t_star), np.append(P[:28], P_star)) / 60
    E_lim_exact = (200 * t_star + 300 * (1 - np.exp(-K * t_star)) / K) / 60
    print(f"Energy until T reaches {LIMIT_C:.0f} C (t = {t_star:.2f} min): trapezoid {E_lim_trap:.3f} Wh, "
          f"Simpson+trapezoid {E_lim_simp:.3f} Wh, exact {E_lim_exact:.3f} Wh")
    print(f"errors: trapezoid {abs(E_lim_trap-E_lim_exact):.3f} Wh, Simpson {abs(E_lim_simp-E_lim_exact):.3f} Wh")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, P, ".-", ms=3, lw=1, color="tab:blue", label="power readings")
    ax.fill_between(t, P, where=t <= t_star, alpha=0.35, color="tab:orange", label=f"energy until limit = {E_lim_simp:.0f} Wh")
    ax.fill_between(t, P, where=t >= t_star, alpha=0.12, color="tab:blue", label=f"rest of record (total {es:.0f} Wh)")
    ax.axvline(t_star, color="r", ls="--", lw=1)
    ax.text(t_star + 0.5, P.max() * 0.97, f"T = {LIMIT_C:.0f} C at {t_star:.1f} min", color="r", fontsize=9)
    ax.set_xlabel("time (min)"); ax.set_ylabel("power (W)"); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig("figures/energy.png", dpi=130); plt.close(fig)

    # ---- G: ODE ----
    title("G | Prediction by ODE dT/dt = -k (T - 25) (Lecture 8)")
    fo = lambda tt, y: -k_fit * (y - T_AMB)
    exact_sol = lambda tt: T_AMB + (T[0] - T_AMB) * np.exp(-k_fit * tt)
    fig, ax = plt.subplots(figsize=(7, 4))
    for h in (0.5, 0.1):
        te, ye = euler_solve(fo, 0, T[0], 48, h)
        tr, yr = rk4_solve(fo, 0, T[0], 48, h)
        ee = np.max(np.abs(ye - exact_sol(te))); er = np.max(np.abs(yr - exact_sol(tr)))
        print(f"h={h}: max error Euler {ee:.3e} C | RK4 {er:.3e} C")
        ax.plot(te, ye, label=f"Euler h={h}")
    ax.plot(t, exact_sol(t), "k--", label="exact"); ax.plot(t, T, ".", ms=3, label="data")
    ax.set_xlabel("time (min)"); ax.set_ylabel("temp (C)"); ax.legend()
    fig.tight_layout(); fig.savefig("figures/ode.png", dpi=130); plt.close(fig)
    t_ode = np.log((T[0] - T_AMB) / (LIMIT_C - T_AMB)) / k_fit
    print(f"ODE prediction: T reaches {LIMIT_C:.0f} C at t = {t_ode:.2f} min (loop D gave {rn:.2f} min)")
    print("Euler error shrinks ~5x when h shrinks 5x (order 1); RK4 is far smaller (order 4).")

    title("DECISION")
    print(f"The server reaches {LIMIT_C:.0f} C after about {rn:.1f} min (+-{2*sigma_t:.1f} min at 2 sigma, from 2% sensor noise).")
    print(f"Energy used until then: about {E_lim_simp:.0f} Wh (whole 48-min record: {es:.0f} Wh). "
          "Limits: linear fit is poor for a curved cooldown; model assumes ambient = 25 C.")


if __name__ == "__main__":
    main()
