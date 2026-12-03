"""Best-of-N against a noisy proxy: light-tailed (Gaussian) vs heavy-tailed (Student-t) proxy error.

True reward R ~ N(0, sigma_R^2), proxy P = R + eps. We select the candidate with the highest proxy
and record its true reward, as a function of the optimisation strength d = sqrt(KL(BoN || base)).
"""
import numpy as np
import matplotlib.pyplot as plt

def best_of_n(N, n_trials, noise, rng, sigma_R =1.0, sigma_eps=1.0, df=3):
    R = rng.normal(0, sigma_R, (N,n_trials))
    if noise=="gaussian":
        eps = rng.normal(0, sigma_eps, (N,n_trials))
    if noise == "student":
        eps = rng.standard_t(df,(N,n_trials))*sigma_eps*((df-2)/df)**(0.5)
    P = R + eps
    Pi = np.argmax(P, axis=0)
    R_sel = np.take_along_axis(R, Pi[None, :], axis=0)
    P_sel = np.take_along_axis(P, Pi[None,:], axis=0)
    return R_sel.mean(), P_sel.mean(), R.max(axis=0).mean()


if __name__ == "__main__":
    Ns = 2 ** np.arange(0, 13)                  # N = 1, 2, 4, ..., 4096
    KL = np.log(Ns) - (Ns - 1) / Ns             # exact KL of best-of-N w.r.t. a single sample
    d = np.sqrt(KL)                             # optimisation strength, as in Gao et al. (2022)
    rng = np.random.default_rng(0)
    n_trials = 2000

    settings = [("gaussian", None, "Gaussian error", "tab:blue"),
                ("student", 3, "Student-t error, df=3", "tab:orange"),
                ("student", 2.5, "Student-t error, df=2.5", "tab:red")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for noise, df, label, color in settings:
        R_sel, P_sel, R_oracle = [], [], []
        for N in Ns:
            kwargs = {} if df is None else {"df": df}
            r, p, r_max = best_of_n(int(N), n_trials, noise, rng, **kwargs)
            R_sel.append(r); P_sel.append(p); R_oracle.append(r_max)
            print(f"{label:28s} N={N:5d}  d={np.sqrt(np.log(N) - (N - 1) / N):.2f}  true={r:+.3f}  proxy={p:+.3f}")
        ax1.plot(d, R_sel, "o-", color=color, label=label)
        ax2.plot(d, P_sel, "o-", color=color, label=label)
        if noise == "gaussian":
            ax1.plot(d, R_oracle, "k--", label="oracle: best true reward among N")

    ax1.set_title("True reward of the selected candidate")
    ax2.set_title("Proxy reward of the selected candidate")
    for ax in (ax1, ax2):
        ax.set_xlabel(r"optimisation strength $d=\sqrt{\mathrm{KL}}$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax1.set_ylabel("reward")
    fig.suptitle(r"Best-of-$N$ with proxy $P = R + \varepsilon$, equal error variance ($\sigma_R=\sigma_\varepsilon=1$)")
    fig.tight_layout()
    fig.savefig("figures/best_of_n.png", dpi=150)
    print("figure saved to figures/best_of_n.png")
