"""Пробний експеримент: повний факторний план 2^5 за налаштуваннями модуля.
Запуск:  python experiments.py
"""
import itertools, json, random
import numpy as np
from scipy import stats
from recovery import Profile, CascadePolicy, Middleware, FaultInjector

PR = Profile()
FACTORS = ["x1 ліміт повторів", "x2 затримка між повторами", "x3 правило діагностики",
           "x4 модель діагностики", "x5 перепланування"]


def run(x, n=3000, seed=2026):
    x1, x2, x3, x4, x5 = x
    policy = CascadePolicy(PR, retry_limit=3 if x1 > 0 else 1, backoff=x2 > 0,
                           diagnosis="always" if x3 < 0 else "voi",
                           diag=PR.diag["small" if x4 < 0 else "large"], allow_replan=x5 > 0)
    tool, mw = FaultInjector(PR, random.Random(seed), backoff=x2 > 0), Middleware(PR, policy)
    ok = tok = 0
    for _ in range(n):
        s, t = mw.run_task(tool)
        ok += s; tok += t
    return tok / ok / 1000, ok / n


if __name__ == "__main__":
    plan = list(itertools.product([-1, 1], repeat=5))
    res = [run(x) for x in plan]
    X = np.array(plan, float); y = np.array([r[0] for r in res]); P = np.array([r[1] for r in res])
    N = len(y)
    k = np.array([y.mean()] + [(X[:, j] * y).mean() for j in range(5)])     # k_j = Σ x_ji y_i / N
    fit = np.c_[np.ones(N), X] @ k
    sse, sst = ((y - fit) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    df = N - 6
    se = np.sqrt(sse / df)                                                  # стандартна похибка
    t = k / (se / np.sqrt(N)); p = 2 * stats.t.sf(abs(t), df)               # значущість коефіцієнтів
    R2 = 1 - sse / sst; F = (R2 / 5) / ((1 - R2) / df)
    best = np.array([1, 1, 1, -1, 1])
    forecast = k[0] + k[1:] @ best
    control = run(tuple(best), seed=777)                                    # нові випадкові збої
    out = dict(plan=[list(x) for x in plan], Y=y.tolist(), P=P.tolist(), k=k.tolist(), p=p.tolist(),
               R2=R2, se=se, F=F, pF=float(stats.f.sf(F, 5, df)), forecast=forecast,
               control=dict(Y=control[0], P=control[1]),
               P_replan={"off": float(P[X[:, 4] < 0].mean()), "on": float(P[X[:, 4] > 0].mean())})
    json.dump(out, open("results.json", "w"), ensure_ascii=False, indent=1)

    print(f"Y = {k[0]:.4f}" + "".join(f" {k[j+1]:+.4f}·x{j+1}" for j in range(5)))
    for j in range(5):
        print(f"  {FACTORS[j]:28s} k = {k[j+1]:+.4f}   p = {p[j+1]:.3g}")
    print(f"R² = {R2:.3f}, стандартна похибка = {se:.4f}, F = {F:.1f}")
    print(f"прогноз = {forecast:.4f}, контроль = {control[0]:.4f} (P = {control[1]:.3f}), "
          f"похибка = {abs(control[0]-forecast)/control[0]*100:.1f} %")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 12})
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ["x1", "x2", "x3", "x4", "x5"]
    bars = ax.bar(names, k[1:], color=["#4d4d4d" if v < 0 else "#a6a6a6" for v in k[1:]], edgecolor="k")
    for b, v in zip(bars, k[1:]):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v > 0 else -0.045), f"{v:.4f}".replace(".", ","), ha="center")
    ax.axhline(0, color="k", lw=.8); ax.set_ylabel("Коефіцієнт, тис. токенів"); ax.set_ylim(-0.62, 0.3)
    plt.tight_layout(); plt.savefig("fig_coef.png", dpi=200)
