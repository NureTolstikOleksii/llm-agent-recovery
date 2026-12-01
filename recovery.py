"""Модуль вибору дії відновлення LLM-агента після збою виклику інструмента.

Файл містить:
  1. Profile        – параметри стенда;
  2. Model          – корисність дії, вибір дії, приріст корисності від діагностики;
  3. CascadePolicy  – вибір дії відновлення з каскадною діагностикою;
  4. Middleware     – виконання завдання і облік бюджету;
  5. FaultInjector  – тестове середовище: імітація збоїв і LLM-діагностики.
"""
from dataclasses import dataclass, field


# ---------------------------------------------------------------- 1. Параметри стенда
@dataclass
class Profile:
    value: float = 6000          # цінність виконаного завдання, токенів
    budget: float = 6000         # бюджет завдання, токенів
    steps: int = 5               # кількість викликів інструментів у завданні
    step_cost: float = 400       # вартість звичайного кроку
    p_fail: float = 0.3          # імовірність збою виклику
    cost: dict = field(default_factory=lambda: {"retry": 200, "fix": 700, "replan": 2000})
    diag: dict = field(default_factory=lambda: {"small": (300, 0.75), "large": (1200, 0.95)})
    # код помилки: (частка серед збоїв, можливі причини з імовірностями)
    codes: dict = field(default_factory=lambda: {
        "503": (0.25, {"transient": 1.0}),
        "429": (0.20, {"rate": 1.0}),
        "timeout": (0.15, {"transient": 0.5, "permanent": 0.5}),
        "400": (0.30, {"bad_args": 0.5, "api_change": 0.5}),
        "down": (0.10, {"permanent": 1.0}),
    })

    def p_success(self, action, cause, backoff=True):
        """Імовірність, що дія усуне збій з даною причиною."""
        table = {"transient": {"retry": .85 if backoff else .6, "fix": .1, "replan": .7},
                 "rate": {"retry": .9 if backoff else .3, "fix": .05, "replan": .6},
                 "permanent": {"retry": .02, "fix": .02, "replan": .75},
                 "bad_args": {"retry": .05, "fix": .85, "replan": .3},
                 "api_change": {"retry": .02, "fix": .05, "replan": .8}}
        return table[cause][action]


# ---------------------------------------------------------------- 2. Модель корисності
class Model:
    def __init__(self, profile, backoff=True):
        self.pr, self.backoff = profile, backoff

    def utility(self, a, belief):
        """Корисність дії: імовірність успіху · цінність завдання – вартість дії."""
        p = sum(w * self.pr.p_success(a, c, self.backoff) for c, w in belief.items())
        return p * self.pr.value - self.pr.cost[a]

    def best(self, belief, allowed, available):
        """Найкорисніша дія серед доступних за бюджетом; None – припинити спроби."""
        cand = [(self.utility(a, belief), a) for a in allowed if self.pr.cost[a] <= available]
        if not cand:
            return None, 0.0
        u, a = max(cand)
        return (a, u) if u > 0 else (None, u)

    @staticmethod
    def after_diagnosis(reported, acc, belief):
        """Імовірності причин після висновку діагностики з точністю acc."""
        others = [c for c in belief if c != reported]
        return {reported: acc, **{c: (1 - acc) / len(others) for c in others}}

    def delta_u(self, belief, acc, allowed, available):
        """Очікуваний приріст корисності від діагностики (ΔU)."""
        if len(belief) < 2:
            return 0.0
        u0 = max(self.best(belief, allowed, available)[1], 0)
        ev = 0.0
        for true_c, w in belief.items():
            for rep in belief:
                pr = acc if rep == true_c else (1 - acc) / (len(belief) - 1)
                a, _ = self.best(self.after_diagnosis(rep, acc, belief), allowed, available)
                if a:
                    ev += w * pr * (self.pr.p_success(a, true_c, self.backoff) * self.pr.value - self.pr.cost[a])
        return ev - u0


# ---------------------------------------------------------------- 3. Стратегія відновлення
class CascadePolicy:
    """Налаштування x1–x5 відповідають факторам експерименту:
    retry_limit (x1), backoff (x2), diagnosis "always"/"voi" (x3), diag (x4), allow_replan (x5)."""

    def __init__(self, profile, retry_limit=3, backoff=True, diagnosis="voi", diag=None, allow_replan=True):
        self.pr, self.model = profile, Model(profile, backoff)
        self.retry_limit, self.diagnosis, self.allow_replan = retry_limit, diagnosis, allow_replan
        self.diag_cost, self.acc = diag or profile.diag["small"]

    def recover(self, code, tool, mw):
        belief = dict(self.pr.codes[code][1])      # рівень 1: можливі причини за кодом помилки
        retries, diagnosed = 0, False
        while True:
            allowed = ["fix"] + (["retry"] if retries < self.retry_limit else []) + \
                      (["replan"] if self.allow_replan else [])
            # рівень 2: LLM-діагностика неоднозначного збою
            if len(belief) > 1 and not diagnosed and self.diag_cost <= mw.left:
                if self.diagnosis == "always" or \
                        self.model.delta_u(belief, self.acc, allowed, mw.left - self.diag_cost) > self.diag_cost:
                    mw.spend(self.diag_cost); diagnosed = True
                    belief = self.model.after_diagnosis(tool.diagnose(list(belief), self.acc), self.acc, belief)
            a, _ = self.model.best(belief, allowed, mw.left)
            if a is None:
                return False                        # жодна дія не окупається
            mw.spend(self.pr.cost[a])
            retries += a == "retry"
            if tool.apply(a):
                return True


# ---------------------------------------------------------------- 4. Виконання завдання
class Middleware:
    def __init__(self, profile, policy):
        self.pr, self.policy = profile, policy

    def spend(self, tokens):
        self.left -= tokens
        self.spent += tokens

    def run_task(self, tool):
        """Виконати завдання. Повертає (успіх 0/1, витрачено токенів)."""
        self.left, self.spent = self.pr.budget, 0
        for _ in range(self.pr.steps):
            if self.pr.step_cost > self.left:
                return 0, self.spent
            self.spend(self.pr.step_cost)
            code = tool.call()
            if code and not self.policy.recover(code, tool, self):
                return 0, self.spent
        return 1, self.spent


# ---------------------------------------------------------------- 5. Тестове середовище
class FaultInjector:
    """Імітує інструмент зі збоями та LLM-діагностику. Причина збою прихована від модуля."""

    def __init__(self, profile, rng, backoff=True):
        self.pr, self.rng, self.backoff, self.cause = profile, rng, backoff, None

    def call(self):
        """None – виклик успішний, інакше код помилки."""
        if self.rng.random() >= self.pr.p_fail:
            return None
        codes = list(self.pr.codes)
        code = self.rng.choices(codes, [self.pr.codes[c][0] for c in codes])[0]
        causes = self.pr.codes[code][1]
        self.cause = self.rng.choices(list(causes), list(causes.values()))[0]
        return code

    def apply(self, action):
        return self.rng.random() < self.pr.p_success(action, self.cause, self.backoff)

    def diagnose(self, candidates, acc):
        if self.rng.random() < acc:
            return self.cause
        return self.rng.choice([c for c in candidates if c != self.cause])
