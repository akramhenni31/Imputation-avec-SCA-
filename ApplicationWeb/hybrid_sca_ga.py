"""
Hybridation SCA–GA (mémétique) pour l'imputation de valeurs manquantes.

Stratégie :
- Chaque itération applique d'abord la mise à jour SCA (exploration/exploitation
  pilotée par r1 qui décroît linéairement de 2 à 0).
- Toutes les `ga_freq` générations, on applique les opérateurs génétiques
  (sélection par tournoi + croisement arithmétique + mutation gaussienne)
  pour diversifier la population.
- Élitisme : lors de l'étape GA, les `n_elites` meilleurs individus sont conservés.
"""

import numpy as np
from mealpy.optimizer import Optimizer


class HybridSCAGA(Optimizer):
    def __init__(
        self,
        epoch=100,
        pop_size=30,
        pc=0.8,
        pm=0.1,
        sigma_frac=0.1,
        ga_freq=5,
        n_elites=2,
        k_tournament=3,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.pc = self.validator.check_float("pc", pc, [0.0, 1.0])
        self.pm = self.validator.check_float("pm", pm, [0.0, 1.0])
        self.sigma_frac = self.validator.check_float(
            "sigma_frac", sigma_frac, [0.0, 1.0]
        )
        self.ga_freq = self.validator.check_int("ga_freq", ga_freq, [1, 100000])
        self.n_elites = self.validator.check_int(
            "n_elites", n_elites, [0, self.pop_size]
        )
        self.k_tournament = self.validator.check_int(
            "k_tournament", k_tournament, [2, self.pop_size]
        )
        self.set_parameters(
            [
                "epoch",
                "pop_size",
                "pc",
                "pm",
                "sigma_frac",
                "ga_freq",
                "n_elites",
                "k_tournament",
            ]
        )
        self.sort_flag = False

    def initialization(self):
        """Population aléatoire, dont 2 individus rapprochés du centre du domaine."""
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)
        center = 0.5 * (self.problem.lb + self.problem.ub)
        for i in range(2):
            new_pos = 0.5 * self.pop[i].solution + 0.5 * center
            self.pop[i] = self.generate_agent(self.correct_solution(new_pos))

    # --- Opérateurs GA ---
    def _tournament(self):
        idx = self.generator.choice(
            self.pop_size, size=self.k_tournament, replace=False
        )
        best = idx[0]
        for i in idx[1:]:
            if self.compare_target(
                self.pop[i].target, self.pop[best].target, self.problem.minmax
            ):
                best = i
        return self.pop[best].solution.copy()

    def _crossover_arithmetic(self, p1, p2):
        alpha = self.generator.random(self.problem.n_dims)
        return alpha * p1 + (1 - alpha) * p2, alpha * p2 + (1 - alpha) * p1

    def _mutate_gaussian(self, child):
        sigma = self.sigma_frac * (self.problem.ub - self.problem.lb)
        mask = self.generator.random(self.problem.n_dims) < self.pm
        noise = self.generator.normal(0.0, 1.0, self.problem.n_dims) * sigma
        return self.correct_solution(np.where(mask, child + noise, child))

    def _ga_step(self):
        ordered = self.get_sorted_population(self.pop, self.problem.minmax)
        new_pop = ordered[: self.n_elites]
        while len(new_pop) < self.pop_size:
            p1, p2 = self._tournament(), self._tournament()
            if self.generator.random() < self.pc:
                p1, p2 = self._crossover_arithmetic(p1, p2)
            for child in (p1, p2):
                if len(new_pop) < self.pop_size:
                    new_pop.append(self.generate_agent(self._mutate_gaussian(child)))
        return new_pop

    # --- Une itération (appelée par Optimizer.solve) ---
    def evolve(self, epoch):
        r1 = 2.0 * (1 - epoch / self.epoch)
        new_pop = []
        for agent in self.pop:
            pos = agent.solution
            r2 = self.generator.uniform(0, 2 * np.pi, self.problem.n_dims)
            r3 = self.generator.uniform(0, 2, self.problem.n_dims)
            r4 = self.generator.random(self.problem.n_dims)
            wave = np.where(r4 < 0.5, np.sin(r2), np.cos(r2))
            new_pos = pos + r1 * wave * np.abs(r3 * self.g_best.solution - pos)
            new_pop.append(self.generate_agent(self.correct_solution(new_pos)))
        self.pop = new_pop

        if epoch % self.ga_freq == 0:
            # met d'abord à jour le meilleur global, pour ne pas le perdre dans le GA
            _, self.g_best = self.update_global_best_agent(self.pop, save=False)
            self.pop = self._ga_step()
