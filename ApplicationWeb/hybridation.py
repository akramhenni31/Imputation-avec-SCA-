"""Hybride AOA–SCA pour mealpy (>= 3.0).

Idée : pour CHAQUE composante d'un candidat, à l'itération t sur T,
  - avec la probabilité  p_sca = 1 - t/T  -> règle du SCA (sinus / cosinus autour de P*),
  - sinon                                 -> règle de l'AOA (division, multiplication,
                                             soustraction ou addition autour de P*).

Début de run : surtout du SCA (le candidat garde sa « mémoire » et explore autour de P*).
Fin de run   : surtout de l'AOA (pas pilotés par MOP qui décroît, ancrés sur P*).

Comme dans les versions mealpy du SCA et de l'AOA, on garde pour chaque candidat la
meilleure des deux positions (ancienne / nouvelle) : la comparaison reste équitable.
"""

import numpy as np
from mealpy import Optimizer


class HybridAOASCA(Optimizer):
    def __init__(
        self,
        epoch: int = 10000,
        pop_size: int = 100,
        alpha: float = 5,
        miu: float = 0.5,
        moa_min: float = 0.2,
        moa_max: float = 0.9,
        a: float = 2.0,
        **kwargs
    ) -> None:
        """
        epoch, pop_size : budget (comme pour tous les optimiseurs)
        alpha, miu, moa_min, moa_max : paramètres de l'AOA (valeurs par défaut de l'article)
        a : amplitude initiale de r1 dans le SCA (2 dans l'article)
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.alpha = self.validator.check_int("alpha", alpha, [2, 10])
        self.miu = self.validator.check_float("miu", miu, [0.1, 2.0])
        self.moa_min = self.validator.check_float("moa_min", moa_min, (0, 0.41))
        self.moa_max = self.validator.check_float("moa_max", moa_max, (0.41, 1.0))
        self.a = self.validator.check_float("a", a, (0, 10.0))
        self.set_parameters(
            ["epoch", "pop_size", "alpha", "miu", "moa_min", "moa_max", "a"]
        )
        self.sort_flag = False

    def evolve(self, epoch):
        T, n = self.epoch, self.problem.n_dims
        lb, ub = self.problem.lb, self.problem.ub
        best = self.g_best.solution

        # Paramètres du SCA
        r1 = self.a * (1.0 - epoch / T)
        # Paramètres de l'AOA
        moa = self.moa_min + epoch * ((self.moa_max - self.moa_min) / T)
        mop = 1 - ((epoch + 1) ** (1.0 / self.alpha)) / (T ** (1.0 / self.alpha))
        scale = (ub - lb) * self.miu + lb
        # Probabilité d'utiliser la règle SCA pour une composante (décroît de 1 vers 0)
        p_sca = 1.0 - epoch / T

        pop_new = []
        for idx in range(self.pop_size):
            x = self.pop[idx].solution

            # --- règle SCA (vectorisée sur les N composantes)
            r2 = 2 * np.pi * self.generator.random(n)
            r3 = 2 * self.generator.random(n)
            r4 = self.generator.random(n)
            trig = np.where(r4 < 0.5, np.sin(r2), np.cos(r2))
            x_sca = x + r1 * trig * np.abs(r3 * best - x)

            # --- règle AOA (vectorisée)
            q1, q2, q3 = (
                self.generator.random(n),
                self.generator.random(n),
                self.generator.random(n),
            )
            explore = np.where(
                q2 < 0.5, best / (mop + self.EPSILON) * scale, best * mop * scale
            )
            exploit = np.where(q3 < 0.5, best - mop * scale, best + mop * scale)
            x_aoa = np.where(q1 > moa, explore, exploit)

            # --- choix de la règle, composante par composante
            use_sca = self.generator.random(n) < p_sca
            pos_new = self.correct_solution(np.where(use_sca, x_sca, x_aoa))

            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(
                    agent, self.pop[idx], self.problem.minmax
                )
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(
                self.pop, pop_new, self.problem.minmax
            )
