"""
AmbuLink - Test PFE ING-01 : mini moteur de dispatch d'ambulances.

Probleme : 5 ambulances, 10 appels d'urgence (coordonnees fictives).
On compare trois methodes d'affectation :
  1. Glouton "ordre d'arrivee" : baseline simple, ignore la gravite.
  2. Glouton "par priorite"    : baseline equitable, traite d'abord les urgences vitales.
  3. Optimal (algorithme hongrois) : vision globale + priorites.

Puis on verifie que le resultat n'est pas du au hasard en repetant
l'experience sur 100 scenarios aleatoires.

Lancer :  python dispatch.py
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

# --------------------------------------------------------------------------
# 1. Hypotheses du modele (toutes explicites pour etre discutables)
# --------------------------------------------------------------------------
SEED = 42                 # graine fixe -> resultats reproductibles
N_AMBULANCES = 5
N_CALLS = 10
MAP_SIZE_KM = 20.0        # carte carree de 20 km x 20 km (ordre de grandeur d'une ville)
SPEED_KMH = 50.0          # vitesse moyenne constante (simplification, pas de trafic)
MISSION_MIN = 30.0        # duree d'une mission (trajet + prise en charge), fixe
SLOTS_PER_AMBULANCE = N_CALLS // N_AMBULANCES  # 2 missions successives par ambulance

# Priorite 1 = urgence vitale, 2 = urgence moyenne, 3 = urgence legere.
# Le poids multiplie le temps de reponse : attendre coute plus cher si c'est vital.
PRIORITY_WEIGHT = {1: 3.0, 2: 2.0, 3: 1.0}


@dataclass
class Ambulance:
    id: str
    x: float
    y: float


@dataclass
class Call:
    id: str
    x: float
    y: float
    priority: int


@dataclass
class Assignment:
    call: Call
    ambulance: Ambulance
    wait_min: float      # attente avant le depart (si l'ambulance finit une autre mission)
    travel_min: float    # temps de trajet jusqu'au patient

    @property
    def response_min(self) -> float:
        return self.wait_min + self.travel_min


# --------------------------------------------------------------------------
# 2. Donnees fictives
# --------------------------------------------------------------------------
def generate_data(seed: int = SEED):
    """Genere 5 ambulances et 10 appels aleatoires mais reproductibles."""
    rng = np.random.default_rng(seed)
    ambulances = [
        Ambulance(f"A{i + 1}", *rng.uniform(0, MAP_SIZE_KM, 2))
        for i in range(N_AMBULANCES)
    ]
    priorities = rng.choice([1, 2, 3], size=N_CALLS, p=[0.3, 0.4, 0.3])
    calls = [
        Call(f"C{i + 1}", *rng.uniform(0, MAP_SIZE_KM, 2), int(priorities[i]))
        for i in range(N_CALLS)
    ]
    return ambulances, calls


def travel_time_matrix(ambulances, calls) -> np.ndarray:
    """Matrice (appels x ambulances) des temps de trajet en minutes.

    Distance euclidienne (ligne droite) : simplification a remplacer par OSRM.
    """
    amb = np.array([[a.x, a.y] for a in ambulances])
    cal = np.array([[c.x, c.y] for c in calls])
    dist_km = np.linalg.norm(cal[:, None, :] - amb[None, :, :], axis=2)
    return dist_km / SPEED_KMH * 60.0


# --------------------------------------------------------------------------
# 3. Methode 1 : baseline gloutonne
# --------------------------------------------------------------------------
def greedy_dispatch(ambulances, calls, travel, by_priority: bool = False) -> list[Assignment]:
    """Methode gloutonne : un appel a la fois, choix local.

    Pour chaque appel, on choisit l'ambulance qui arrive le plus tot
    (en tenant compte de sa disponibilite). Aucune vision d'ensemble :
    un choix local peut penaliser les appels suivants.

    - by_priority=False : appels traites dans l'ordre d'arrivee (baseline simple).
    - by_priority=True  : urgences vitales traitees d'abord (baseline equitable).
    """
    order = range(len(calls))
    if by_priority:
        order = sorted(order, key=lambda i: calls[i].priority)  # tri stable

    free_at = {a.id: 0.0 for a in ambulances}  # minute ou chaque ambulance se libere
    result = []
    for i in order:
        best = min(
            range(len(ambulances)),
            key=lambda j: free_at[ambulances[j].id] + travel[i, j],
        )
        amb = ambulances[best]
        result.append(Assignment(calls[i], amb, free_at[amb.id], travel[i, best]))
        free_at[amb.id] += MISSION_MIN
    return sorted(result, key=lambda a: int(a.call.id[1:]))


# --------------------------------------------------------------------------
# 4. Methode 2 : affectation optimale globale (algorithme hongrois)
# --------------------------------------------------------------------------
def optimal_dispatch(ambulances, calls, travel) -> list[Assignment]:
    """Affectation globale qui minimise la somme ponderee des temps de reponse.

    Astuce : chaque ambulance est dupliquee en 2 "creneaux" (1re et 2e mission).
    On obtient une matrice carree 10 appels x 10 creneaux, que l'algorithme
    hongrois resout de facon optimale en O(n^3).

    Cout(appel, creneau) = poids(priorite) x (attente du creneau + trajet)
      - creneau 1 : attente = 0
      - creneau 2 : attente = MISSION_MIN (l'ambulance finit d'abord sa 1re mission)
    Les appels vitaux (poids eleve) sont donc naturellement servis en premier,
    et chaque ambulance recoit exactement 2 missions (charge equilibree).
    """
    slots = [(j, s) for j in range(len(ambulances)) for s in range(SLOTS_PER_AMBULANCE)]
    cost = np.zeros((len(calls), len(slots)))
    for i, call in enumerate(calls):
        for k, (j, s) in enumerate(slots):
            response = s * MISSION_MIN + travel[i, j]
            cost[i, k] = PRIORITY_WEIGHT[call.priority] * response

    rows, cols = linear_sum_assignment(cost)
    result = []
    for i, k in zip(rows, cols):
        j, s = slots[k]
        result.append(Assignment(calls[i], ambulances[j], s * MISSION_MIN, travel[i, j]))
    return sorted(result, key=lambda a: int(a.call.id[1:]))


# --------------------------------------------------------------------------
# 5. Evaluation
# --------------------------------------------------------------------------
def metrics(assignments: list[Assignment]) -> dict:
    resp = np.array([a.response_min for a in assignments])
    weights = np.array([PRIORITY_WEIGHT[a.call.priority] for a in assignments])
    vital = [a.response_min for a in assignments if a.call.priority == 1]
    return {
        "Temps de reponse moyen (min)": resp.mean(),
        "Temps moyen urgences vitales P1 (min)": float(np.mean(vital)) if vital else float("nan"),
        "Temps de reponse maximum (min)": resp.max(),
        "Cout pondere par priorite": float((weights * resp).sum()),
    }


def print_report(name: str, assignments: list[Assignment]) -> None:
    print(f"\n=== {name} ===")
    for a in assignments:
        print(
            f"{a.call.id:>3} (P{a.call.priority}) -> {a.ambulance.id} | "
            f"attente {a.wait_min:4.0f} min + trajet {a.travel_min:5.1f} min "
            f"= {a.response_min:5.1f} min"
        )


# --------------------------------------------------------------------------
# 6. Visualisation
# --------------------------------------------------------------------------
def plot(ambulances, calls, methods: dict, path="carte.png") -> None:
    """Une carte par methode : etoiles = ambulances, autres formes = appels."""
    colors = plt.cm.tab10(np.arange(len(ambulances)))
    amb_color = {a.id: colors[i] for i, a in enumerate(ambulances)}
    marker = {1: "X", 2: "s", 3: "o"}

    fig, axes = plt.subplots(1, len(methods), figsize=(6.6 * len(methods), 7.4),
                             sharex=True, sharey=True)
    for ax, (title, assignments) in zip(axes, methods.items()):
        m = metrics(assignments)
        for a in assignments:
            c = amb_color[a.ambulance.id]
            style = "-" if a.wait_min == 0 else "--"  # pointille = 2e mission
            ax.plot([a.ambulance.x, a.call.x], [a.ambulance.y, a.call.y],
                    style, color=c, alpha=0.7, lw=1.6)
            ax.scatter(a.call.x, a.call.y, marker=marker[a.call.priority],
                       s=120, color=c, edgecolor="black", zorder=3)
            ax.annotate(a.call.id, (a.call.x, a.call.y),
                        textcoords="offset points", xytext=(6, 6), fontsize=8)
        for amb in ambulances:
            ax.scatter(amb.x, amb.y, marker="*", s=420, color=amb_color[amb.id],
                       edgecolor="black", zorder=4)
            ax.annotate(amb.id, (amb.x, amb.y), textcoords="offset points",
                        xytext=(8, -14), fontweight="bold")
        ax.set_title(f"{title}\nP1 : {m['Temps moyen urgences vitales P1 (min)']:.1f} min"
                     f" | moyenne : {m['Temps de reponse moyen (min)']:.1f} min", fontsize=10)
        ax.set_xlabel("x (km)")
        ax.set_xlim(-1, MAP_SIZE_KM + 1)
        ax.set_ylim(-1, MAP_SIZE_KM + 1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("y (km)")

    handles = [
        plt.Line2D([], [], marker="*", ls="", color="gray", markersize=14, label="Ambulance"),
        plt.Line2D([], [], marker="X", ls="", color="gray", markersize=10, label="Appel P1 (vital)"),
        plt.Line2D([], [], marker="s", ls="", color="gray", markersize=9, label="Appel P2"),
        plt.Line2D([], [], marker="o", ls="", color="gray", markersize=9, label="Appel P3"),
        plt.Line2D([], [], ls="-", color="gray", label="1re mission"),
        plt.Line2D([], [], ls="--", color="gray", label="2e mission"),
    ]
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.16, wspace=0.08)
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Carte enregistree : {path}")


# --------------------------------------------------------------------------
# 7. Experience statistique : 100 scenarios aleatoires
# --------------------------------------------------------------------------
def run_experiment(n_seeds: int = 100, path="experience_100_graines.png") -> None:
    """Repete la comparaison sur n_seeds scenarios pour verifier que le gain
    n'est pas du au hasard d'un seul tirage."""
    names = ["Glouton (ordre d'arrivee)", "Glouton (par priorite)", "Optimal (hongrois)"]
    keys = ["Temps moyen urgences vitales P1 (min)",
            "Temps de reponse moyen (min)",
            "Temps de reponse maximum (min)",
            "Cout pondere par priorite"]
    res = {n: {k: [] for k in keys} for n in names}

    for seed in range(n_seeds):
        amb, calls = generate_data(seed)
        travel = travel_time_matrix(amb, calls)
        runs = [greedy_dispatch(amb, calls, travel),
                greedy_dispatch(amb, calls, travel, by_priority=True),
                optimal_dispatch(amb, calls, travel)]
        for n, r in zip(names, runs):
            m = metrics(r)
            for k in keys:
                res[n][k].append(m[k])

    print(f"\n=== Experience sur {n_seeds} scenarios (moyennes) ===")
    print(f"{'Indicateur':<42}" + "".join(f"{n:>27}" for n in names))
    for k in keys:
        print(f"{k:<42}" + "".join(f"{np.nanmean(res[n][k]):>27.1f}" for n in names))

    cost = {n: np.array(res[n]["Cout pondere par priorite"]) for n in names}
    p1 = {n: np.array(res[n]["Temps moyen urgences vitales P1 (min)"]) for n in names}
    opt, gp, ga = names[2], names[1], names[0]
    print("\nOptimal vs glouton par priorite (baseline equitable) :")
    print(f"  cout pondere : optimal meilleur ou egal dans {np.mean(cost[opt] <= cost[gp] + 1e-9) * 100:.0f} % des scenarios, "
          f"gain moyen {np.mean((cost[gp] - cost[opt]) / cost[gp]) * 100:.1f} %")
    print("Optimal vs glouton ordre d'arrivee :")
    print(f"  cout pondere : gain moyen {np.mean((cost[ga] - cost[opt]) / cost[ga]) * 100:.1f} %")
    print(f"  temps P1     : gain moyen {np.nanmean((p1[ga] - p1[opt]) / p1[ga]) * 100:.1f} %")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, title in [(axes[0], keys[0], "Temps moyen des urgences vitales (min)"),
                           (axes[1], keys[3], "Cout pondere par priorite")]:
        data = [np.array(res[n][key])[~np.isnan(res[n][key])] for n in names]
        ax.boxplot(data, tick_labels=["Glouton\narrivee", "Glouton\npriorite", "Optimal"])
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{n_seeds} scenarios aleatoires (plus bas = mieux)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Graphique enregistre : {path}")


# --------------------------------------------------------------------------
def main() -> None:
    ambulances, calls = generate_data()
    travel = travel_time_matrix(ambulances, calls)

    methods = {
        "Glouton (ordre d'arrivee)": greedy_dispatch(ambulances, calls, travel),
        "Glouton (par priorite)": greedy_dispatch(ambulances, calls, travel, by_priority=True),
        "Optimal (hongrois + priorites)": optimal_dispatch(ambulances, calls, travel),
    }
    for name, assignments in methods.items():
        print_report(name, assignments)

    all_m = {n: metrics(a) for n, a in methods.items()}
    names = list(methods)
    print(f"\n=== Comparaison (scenario unique, graine {SEED}) ===")
    print(f"{'Indicateur':<42}" + "".join(f"{n[:24]:>26}" for n in names))
    for key in all_m[names[0]]:
        print(f"{key:<42}" + "".join(f"{all_m[n][key]:>26.1f}" for n in names))

    plot(ambulances, calls, methods)
    run_experiment()


if __name__ == "__main__":
    main()