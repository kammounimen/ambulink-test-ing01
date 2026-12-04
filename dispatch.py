"""
AmbuLink - Test PFE ING-01 : mini moteur de dispatch d'ambulances.

Probleme : 5 ambulances, 10 appels d'urgence (coordonnees fictives).
On compare deux methodes d'affectation :
  1. Baseline gloutonne : chaque appel prend l'ambulance qui arrive le plus vite.
  2. Affectation optimale globale (algorithme hongrois) avec priorites.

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
def greedy_dispatch(ambulances, calls, travel) -> list[Assignment]:
    """Les appels sont traites dans l'ordre d'arrivee.

    Pour chaque appel, on choisit l'ambulance qui arrive le plus tot
    (en tenant compte de sa disponibilite). Aucune vision d'ensemble :
    un choix local peut penaliser les appels suivants.
    """
    free_at = {a.id: 0.0 for a in ambulances}  # minute ou chaque ambulance se libere
    result = []
    for i, call in enumerate(calls):
        best = min(
            range(len(ambulances)),
            key=lambda j: free_at[ambulances[j].id] + travel[i, j],
        )
        amb = ambulances[best]
        wait = free_at[amb.id]
        result.append(Assignment(call, amb, wait, travel[i, best]))
        free_at[amb.id] += MISSION_MIN
    return result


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
    return sorted(result, key=lambda a: a.call.id.zfill(3))


# --------------------------------------------------------------------------
# 5. Evaluation
# --------------------------------------------------------------------------
def metrics(assignments: list[Assignment]) -> dict:
    resp = np.array([a.response_min for a in assignments])
    weights = np.array([PRIORITY_WEIGHT[a.call.priority] for a in assignments])
    vital = [a.response_min for a in assignments if a.call.priority == 1]
    return {
        "Temps de reponse moyen (min)": resp.mean(),
        "Temps moyen urgences vitales P1 (min)": float(np.mean(vital)),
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
def plot(ambulances, calls, greedy, optimal, path="carte.png") -> None:
    colors = plt.cm.tab10(np.arange(len(ambulances)))
    amb_color = {a.id: colors[i] for i, a in enumerate(ambulances)}
    marker = {1: "X", 2: "s", 3: "o"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True, sharey=True)
    for ax, title, assignments in [
        (axes[0], "Glouton (baseline)", greedy),
        (axes[1], "Affectation optimale (hongrois + priorites)", optimal),
    ]:
        total = sum(a.response_min for a in assignments) / len(assignments)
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
        ax.set_title(f"{title}\nreponse moyenne : {total:.1f} min")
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
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    print(f"\nCarte enregistree : {path}")


# --------------------------------------------------------------------------
def main() -> None:
    ambulances, calls = generate_data()
    travel = travel_time_matrix(ambulances, calls)

    greedy = greedy_dispatch(ambulances, calls, travel)
    optimal = optimal_dispatch(ambulances, calls, travel)

    print_report("Glouton (baseline)", greedy)
    print_report("Optimal (hongrois + priorites)", optimal)

    m_g, m_o = metrics(greedy), metrics(optimal)
    print("\n=== Comparaison ===")
    print(f"{'Indicateur':<42}{'Glouton':>10}{'Optimal':>10}{'Gain':>9}")
    for key in m_g:
        g, o = m_g[key], m_o[key]
        gain = f"{(g - o) / g * 100:+.0f} %" if g else "-"
        print(f"{key:<42}{g:>10.1f}{o:>10.1f}{gain:>9}")

    plot(ambulances, calls, greedy, optimal)


if __name__ == "__main__":
    main()