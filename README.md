# Test PFE AmbuLink – ING-01 : Moteur intelligent de dispatch et de routage

Mini-prototype d'affectation de **10 appels d'urgence** à **5 ambulances** (coordonnées fictives, graine aléatoire fixe).
Deux méthodes sont comparées : une baseline gloutonne et une affectation optimale globale.

## Lancer le code

```bash
pip install -r requirements.txt
python dispatch.py
```

Le script affiche les affectations, un tableau comparatif et génère `carte.png`.

## Résultats (graine 42)

| Indicateur | Glouton | Optimal | Gain |
|---|---|---|---|
| Temps de réponse moyen (min) | 23,8 | 22,3 | +6 % |
| **Temps moyen des urgences vitales P1 (min)** | **36,9** | **6,9** | **+81 %** |
| Temps de réponse maximum (min) | 45,2 | 48,3 | −7 % |
| Coût pondéré par priorité | 489,0 | 345,1 | +29 % |

![Carte des affectations](carte.png)

## Ma logique

1. **Modèle** : 10 appels arrivent en même temps pour 5 ambulances, donc chaque ambulance fait 2 missions successives (30 min chacune). La 2e mission subit une attente de 30 min.
2. **Critère** : temps de réponse = attente + trajet (distance en ligne droite, 50 km/h), pondéré par la priorité (P1 vital ×3, P2 ×2, P3 ×1).
3. **Baseline** : le glouton traite les appels dans l'ordre d'arrivée et choisit l'ambulance la plus rapide. Il ignore la gravité : ici deux urgences vitales attendent plus de 30 min.
4. **Méthode retenue** : chaque ambulance est dupliquée en 2 « créneaux » ; l'algorithme hongrois (`scipy.optimize.linear_sum_assignment`) minimise globalement le coût pondéré. Les urgences vitales passent naturellement en premier et la charge est équilibrée (2 missions par ambulance).
5. **Résultat** : urgences vitales servies 81 % plus vite. Le gain moyen est modeste (6 %), car on ne peut pas réduire l'attente totale, seulement la répartir.
6. **Compromis assumé** : le temps maximum augmente (48,3 contre 45,2 min), car l'optimiseur sacrifie un appel léger (P3) pour sauver les urgences vitales. C'est un choix de pondération, réglable.

## Limites

- Distance en ligne droite, vitesse constante, pas de trafic ni de vrais routes.
- Durée de mission identique pour tous, appels simultanés (pas de flux temps réel).
- Pas de prise en compte de la couverture de la flotte ni de la fatigue des équipes (seulement l'équilibre du nombre de missions).
- Poids de priorité choisis à la main, sans validation médicale.
- Un seul scénario aléatoire : il faudrait répéter sur de nombreuses graines pour conclure statistiquement.

## Améliorations possibles

- Remplacer les distances par de vrais temps de trajet avec **OpenStreetMap + OSRM**.
- Ajouter un modèle de **prédiction d'ETA** (trafic, heure, météo).
- Passer à un modèle **temps réel** avec OR-Tools (VRP avec fenêtres de temps) et un terme de **couverture** (ne pas vider une zone).
- Apprendre les préférences de dispatch sur des **missions réelles** (PyTorch) et les comparer à l'optimisation sur un simulateur de rejeu.
- Exposer le moteur via une **API FastAPI** qui explique chaque décision.