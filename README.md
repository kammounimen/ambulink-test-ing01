# Test PFE AmbuLink – ING-01 : Dispatch intelligent d'ambulances

## Résumé de ma logique (10 lignes)

1. **Problème** : affecter 10 appels à 5 ambulances (coordonnées fictives, carte 20×20 km). Chaque ambulance fait donc 2 missions successives.
2. **Critère** : temps de réponse = attente + trajet, pondéré par la gravité (P1 vital ×3, P2 ×2, P3 ×1).
3. **Méthode 1 (baseline)** : glouton, l'ambulance la plus rapide pour chaque appel, dans l'ordre d'arrivée.
4. **Méthode 2 (baseline équitable)** : même glouton, mais les urgences vitales sont traitées en premier.
5. **Méthode 3 (retenue)** : affectation globale optimale (algorithme hongrois), chaque ambulance étant dupliquée en 2 créneaux.
6. **Résultat (100 scénarios)** : le gros gain vient de la prise en compte de la gravité (urgences vitales servies **66 % plus vite** que le glouton simple).
7. **Apport réel de l'optimisation** : par rapport au glouton par priorité, elle réduit le coût pondéré de **5 %** en moyenne (jamais pire), et le temps de réponse moyen de 24 à 22,7 min.
8. **Limites** : distance en ligne droite, vitesse constante, appels simultanés, missions de 30 min fixes, poids de priorité choisis à la main.
9. **Autres limites** : pas de couverture de zone, pas de fatigue des équipes, données fictives.
10. **Améliorations** : vrais trajets (OSRM), prédiction d'ETA, temps réel avec OR-Tools, couverture de flotte, apprentissage sur missions réelles, API explicable.

---

## Lancer le code

```bash
pip install -r requirements.txt
python dispatch.py
```

Le script affiche les affectations, les comparaisons, et génère `carte.png` et `experience_100_graines.png`.

## Résultats détaillés

### Un scénario (graine 42)

| Indicateur | Glouton (arrivée) | Glouton (priorité) | Optimal |
|---|---|---|---|
| Urgences vitales P1 (min) | 36,9 | 6,9 | 6,9 |
| Temps de réponse moyen (min) | 23,8 | 24,4 | 22,3 |
| Temps de réponse maximum (min) | 45,2 | 46,9 | 48,3 |
| Coût pondéré | 489,0 | 377,0 | 345,1 |

![Carte des affectations](carte.png)

*Étoiles = ambulances, autres formes = appels (X = urgence vitale). Trait plein = 1re mission, pointillé = 2e mission.*

### 100 scénarios aléatoires (moyennes)

| Indicateur | Glouton (arrivée) | Glouton (priorité) | Optimal |
|---|---|---|---|
| Urgences vitales P1 (min) | 24,8 | 7,0 | 6,9 |
| Temps de réponse moyen (min) | 24,0 | 23,9 | 22,7 |
| Temps de réponse maximum (min) | 46,0 | 46,5 | 45,0 |
| Coût pondéré | 481,0 | 378,2 | 357,8 |

- Optimal vs glouton par priorité : coût pondéré meilleur ou égal dans **100 %** des scénarios, gain moyen **5,2 %**.
- Optimal vs glouton d'arrivée : coût pondéré **−25,3 %**, temps des urgences vitales **−66,3 %**.

![Expérience sur 100 scénarios](experience_100_graines.png)

## Ce que je retiens

- **La priorité fait l'essentiel du gain** : un simple tri par gravité règle presque tout pour les urgences vitales (7,0 min contre 6,9 min avec l'optimisation).
- **L'optimisation globale apporte un gain plus modeste mais constant** (~5 %) : elle évite les mauvais choix locaux du glouton.
- Les mesures sont liées à mon modèle (30 min de mission, appels simultanés) : le gain exact dépend de ces hypothèses.

## Choix de conception

- `SEED` fixe, donc résultats reproductibles.
- Temps de trajet = distance euclidienne ÷ 50 km/h, à remplacer par OSRM.
- Matrice 10×10 (appels × créneaux) résolue par `scipy.optimize.linear_sum_assignment`, en O(n³).
- Fichier unique `dispatch.py`, fonctions courtes et commentées.