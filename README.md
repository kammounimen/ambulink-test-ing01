# Test PFE AmbuLink – ING-01 : Dispatch intelligent d'ambulances

## Résumé de ma logique (10 lignes)

1. **Problème** : affecter 10 appels à 5 ambulances sur une carte de 20 × 20 km, avec des coordonnées fictives. Chaque ambulance peut réaliser 2 missions successives.
2. **Critère** : minimiser le temps de réponse (attente + trajet), en tenant compte de la gravité : P1 vital ×3, P2 ×2, P3 ×1.
3. **Méthode 1 (baseline)** : stratégie gloutonne ; pour chaque appel, choisir l'ambulance la plus rapide, dans l'ordre d'arrivée.
4. **Méthode 2 (baseline avec priorité)** : même stratégie gloutonne, mais en traitant d'abord les urgences les plus graves.
5. **Méthode 3 (solution retenue)** : optimisation globale avec l'algorithme hongrois. Les 5 ambulances sont représentées par 10 créneaux de mission (2 par ambulance).
6. **Pourquoi cette méthode ?** : contrairement aux méthodes gloutonnes, elle compare les différentes possibilités d'affectation et cherche la combinaison qui minimise le coût total pondéré.
7. **Résultat (100 scénarios)** : la prise en compte de la gravité permet de servir les urgences vitales 66,3 % plus rapidement que le glouton simple.
8. **Apport de l'optimisation** : par rapport au glouton par priorité, la méthode hongroise réduit le coût pondéré de 5,2 % en moyenne et le temps de réponse moyen passe de 23,9 à 22,7 minutes.
9. **Limites** : distance en ligne droite, vitesse constante, appels considérés simultanés, missions de 30 minutes fixes, poids de priorité définis manuellement et absence de prise en compte de la couverture géographique ou de la fatigue des équipes.
10. **Améliorations possibles** : vrais trajets avec OSRM, prédiction des ETA, dispatch en temps réel avec OR-Tools, optimisation de la couverture de la flotte et apprentissage à partir de missions réelles.

---

## Pourquoi comparer trois méthodes ?

L'objectif est de mesurer progressivement l'apport de chaque amélioration :

- **Méthode 1 → Méthode 2** : mesurer l'impact de la prise en compte de la gravité des urgences.
- **Méthode 2 → Méthode 3** : mesurer l'intérêt de l'optimisation globale par rapport à une stratégie gloutonne.
- **Méthode 1 → Méthode 3** : mesurer l'amélioration totale du dispatching.

La méthode 3 est retenue comme solution finale car elle obtient le meilleur coût pondéré moyen sur les 100 scénarios testés.

---

## Lancer le code

```bash
pip install -r requirements.txt
python dispatch.py
```

Le script affiche les affectations, les comparaisons entre les trois méthodes et génère deux fichiers :
- `carte.png` : visualisation des affectations des ambulances aux appels.
- `experience_100_graines.png` : comparaison des performances sur 100 scénarios.

---

## Résultats détaillés

### Un scénario (graine 42)

| Indicateur | Glouton (arrivée) | Glouton (priorité) | Optimal |
|---|---:|---:|---:|
| Urgences vitales P1 (min) | 36,9 | 6,9 | 6,9 |
| Temps de réponse moyen (min) | 23,8 | 24,4 | 22,3 |
| Temps de réponse maximum (min) | 45,2 | 46,9 | 48,3 |
| Coût pondéré | 489,0 | 377,0 | 345,1 |

![Carte des affectations](carte.png)

*Étoiles = ambulances, autres formes = appels (X = urgence vitale). Trait plein = première mission, pointillé = deuxième mission.*

### 100 scénarios aléatoires (moyennes)

| Indicateur | Glouton (arrivée) | Glouton (priorité) | Optimal |
|---|---:|---:|---:|
| Urgences vitales P1 (min) | 24,8 | 7,0 | 6,9 |
| Temps de réponse moyen (min) | 24,0 | 23,9 | 22,7 |
| Temps de réponse maximum (min) | 46,0 | 46,5 | 45,0 |
| Coût pondéré | 481,0 | 378,2 | 357,8 |

**Comparaison des performances :**

- Optimal vs glouton par priorité : coût pondéré meilleur ou égal dans **100 %** des scénarios, avec un gain moyen de **5,2 %**.
- Optimal vs glouton d'arrivée : coût pondéré réduit de **25,3 %** et temps des urgences vitales réduit de **66,3 %**.

![Expérience sur 100 scénarios](experience_100_graines.png)

---

## Ce que je retiens

- **La priorité fait l'essentiel du gain** : traiter les urgences vitales en premier réduit leur temps de réponse de 24,8 à 7 minutes.
- **L'optimisation globale apporte un gain supplémentaire** : L'algorithme hongrois améliore l'affectation globale en réduisant le coût pondéré de 5,2 % en moyenne par rapport au glouton par priorité, même si certains appels peuvent avoir un temps de réponse individuel plus élevé.
- Les performances dépendent des hypothèses du modèle : missions de 30 minutes, appels simultanés et vitesse constante. Les résultats devront être réévalués avec des données réelles et des conditions de circulation.

---

## Choix de conception

- `SEED` fixe pour garantir la reproductibilité des expériences.
- Temps de trajet estimé par distance euclidienne / 50 km/h, à remplacer par des trajets routiers réels via OSRM.
- Matrice de coûts 10 × 10 (10 appels × 10 créneaux), résolue par `scipy.optimize.linear_sum_assignment`, avec une complexité en O(n³).
- Chaque ambulance possède deux créneaux successifs pour représenter ses deux missions.
- Fichier unique `dispatch.py`, organisé en fonctions courtes et commentées.
