

# 3-Rapport synthétique

## Démarche
1. **EDA**: Analyse des corrélations via heatmap, distributions via countplots et histplots, relations via boxplots. Identification des features clés comme Distance_km et Traffic_Level.
2. **Prétraitement**: Scaling des numériques, encoding des catégorielles.
3. **Feature Selection**: SelectKBest avec f_regression pour sélectionner les top features.
4. **Modélisation**: GridSearchCV sur RandomForest et SVR, évaluation avec MAE et R². Choix du meilleur modèle basé sur MAE.
5. **Pipeline**: Intégration dans un pipeline pour automatisation.
6. **Tests**: Unit tests pour data format et MAE threshold.
7. **CI**: GitHub Actions pour tests auto.

## Résultats
- Meilleur modèle: [e.g., RandomForest] avec MAE=[value], R²=[value].
- Le modèle prédit le temps de livraison avec une erreur moyenne absolue acceptable, permettant d'anticiper retards.