# Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import unittest



# Load the dataset
df = pd.read_csv('DataSet.csv')

# Drop Order_ID as it's not a feature
df = df.drop('Order_ID', axis=1)

# 2.1
# 2 Prétraitement

# 2.1 missied values


# Split features and target
X = df.drop('Delivery_Time_min', axis=1)
y = df['Delivery_Time_min']

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Separate numerical and categorical columns
numerical_cols = ['Distance_km', 'Courier_Experience_yrs', 'Preparation_Time_min', 'Delivery_Time_min']
categorical_cols = ['Weather', 'Traffic_Level', 'Time_of_Day', 'Vehicle_Type']


# Define preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), [col for col in numerical_cols if col != 'Delivery_Time_min']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# Apply preprocessing
X_train_preprocessed = preprocessor.fit_transform(X_train)
X_test_preprocessed = preprocessor.transform(X_test)




# 3. Sélection de features (SelectKBest with f_regression)

selector = SelectKBest(score_func=f_regression, k='all')  # Use 'all' first to see scores, then select k
selector.fit(X_train_preprocessed, y_train)

# Get scores
feature_scores = pd.DataFrame({'Feature': preprocessor.get_feature_names_out(), 'Score': selector.scores_})
print(feature_scores.sort_values('Score', ascending=False))

# Select top k features, e.g., k=5 (adjust based on scores)
k = 5
selector = SelectKBest(score_func=f_regression, k=k)
X_train_selected = selector.fit_transform(X_train_preprocessed, y_train)
X_test_selected = selector.transform(X_test_preprocessed)



# 4. Modélisation avec GridSearchCV

# Define models and param grids
models = {
    'RandomForestRegressor': {
        'model': RandomForestRegressor(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }
    },
    'SVR': {
        'model': SVR(),
        'params': {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'epsilon': [0.1, 0.2, 0.5]
        }
    }
}

best_model = None
best_mae = float('inf')
results = {}

for name, config in models.items():
    grid_search = GridSearchCV(
        estimator=config['model'],
        param_grid=config['params'],
        cv=5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )
    grid_search.fit(X_train_selected, y_train)
    
    y_pred = grid_search.best_estimator_.predict(X_test_selected)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'best_params': grid_search.best_params_,
        'mae': mae,
        'r2': r2
    }
    
    if mae < best_mae:
        best_mae = mae
        best_model = grid_search.best_estimator_

print("Résultats:")
for name, res in results.items():
    print(f"{name}: MAE={res['mae']}, R²={res['r2']}, Params={res['best_params']}")

print(f"Modèle final sélectionné: {type(best_model).__name__} avec MAE={best_mae}")

# Justifier le choix: Le modèle avec le MAE le plus bas est choisi car il minimise l'erreur absolue moyenne, ce qui est critique pour les prédictions de temps.


# 5. Bonus: Pipeline sklearn

# Define full pipeline
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', SelectKBest(score_func=f_regression, k=5)),
    ('model', best_model)  # Use the best model from above
])

# Fit pipeline
full_pipeline.fit(X_train, y_train)

# Predict and evaluate
y_pred_pipe = full_pipeline.predict(X_test)
mae_pipe = mean_absolute_error(y_test, y_pred_pipe)
r2_pipe = r2_score(y_test, y_pred_pipe)

print(f"Pipeline MAE: {mae_pipe}, R²: {r2_pipe}")

# Save pipeline
joblib.dump(full_pipeline, 'delivery_time_pipeline.pkl')


# 6. Tests Automatisés

class TestDeliveryPrediction(unittest.TestCase):
    
    def setUp(self):
        self.df = pd.read_csv('DataSet.csv')
        self.df = self.df.drop('Order_ID', axis=1)
        self.X = self.df.drop('Delivery_Time_min', axis=1)
        self.y = self.df['Delivery_Time_min']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        self.pipeline = joblib.load('delivery_time_pipeline.pkl')
    
    def test_data_format_and_dimensions(self):
        # Vérification du format et des dimensions des données
        self.assertIsInstance(self.df, pd.DataFrame)
        self.assertGreater(len(self.df.columns), 1)
        self.assertEqual(self.X.shape[1] + 1, self.df.shape[1])  # Features + target
    
    def test_mae_threshold(self):
        # Vérification que la MAE maximale ne dépasse pas un seuil défini (e.g., 10)
        y_pred = self.pipeline.predict(self.X_test)
        mae = mean_absolute_error(self.y_test, y_pred)
        self.assertLess(mae, 10, f"MAE {mae} exceeds threshold 10")

# Run tests
if __name__ == '__main__':
    unittest.main()