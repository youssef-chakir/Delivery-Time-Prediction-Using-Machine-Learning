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