"""Automated tests for prediction, feature engineering, validation, and analytics."""

import unittest

import pandas as pd

from src.analytics import (
    CLEANED_DATA_PATH,
    calculate_kpis,
    filter_customer_data,
    load_customer_data,
)
from src.prediction import (
    DEFAULT_MODEL_PATH,
    get_example_batch_template,
    load_model_artifact,
    predict_batch,
    predict_single,
)


class TestChurnPredictionAndAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = load_model_artifact(DEFAULT_MODEL_PATH)
        cls.df = load_customer_data(CLEANED_DATA_PATH)

    def test_model_artifact_contents(self):
        self.assertEqual(self.artifact["model_name"], "Logistic Regression")
        self.assertAlmostEqual(self.artifact["threshold"], 0.610658341877814, places=6)
        self.assertEqual(len(self.artifact["feature_columns"]), 23)

    def test_single_prediction_and_threshold(self):
        template = get_example_batch_template().drop(columns=["customerID"]).iloc[0].to_dict()
        res = predict_single(template, self.artifact)
        self.assertGreaterEqual(res["churn_probability"], 0.0)
        self.assertLessEqual(res["churn_probability"], 1.0)
        expected_label = 1 if res["churn_probability"] >= self.artifact["threshold"] else 0
        self.assertEqual(res["predicted_churn"], expected_label)
        self.assertEqual(
            list(res["prepared_features"].columns),
            self.artifact["feature_columns"],
        )

    def test_batch_prediction_preserves_id_and_excludes_target(self):
        template = get_example_batch_template()
        template["Churn"] = [0, 1, 0]
        scored = predict_batch(template, self.artifact)
        self.assertIn("customerID", scored.columns)
        self.assertNotIn("Churn", scored.columns)
        self.assertIn("Churn Probability", scored.columns)
        self.assertIn("Predicted Churn", scored.columns)
        self.assertIn("Risk Level", scored.columns)
        self.assertEqual(len(scored), 3)

    def test_missing_or_invalid_inputs_raise_value_error(self):
        bad_df = get_example_batch_template().drop(columns=["Contract"])
        with self.assertRaises(ValueError):
            predict_batch(bad_df, self.artifact)

        empty_df = pd.DataFrame()
        with self.assertRaises(ValueError):
            predict_batch(empty_df, self.artifact)

        bad_tenure = get_example_batch_template()
        bad_tenure.loc[0, "tenure"] = -5
        with self.assertRaises(ValueError):
            predict_batch(bad_tenure, self.artifact)

    def test_kpis_and_filters(self):
        kpis = calculate_kpis(self.df)
        self.assertEqual(kpis["total_customers"], 7043)
        self.assertEqual(kpis["churned_customers"], 1869)
        self.assertEqual(kpis["retained_customers"], 5174)

        filtered = filter_customer_data(self.df, contracts=["Two year"])
        self.assertTrue((filtered["Contract"] == "Two year").all())
        self.assertGreater(len(filtered), 0)


if __name__ == "__main__":
    unittest.main()
