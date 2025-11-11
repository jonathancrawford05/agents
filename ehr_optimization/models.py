"""
Multi-label classification models for impairment prediction.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
import pickle
import warnings

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    warnings.warn("XGBoost not installed. Install with: pip install xgboost")

from .schema import NoteFeatures, ImpairmentLabels
from .feature_engineering import FeatureEngineer


class ImpairmentPredictor:
    """
    Multi-label classifier for predicting 14 impairment categories from note features.
    """

    def __init__(self, classifier_type: str = "xgboost", **kwargs):
        """
        Initialize predictor.

        Args:
            classifier_type: Type of classifier ("xgboost", "random_forest", "logistic", "gradient_boosting")
            **kwargs: Parameters to pass to underlying classifier
        """
        self.classifier_type = classifier_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
        self.kwargs = kwargs

        # Initialize base classifier
        self._init_classifier()

    def _init_classifier(self):
        """Initialize the underlying classifier."""
        if self.classifier_type == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("XGBoost not installed. Use 'random_forest' or install xgboost")
            base_clf = xgb.XGBClassifier(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', 6),
                learning_rate=self.kwargs.get('learning_rate', 0.1),
                objective='binary:logistic',
                random_state=self.kwargs.get('random_seed', 42)
            )
            self.model = MultiOutputClassifier(base_clf)

        elif self.classifier_type == "random_forest":
            base_clf = RandomForestClassifier(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', 6),
                random_state=self.kwargs.get('random_seed', 42),
                n_jobs=-1
            )
            self.model = MultiOutputClassifier(base_clf)

        elif self.classifier_type == "gradient_boosting":
            base_clf = GradientBoostingClassifier(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', 6),
                learning_rate=self.kwargs.get('learning_rate', 0.1),
                random_state=self.kwargs.get('random_seed', 42)
            )
            self.model = MultiOutputClassifier(base_clf)

        elif self.classifier_type == "logistic":
            base_clf = LogisticRegression(
                max_iter=1000,
                random_state=self.kwargs.get('random_seed', 42),
                n_jobs=-1
            )
            self.model = MultiOutputClassifier(base_clf)

        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    def _prepare_features(self, features_list: List[NoteFeatures]) -> np.ndarray:
        """Convert NoteFeatures to numpy array."""
        feature_dicts = [f.to_dict() for f in features_list]

        if self.feature_names is None:
            # First time: establish feature order
            self.feature_names = sorted(feature_dicts[0].keys())

        # Convert to numeric array
        X = []
        for feat_dict in feature_dicts:
            # Handle categorical features
            section = feat_dict['section']
            specialist = feat_dict['specialist_type']

            # One-hot encode section (simple hash for now)
            section_hash = hash(section) % 100

            # One-hot encode specialist
            specialist_hash = hash(specialist) % 50

            # Numeric features
            row = [
                feat_dict['length'],
                feat_dict['cardiovascular_terms'],
                feat_dict['diabetes_terms'],
                feat_dict['cancer_terms'],
                feat_dict['respiratory_terms'],
                feat_dict['neurological_terms'],
                feat_dict['psychiatric_terms'],
                feat_dict['medication_mentions'],
                feat_dict['procedure_mentions'],
                feat_dict['is_recent'],
                feat_dict['is_referral'],
                feat_dict['is_discharge'],
                feat_dict['is_consultation'],
                feat_dict['medical_term_density'],
                section_hash,
                specialist_hash
            ]
            X.append(row)

        return np.array(X)

    def _prepare_labels(self, labels_list: List[ImpairmentLabels]) -> np.ndarray:
        """Convert ImpairmentLabels to numpy array."""
        return np.array([labels.to_array() for labels in labels_list])

    def train(self, features: List[NoteFeatures], labels: List[ImpairmentLabels],
              validation_split: float = 0.2) -> Dict:
        """
        Train the multi-label classifier.

        Args:
            features: List of NoteFeatures for training
            labels: List of corresponding ImpairmentLabels
            validation_split: Fraction of data to use for validation

        Returns:
            Dictionary with training metrics
        """
        if len(features) != len(labels):
            raise ValueError("Features and labels must have same length")

        # Prepare data
        X = self._prepare_features(features)
        y = self._prepare_labels(labels)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=validation_split,
            random_state=self.kwargs.get('random_seed', 42)
        )

        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate
        train_score = self.model.score(X_train, y_train)
        val_score = self.model.score(X_val, y_val)

        # Per-category metrics
        y_pred_val = self.model.predict(X_val)
        category_metrics = self._calculate_category_metrics(y_val, y_pred_val)

        return {
            'train_score': train_score,
            'val_score': val_score,
            'num_samples': len(features),
            'num_train': len(X_train),
            'num_val': len(X_val),
            'category_metrics': category_metrics
        }

    def predict(self, features: List[NoteFeatures]) -> List[ImpairmentLabels]:
        """
        Predict impairment labels for new notes.

        Args:
            features: List of NoteFeatures to predict

        Returns:
            List of predicted ImpairmentLabels
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = self._prepare_features(features)
        X_scaled = self.scaler.transform(X)

        y_pred = self.model.predict(X_scaled)

        # Convert to ImpairmentLabels
        predictions = []
        for i, feat in enumerate(features):
            labels = ImpairmentLabels.from_array(feat.note_id, y_pred[i].tolist())
            predictions.append(labels)

        return predictions

    def predict_proba(self, features: List[NoteFeatures]) -> Tuple[List[ImpairmentLabels], np.ndarray]:
        """
        Predict impairment probabilities for new notes.

        Args:
            features: List of NoteFeatures to predict

        Returns:
            Tuple of (predicted labels, probability matrix)
            Probability matrix shape: (n_samples, 14) with values in [0, 1]
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = self._prepare_features(features)
        X_scaled = self.scaler.transform(X)

        # Get probabilities for each output
        # MultiOutputClassifier returns list of probabilities per output
        probas = []
        for estimator in self.model.estimators_:
            # Get probability of positive class
            proba = estimator.predict_proba(X_scaled)[:, 1]
            probas.append(proba)

        # Stack into matrix: (n_samples, 14)
        proba_matrix = np.column_stack(probas)

        # Create ImpairmentLabels with probabilities
        predictions = []
        for i, feat in enumerate(features):
            # Binary prediction (threshold at 0.5)
            binary_pred = (proba_matrix[i] > 0.5).astype(int)
            labels = ImpairmentLabels.from_array(feat.note_id, binary_pred.tolist())

            # Add confidence scores
            from schema import ImpairmentCategory
            categories = list(ImpairmentCategory)
            for j, category in enumerate(categories):
                labels.confidence[category] = float(proba_matrix[i, j])

            predictions.append(labels)

        return predictions, proba_matrix

    def _calculate_category_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate precision, recall, F1 for each category."""
        from schema import ImpairmentCategory

        categories = [cat.value for cat in ImpairmentCategory]
        metrics = {}

        for i, category in enumerate(categories):
            y_true_cat = y_true[:, i]
            y_pred_cat = y_pred[:, i]

            tp = np.sum((y_true_cat == 1) & (y_pred_cat == 1))
            fp = np.sum((y_true_cat == 0) & (y_pred_cat == 1))
            fn = np.sum((y_true_cat == 1) & (y_pred_cat == 0))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            metrics[category] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': int(np.sum(y_true_cat))
            }

        return metrics

    def save(self, filepath: str):
        """Save trained model to disk."""
        if not self.is_trained:
            raise RuntimeError("Cannot save untrained model")

        model_data = {
            'classifier_type': self.classifier_type,
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'kwargs': self.kwargs
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    @classmethod
    def load(cls, filepath: str) -> 'ImpairmentPredictor':
        """Load trained model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        predictor = cls(
            classifier_type=model_data['classifier_type'],
            **model_data['kwargs']
        )
        predictor.model = model_data['model']
        predictor.scaler = model_data['scaler']
        predictor.feature_names = model_data['feature_names']
        predictor.is_trained = True

        return predictor


# Utility functions

def create_ensemble_predictor(features: List[NoteFeatures],
                               labels: List[ImpairmentLabels]) -> ImpairmentPredictor:
    """
    Create an ensemble of multiple classifiers and select best performing.

    Args:
        features: Training features
        labels: Training labels

    Returns:
        Best performing ImpairmentPredictor
    """
    classifiers = ['random_forest', 'gradient_boosting']
    if HAS_XGBOOST:
        classifiers.insert(0, 'xgboost')

    best_predictor = None
    best_score = -1

    for clf_type in classifiers:
        predictor = ImpairmentPredictor(classifier_type=clf_type)
        metrics = predictor.train(features, labels)

        if metrics['val_score'] > best_score:
            best_score = metrics['val_score']
            best_predictor = predictor

    return best_predictor


# Example usage
if __name__ == "__main__":
    from schema import Note, EHRSection

    # Create example data
    example_notes = [
        Note("n1", "app1", EHRSection.DISCHARGE_SUMMARY,
             "Patient with MI, started on aspirin and metoprolol", 100,
             specialist_type="Cardiologist"),
        Note("n2", "app1", EHRSection.MEDICATIONS,
             "Metformin 500mg for diabetes type 2", 50),
        Note("n3", "app1", EHRSection.PAST_MEDICAL_HISTORY,
             "History of hypertension and COPD", 80),
    ]

    # Extract features
    engineer = FeatureEngineer()
    features = engineer.extract_batch(example_notes)

    # Create example labels
    labels = [
        ImpairmentLabels("n1", cardiovascular=True),
        ImpairmentLabels("n2", diabetes=True, endocrine=True),
        ImpairmentLabels("n3", cardiovascular=True, respiratory=True),
    ]

    # Train model (need more data in practice)
    print("=== Training Impairment Predictor ===")
    predictor = ImpairmentPredictor(classifier_type="random_forest")

    # Duplicate data for demo (normally would have real training set)
    train_features = features * 50
    train_labels = labels * 50

    metrics = predictor.train(train_features, train_labels)
    print(f"Validation score: {metrics['val_score']:.3f}")
    print(f"Training samples: {metrics['num_train']}")

    # Predict on new note
    new_features = features[:1]
    predictions, probas = predictor.predict_proba(new_features)

    print(f"\n=== Prediction for {new_features[0].note_id} ===")
    pred = predictions[0]
    print(f"Cardiovascular: {pred.cardiovascular} (conf: {pred.confidence.get('cardiovascular', 0):.2f})")
    print(f"Diabetes: {pred.diabetes} (conf: {pred.confidence.get('diabetes', 0):.2f})")
