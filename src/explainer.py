try:
    import shap
except ImportError:
    shap = None
import joblib
import pandas as pd
import numpy as np
import os
import logging
from typing import Tuple, List, Dict, Any

logger = logging.getLogger(__name__)

class ModelExplainer:
    """
    Handles SHAP explainability for global feature importance and local predictions.
    """
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.model = self._load_model()
        self.feature_names = self._load_feature_names()
        
        if shap is None:
            self.explainer = None
            logger.warning("SHAP library is not installed. Explanations will not be generated.")
            return
            
        # Initialize explainer
        # For tree-based models, use TreeExplainer, else Kernel/Linear
        if type(self.model).__name__ in ['RandomForestClassifier', 'XGBClassifier']:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # Fallback for LogisticRegression or others
            # For KernelExplainer we need a background dataset, which is slow.
            # LinearExplainer works for LogisticRegression
            self.explainer = shap.LinearExplainer(self.model, masker=shap.maskers.Independent(np.zeros((1, len(self.feature_names)))))

    def _load_model(self):
        try:
            return joblib.load(os.path.join(self.models_dir, "best_model.joblib"))
        except Exception as e:
            logger.error(f"Could not load model: {e}")
            return None
            
    def _load_feature_names(self):
        try:
            return joblib.load(os.path.join(self.models_dir, "feature_names.pkl"))
        except Exception as e:
            logger.error(f"Could not load feature names: {e}")
            return None

    def get_global_explanations(self, X: pd.DataFrame) -> Any:
        """
        Returns SHAP values for a dataset for global plots (e.g., summary plot).
        """
        if not hasattr(self, 'explainer'):
            raise ValueError("Explainer not initialized.")
            
        shap_values = self.explainer(X)
        return shap_values

    def explain_local_instance(self, instance: pd.DataFrame) -> Dict[str, Any]:
        """
        Explains a single customer prediction.
        Args:
            instance: 1-row DataFrame of the customer's processed features.
        Returns:
            Dictionary containing prediction probability and top reasons.
        """
        if shap is None or getattr(self, 'explainer', None) is None:
            prob = self.model.predict_proba(instance)[0][1]
            return {
                'churn_probability': prob,
                'top_reasons_shap': [],
                'explanation_text': "SHAP library missing. Could not generate local explanations."
            }
            
        # Get probability
        prob = self.model.predict_proba(instance)[0][1]
        
        # Get SHAP values
        shap_values = self.explainer(instance)
        
        # For TreeExplainer, shap_values.values might be 2D or 3D depending on the exact model
        if len(shap_values.values.shape) == 3:
            # Multi-class output, take class 1
            sv = shap_values.values[0, :, 1]
        elif len(shap_values.values.shape) == 2:
             sv = shap_values.values[0]
        else:
            sv = shap_values.values
            
        # Ensure sv is 1D
        sv = np.ravel(sv)
            
        # Pair feature names with their shap values
        feature_impacts = list(zip(self.feature_names, sv, instance.iloc[0].values))
        
        # Sort by absolute impact (positive values push towards churn)
        # We want the top reasons WHY they will churn, so highest positive SHAP values
        top_reasons = sorted(feature_impacts, key=lambda x: x[1], reverse=True)[:3]
        
        reasons_text = []
        for feat, impact, val in top_reasons:
            if impact > 0:
                # Basic mapping for better readability can be added here
                reasons_text.append(f"High risk from {feat} (value: {val:.2f})")
                
        if not reasons_text:
            reasons_text.append("No strong individual risk factors identified.")
            
        return {
            'churn_probability': prob,
            'top_reasons_shap': top_reasons,
            'explanation_text': f"Customer is likely to churn because:\n" + "\n".join([f"{i+1}. {r}" for i, r in enumerate(reasons_text)])
        }

if __name__ == "__main__":
    # Test
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    processed_dir = os.path.join(base_dir, "data", "processed")
    
    # We can only test this if the model is trained.
    if os.path.exists(os.path.join(models_dir, "best_model.joblib")):
        explainer = ModelExplainer(models_dir=models_dir)
        test_df = pd.read_csv(os.path.join(processed_dir, "test.csv")).drop(columns=['Churn'])
        
        # Explain the first customer in test set
        local_exp = explainer.explain_local_instance(test_df.iloc[[0]])
        print(local_exp['explanation_text'])
    else:
        print("Model not trained yet, cannot test explainer.")
