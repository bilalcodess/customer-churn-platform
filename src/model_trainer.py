import pandas as pd
import numpy as np
import logging
import os
import joblib
from typing import Dict, Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Trains multiple models, tunes hyperparameters, evaluates performance, 
    and selects the best model.
    """
    def __init__(self, processed_data_dir: str, models_dir: str):
        self.processed_data_dir = processed_data_dir
        self.models_dir = models_dir
        self.best_model_name = None
        self.best_model = None
        
        # Define models
        self.models = {
            'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
            'RandomForest': RandomForestClassifier(random_state=42),
            'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        }
        
        # Hyperparameter grids (simplified for speed, can be expanded)
        self.param_grids = {
            'LogisticRegression': {
                'C': [0.1, 1.0, 10.0]
            },
            'RandomForest': {
                'n_estimators': [100, 200],
                'max_depth': [5, 10, None]
            },
            'XGBoost': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5],
                'learning_rate': [0.01, 0.1]
            }
        }
        
    def load_data(self):
        """Loads train, validation, and test datasets."""
        logger.info("Loading processed datasets...")
        train_df = pd.read_csv(os.path.join(self.processed_data_dir, "train.csv"))
        val_df = pd.read_csv(os.path.join(self.processed_data_dir, "val.csv"))
        test_df = pd.read_csv(os.path.join(self.processed_data_dir, "test.csv"))
        
        self.X_train = train_df.drop(columns=['Churn'])
        self.y_train = train_df['Churn']
        
        self.X_val = val_df.drop(columns=['Churn'])
        self.y_val = val_df['Churn']
        
        self.X_test = test_df.drop(columns=['Churn'])
        self.y_test = test_df['Churn']
        
        # Save feature names
        self.feature_names = self.X_train.columns.tolist()
        
    def train_and_evaluate(self):
        """Trains models using GridSearchCV and evaluates them."""
        logger.info("Starting model training and evaluation...")
        
        self.model_metrics = {}
        best_roc_auc = 0.0
        
        # We can combine train and val for GridSearchCV if we want, 
        # or just use train with CV. Let's use train with 5-fold CV.
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=self.param_grids[name],
                scoring='roc_auc',
                cv=5,
                n_jobs=-1
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            best_tuned_model = grid_search.best_estimator_
            logger.info(f"Best params for {name}: {grid_search.best_params_}")
            
            # Evaluate on Validation set
            y_pred = best_tuned_model.predict(self.X_val)
            y_pred_proba = best_tuned_model.predict_proba(self.X_val)[:, 1]
            
            metrics = {
                'roc_auc': roc_auc_score(self.y_val, y_pred_proba),
                'precision': precision_score(self.y_val, y_pred),
                'recall': recall_score(self.y_val, y_pred),
                'f1': f1_score(self.y_val, y_pred),
                'model': best_tuned_model
            }
            
            self.model_metrics[name] = metrics
            
            logger.info(f"{name} Val ROC-AUC: {metrics['roc_auc']:.4f}")
            
            # Select best model based on ROC-AUC
            if metrics['roc_auc'] > best_roc_auc:
                best_roc_auc = metrics['roc_auc']
                self.best_model_name = name
                self.best_model = best_tuned_model
                
        logger.info(f"Best Model Selected: {self.best_model_name} with ROC-AUC: {best_roc_auc:.4f}")
        
    def final_evaluation(self):
        """Evaluates the best model on the unseen test set."""
        logger.info(f"Evaluating {self.best_model_name} on Test set...")
        
        y_pred = self.best_model.predict(self.X_test)
        y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        logger.info("\nClassification Report (Test Set):")
        logger.info("\n" + classification_report(self.y_test, y_pred))
        
        cm = confusion_matrix(self.y_test, y_pred)
        logger.info("\nConfusion Matrix (Test Set):")
        logger.info(f"\n{cm}")
        logger.info(f"Test ROC-AUC: {roc_auc:.4f}")
        
    def save_artifacts(self):
        """Saves the best model and feature names."""
        os.makedirs(self.models_dir, exist_ok=True)
        
        model_path = os.path.join(self.models_dir, "best_model.joblib")
        features_path = os.path.join(self.models_dir, "feature_names.pkl")
        
        joblib.dump(self.best_model, model_path)
        joblib.dump(self.feature_names, features_path)
        
        logger.info(f"Saved best model ({self.best_model_name}) and feature names to {self.models_dir}")

    def run(self):
        self.load_data()
        self.train_and_evaluate()
        self.final_evaluation()
        self.save_artifacts()


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    
    trainer = ModelTrainer(processed_data_dir=processed_dir, models_dir=models_dir)
    trainer.run()
