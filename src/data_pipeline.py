import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger(__name__)

class DataPipeline:
    """
    A class to handle data ingestion, cleaning, feature engineering, and splitting.
    """
    def __init__(self, raw_data_path: str, processed_data_dir: str):
        self.raw_data_path = raw_data_path
        self.processed_data_dir = processed_data_dir
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        
    def load_data(self) -> pd.DataFrame:
        """Loads raw data from CSV."""
        logger.info(f"Loading data from {self.raw_data_path}")
        try:
            df = pd.read_csv(self.raw_data_path)
            logger.info(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
            return df
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans data by handling missing values and correcting types."""
        logger.info("Cleaning data...")
        df_clean = df.copy()
        
        # TotalCharges has some empty spaces instead of NaNs
        df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(" ", np.nan)
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'])
        
        # Fill missing TotalCharges with 0 for new customers (tenure = 0)
        missing_mask = df_clean['TotalCharges'].isna()
        df_clean.loc[missing_mask, 'TotalCharges'] = 0.0
        
        # Drop customerID as it's not a predictive feature
        if 'customerID' in df_clean.columns:
            df_clean = df_clean.drop(columns=['customerID'])
            
        logger.info("Data cleaning completed.")
        return df_clean

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Creates new features based on business logic."""
        logger.info("Performing feature engineering...")
        df_fe = df.copy()
        
        # 1. Tenure Buckets
        bins = [0, 12, 24, 48, 60, 100]
        labels = ['0-1 Year', '1-2 Years', '2-4 Years', '4-5 Years', '5+ Years']
        df_fe['TenureBucket'] = pd.cut(df_fe['tenure'], bins=bins, labels=labels, right=False)
        
        # 2. Total Services Count
        services = ['PhoneService', 'MultipleLines', 'InternetService', 
                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        # Count how many of the extra services a customer has
        service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                       'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        # First convert 'No internet service' to 'No'
        for col in service_cols:
            df_fe[col] = df_fe[col].replace('No internet service', 'No')
            
        df_fe['MultipleLines'] = df_fe['MultipleLines'].replace('No phone service', 'No')
            
        df_fe['NumServices'] = sum(df_fe[col] == 'Yes' for col in service_cols)
        
        # 3. Monthly Charge per Service Ratio
        # Add 1 to NumServices to avoid division by zero
        df_fe['ChargePerService'] = df_fe['MonthlyCharges'] / (df_fe['NumServices'] + 1)
        
        # 4. Contract Risk Score (Month-to-month is high risk)
        contract_risk = {'Month-to-month': 3, 'One year': 2, 'Two year': 1}
        df_fe['ContractRiskScore'] = df_fe['Contract'].map(contract_risk)
        
        # 5. Engagement Score (More services + Partner/Dependents = Higher engagement)
        partner_score = (df_fe['Partner'] == 'Yes').astype(int)
        dep_score = (df_fe['Dependents'] == 'Yes').astype(int)
        df_fe['EngagementScore'] = df_fe['NumServices'] + partner_score + dep_score
        
        # Convert Churn to binary
        df_fe['Churn'] = (df_fe['Churn'] == 'Yes').astype(int)
        
        logger.info("Feature engineering completed.")
        return df_fe

    def encode_and_scale(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Applies label encoding and standard scaling."""
        logger.info(f"{'Fitting and transforming' if is_training else 'Transforming'} data (encoding & scaling)...")
        df_proc = df.copy()
        
        # Categorical columns to encode
        cat_cols = df_proc.select_dtypes(include=['object', 'category']).columns.tolist()
        if 'Churn' in cat_cols:
            cat_cols.remove('Churn')
            
        for col in cat_cols:
            if is_training:
                le = LabelEncoder()
                df_proc[col] = le.fit_transform(df_proc[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen labels by assigning them to a default category or mapping
                    # For simplicity, we assume consistent categories in train/test for now
                    df_proc[col] = le.transform(df_proc[col].astype(str))
                
        # Numerical columns to scale
        num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'NumServices', 
                    'ChargePerService', 'ContractRiskScore', 'EngagementScore']
        
        if is_training:
            df_proc[num_cols] = self.scaler.fit_transform(df_proc[num_cols])
        else:
            df_proc[num_cols] = self.scaler.transform(df_proc[num_cols])
            
        return df_proc

    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Splits data into train, validation, and test sets with stratification."""
        logger.info("Splitting data into train/val/test sets...")
        X = df.drop(columns=['Churn'])
        y = df['Churn']
        
        # Train (70%), Val (15%), Test (15%)
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
        
        # Combine back for saving
        train_df = pd.concat([X_train, y_train], axis=1)
        val_df = pd.concat([X_val, y_val], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        logger.info(f"Train set: {train_df.shape}")
        logger.info(f"Validation set: {val_df.shape}")
        logger.info(f"Test set: {test_df.shape}")
        
        return train_df, val_df, test_df

    def save_processed_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Saves processed datasets to the processed directory."""
        os.makedirs(self.processed_data_dir, exist_ok=True)
        
        train_path = os.path.join(self.processed_data_dir, "train.csv")
        val_path = os.path.join(self.processed_data_dir, "val.csv")
        test_path = os.path.join(self.processed_data_dir, "test.csv")
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        logger.info(f"Saved processed data to {self.processed_data_dir}")

    def save_preprocessors(self, models_dir: str):
        """Saves label encoders and scalers for inference."""
        os.makedirs(models_dir, exist_ok=True)
        joblib.dump(self.label_encoders, os.path.join(models_dir, "label_encoders.pkl"))
        joblib.dump(self.scaler, os.path.join(models_dir, "scaler.pkl"))
        logger.info(f"Saved preprocessors to {models_dir}")

    def run_pipeline(self, models_dir: str = "models"):
        """Executes the full data pipeline."""
        logger.info("Starting Data Pipeline...")
        df_raw = self.load_data()
        df_clean = self.clean_data(df_raw)
        df_fe = self.feature_engineering(df_clean)
        
        # We need to split BEFORE scaling/encoding to prevent data leakage,
        # but the prompt implies a "Label encoding + standard scaling pipeline" 
        # as part of the process. A better practice is to split first.
        # So we will split, then encode & scale on train, and apply to val/test.
        
        train_raw, val_raw, test_raw = self.split_data(df_fe)
        
        train_proc = self.encode_and_scale(train_raw, is_training=True)
        val_proc = self.encode_and_scale(val_raw, is_training=False)
        test_proc = self.encode_and_scale(test_raw, is_training=False)
        
        self.save_processed_data(train_proc, val_proc, test_proc)
        self.save_preprocessors(models_dir)
        logger.info("Data Pipeline completed successfully.")

if __name__ == "__main__":
    # Get the project root directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(base_dir, "data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    processed_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    
    pipeline = DataPipeline(raw_data_path=raw_path, processed_data_dir=processed_dir)
    pipeline.run_pipeline(models_dir=models_dir)
