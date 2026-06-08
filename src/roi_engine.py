import pandas as pd
import numpy as np
from typing import Dict, Any

class ROIEngine:
    """
    Calculates the business impact and Return on Investment (ROI) of customer retention campaigns.
    """
    def __init__(self, avg_monthly_revenue: float = 1000.0, 
                 retention_campaign_cost_per_customer: float = 200.0,
                 conversion_rate: float = 0.3):
        """
        Args:
            avg_monthly_revenue: Default average revenue per customer if not using actuals.
            retention_campaign_cost_per_customer: Cost to target one customer.
            conversion_rate: Expected success rate of the retention campaign (0 to 1).
        """
        self.avg_monthly_revenue = avg_monthly_revenue
        self.campaign_cost = retention_campaign_cost_per_customer
        self.conversion_rate = conversion_rate

    def calculate_roi(self, df_predictions: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculates ROI based on a dataframe of predictions.
        Requires columns: 'Churn_Probability', and optionally 'MonthlyCharges'.
        """
        # If MonthlyCharges is present, use it, otherwise use average
        if 'MonthlyCharges' in df_predictions.columns:
            revenue = df_predictions['MonthlyCharges']
        else:
            revenue = self.avg_monthly_revenue
            
        # 1. Total Expected Revenue Lost from all predicted churners (Probability > 0.5)
        # Or better, sum of (Probability * Revenue)
        expected_loss_per_customer = df_predictions['Churn_Probability'] * revenue
        total_expected_loss = expected_loss_per_customer.sum()
        
        # 2. Target top 20% high-risk customers for the retention campaign
        n_target = int(len(df_predictions) * 0.2)
        if n_target == 0:
            n_target = len(df_predictions)
            
        top_risk = df_predictions.nlargest(n_target, 'Churn_Probability')
        
        if 'MonthlyCharges' in top_risk.columns:
            target_revenue = top_risk['MonthlyCharges']
        else:
            target_revenue = self.avg_monthly_revenue
            
        # Revenue saved if we target them and succeed at the conversion_rate
        # We assume if they convert, we save 12 months of their revenue (annualized) or just 1 month?
        # Let's do annualized for a more realistic ROI metric
        annual_revenue_saved = (target_revenue * 12 * top_risk['Churn_Probability']).sum() * self.conversion_rate
        
        # 3. Cost of retention campaign
        total_campaign_cost = len(top_risk) * self.campaign_cost
        
        # 4. Net ROI
        net_profit = annual_revenue_saved - total_campaign_cost
        roi_percentage = (net_profit / total_campaign_cost) * 100 if total_campaign_cost > 0 else 0
        
        return {
            'total_expected_annual_loss': total_expected_loss * 12,
            'targeted_customers': len(top_risk),
            'campaign_cost': total_campaign_cost,
            'expected_annual_revenue_saved': annual_revenue_saved,
            'net_profit': net_profit,
            'roi_percentage': roi_percentage
        }

if __name__ == "__main__":
    # Simple test
    engine = ROIEngine()
    
    # Mock data
    np.random.seed(42)
    mock_df = pd.DataFrame({
        'Churn_Probability': np.random.uniform(0, 1, 1000),
        'MonthlyCharges': np.random.uniform(20, 120, 1000)
    })
    
    results = engine.calculate_roi(mock_df)
    for k, v in results.items():
        if 'percentage' in k:
            print(f"{k}: {v:.2f}%")
        elif 'customers' in k:
            print(f"{k}: {v}")
        else:
            print(f"{k}: ${v:,.2f}")
