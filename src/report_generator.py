from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class ReportGenerator:
    """
    Generates PDF Executive Summaries.
    """
    def __init__(self, reports_dir: str):
        self.reports_dir = reports_dir
        os.makedirs(self.reports_dir, exist_ok=True)
        self.styles = getSampleStyleSheet()

    def generate_executive_summary(self, 
                                   metrics: dict, 
                                   roi_results: dict, 
                                   top_at_risk: pd.DataFrame, 
                                   filename: str = "Executive_Summary.pdf"):
        
        filepath = os.path.join(self.reports_dir, f"{datetime.now().strftime('%Y%m%d')}_{filename}")
        
        doc = SimpleDocTemplate(filepath, pagesize=letter)
        story = []
        
        # Title
        title_style = self.styles['Title']
        story.append(Paragraph("Customer Churn Intelligence - Executive Summary", title_style))
        story.append(Spacer(1, 12))
        
        # 1. Top Findings
        h2_style = self.styles['Heading2']
        normal_style = self.styles['Normal']
        
        story.append(Paragraph("1. Key Insights & Top Findings", h2_style))
        story.append(Paragraph(f"- Estimated Annual Revenue at Risk: ${roi_results.get('total_expected_annual_loss', 0):,.2f}", normal_style))
        story.append(Paragraph(f"- Recommended Retention Campaign targets {roi_results.get('targeted_customers', 0)} high-risk customers.", normal_style))
        story.append(Paragraph(f"- Expected Net Profit from Retention: ${roi_results.get('net_profit', 0):,.2f}", normal_style))
        story.append(Spacer(1, 12))
        
        # 2. Model Metrics
        story.append(Paragraph("2. Predictive Model Performance", h2_style))
        story.append(Paragraph(f"- Best Model: {metrics.get('model_name', 'Unknown')}", normal_style))
        story.append(Paragraph(f"- ROC-AUC Score: {metrics.get('roc_auc', 0):.4f}", normal_style))
        story.append(Paragraph("The model successfully identifies customers with a high propensity to churn, allowing proactive intervention.", normal_style))
        story.append(Spacer(1, 12))
        
        # 3. Top At-Risk Customers Table
        story.append(Paragraph("3. Top 10 At-Risk Customers Action List", h2_style))
        
        # Convert DataFrame to list of lists for ReportLab Table
        if not top_at_risk.empty:
            # We want top 10
            top_10 = top_at_risk.head(10)
            
            # Prepare table data
            table_data = [top_10.columns.tolist()] # Header
            for row in top_10.itertuples(index=False):
                # Format floats
                formatted_row = [f"{val:.2f}" if isinstance(val, float) else str(val) for val in row]
                table_data.append(formatted_row)
                
            # Create Table
            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.grey),
                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,0), 10),
                ('BOTTOMPADDING', (0,0), (-1,0), 12),
                ('BACKGROUND', (0,1), (-1,-1), colors.beige),
                ('GRID', (0,0), (-1,-1), 1, colors.black),
                ('FONTSIZE', (0,1), (-1,-1), 8)
            ]))
            story.append(t)
        else:
            story.append(Paragraph("No at-risk customers found.", normal_style))
            
        # Build PDF
        try:
            doc.build(story)
            logger.info(f"Report generated successfully at: {filepath}")
        except Exception as e:
            logger.error(f"Failed to generate report: {e}")

if __name__ == "__main__":
    # Test
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(base_dir, "reports")
    
    gen = ReportGenerator(reports_dir)
    
    mock_metrics = {'model_name': 'XGBoost', 'roc_auc': 0.845}
    mock_roi = {'total_expected_annual_loss': 150000, 'targeted_customers': 250, 'net_profit': 35000}
    mock_top_risk = pd.DataFrame({
        'CustomerID': [f"CUST-{i}" for i in range(1, 11)],
        'Churn_Probability': np.random.uniform(0.8, 0.99, 10),
        'MonthlyCharges': np.random.uniform(50, 120, 10)
    })
    
    gen.generate_executive_summary(mock_metrics, mock_roi, mock_top_risk)
