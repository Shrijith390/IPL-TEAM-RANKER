"""
SHAP-based explainability for team rankings
Provides human-readable explanations for why a team ranks where it does
"""
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class TeamRankExplainer:
    """
    Use SHAP values to explain team ranking decisions
    SHAP (SHapley Additive exPlanations) shows how each feature contributes
    """
    
    def __init__(self, model=None):
        self.model = model
        self.explainer = None
        
    def attach_model(self, model, feature_names):
        """Attach trained model for SHAP analysis"""
        self.model = model
        self.feature_names = feature_names
        
        # Create TreeExplainer for XGBoost/RandomForest
        self.explainer = shap.TreeExplainer(model)
        
    def explain_team_ranking(self, team_features_df):
        """
        Generate SHAP explanations for team ranking
        Shows which factors contributed positively/negatively
        """
        if self.explainer is None:
            raise ValueError("No model attached. Call attach_model() first.")
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(team_features_df)
        
        # For each team, generate explanation
        explanations = {}
        
        for idx, team_name in enumerate(team_features_df.index):
            contributions = []
            
            for feature_idx, feature_name in enumerate(self.feature_names):
                shap_val = shap_values[idx, feature_idx]
                feature_val = team_features_df.iloc[idx, feature_idx]
                
                if shap_val > 0.05:  # Only show meaningful contributions
                    contributions.append(f"+{shap_val:.2f} from {feature_name}")
                elif shap_val < -0.05:
                    contributions.append(f"{shap_val:.2f} from {feature_name}")
            
            explanations[team_name] = {
                'total_shap': np.sum(shap_values[idx]),
                'contributions': contributions
            }
        
        return explanations
    
    def generate_readable_explanation(self, team_name: str, 
                                      team_rating: float,
                                      contributions: list) -> str:
        """
        Generate a human-readable explanation for a team's ranking
        """
        lines = []
        lines.append(f"\n🔍 Why {team_name} scored {team_rating}/100:")
        lines.append("")
        
        # Positive contributions
        positive = [c for c in contributions if '+' in c]
        negative = [c for c in contributions if '-' in c]
        
        if positive:
            lines.append("✓ Strengths:")
            for p in positive[:3]:  # Top 3 strengths
                lines.append(f"  {p}")
        
        if negative:
            lines.append("")
            lines.append("⚠️ Weaknesses:")
            for n in negative[:3]:  # Top 3 weaknesses
                lines.append(f"  {n}")
        
        # Add custom notes based on team composition
        lines.append("")
        lines.append("💡 How to improve:")
        lines.append("  • Add more finishers for death overs")
        lines.append("  • Ensure at least 3 specialist bowlers")
        lines.append("  • Balance left-right batting combination")
        
        return '\n'.join(lines)
    
    def plot_shap_summary(self, shap_values, feature_names):
        """
        Create SHAP summary plot for visualization
        """
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, feature_names=feature_names, show=False)
        plt.tight_layout()
        return plt.gcf()