"""
Machine learning model to predict match outcomes
Uses XGBoost as the primary algorithm [citation:9]
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
from pathlib import Path

class IPLWinPredictor:
    """
    Predict match winners based on team compositions
    Trained on historical IPL match data
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def prepare_features(self, matches_df):
        """
        Prepare features for ML model from match data
        
        Features include:
        - Team batting rating
        - Team bowling rating
        - Venue factor
        - Toss decision impact
        """
        features = []
        
        # Simplified feature engineering
        # In production, you'd derive these from ball-by-ball data
        
        # Calculate team strength metrics
        matches_df['batting_strength'] = matches_df.groupby('batting_team')['runs'].transform('mean')
        matches_df['bowling_strength'] = matches_df.groupby('bowling_team')['wickets'].transform('mean')
        
        # Venue impact (categorical encoding)
        venue_dummies = pd.get_dummies(matches_df['venue'], prefix='venue')
        
        # Toss decision impact
        matches_df['batting_first_advantage'] = (matches_df['toss_decision'] == 'bat').astype(int)
        
        features = matches_df[['batting_strength', 'bowling_strength', 'batting_first_advantage']]
        features = pd.concat([features, venue_dummies], axis=1)
        
        return features
    
    def train(self, match_data_df):
        """
        Train XGBoost model on historical match data
        XGBoost is chosen for its performance with tabular data and handling of missing values [citation:9]
        """
        print("Preparing features for training...")
        X = self.prepare_features(match_data_df)
        
        # Target: 1 if batting team won, 0 otherwise
        y = (match_data_df['winner'] == match_data_df['batting_team']).astype(int)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Initialize XGBoost classifier
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        # Train
        print("Training XGBoost model...")
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_acc = self.model.score(X_train_scaled, y_train)
        test_acc = self.model.score(X_test_scaled, y_test)
        
        print(f"Training accuracy: {train_acc:.3f}")
        print(f"Test accuracy: {test_acc:.3f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.3f}")
        
        self.is_trained = True
        return self.model
    
    def predict_match_winner(self, team_a_rating, team_b_rating, venue):
        """
        Predict probability of each team winning
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Prepare feature vector
        # Simplified - in production you'd encode venue properly
        features = np.array([[team_a_rating, team_b_rating, 0.5]])  # Placeholder
        
        features_scaled = self.scaler.transform(features)
        prob = self.model.predict_proba(features_scaled)[0]
        
        return {
            'team_a_win_prob': prob[1],
            'team_b_win_prob': prob[0]
        }
    
    def save_model(self, path="models/win_predictor.pkl"):
        """Save trained model to disk"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': self.model, 'scaler': self.scaler}, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path="models/win_predictor.pkl"):
        """Load trained model from disk"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_trained = True
        print(f"Model loaded from {path}")