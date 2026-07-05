"""
Data loading module for IPL datasets
"""
import pandas as pd
from pathlib import Path

class IPLDataLoader:
    """Load and validate IPL datasets"""
    
    def __init__(self, data_path="data/raw"):
        self.data_path = Path(data_path)
        
    def load_ball_by_ball(self):
        """Load ball-by-ball data"""
        df = pd.read_csv(self.data_path / "ipl_data.csv")
        print(f"Loaded {len(df):,} ball-by-ball records")
        return df
    
    def load_player_master(self):
        """Load player registry with career totals"""
        df = pd.read_csv(self.data_path / "ipl_players_master.csv")
        print(f"Loaded {len(df)} players")
        return df
    
    def load_batting_progression(self):
        """Load season-by-season batting stats"""
        df = pd.read_csv(self.data_path / "ipl_batting_career_progression.csv")
        print(f"Loaded {len(df)} player-season batting records")
        return df
    
    def load_bowling_progression(self):
        """Load season-by-season bowling stats"""
        df = pd.read_csv(self.data_path / "ipl_bowling_career_progression.csv")
        print(f"Loaded {len(df)} player-season bowling records")
        return df
    
    def load_all(self):
        """Load all datasets"""
        return {
            'ball_by_ball': self.load_ball_by_ball(),
            'players': self.load_player_master(),
            'batting': self.load_batting_progression(),
            'bowling': self.load_bowling_progression()
        }