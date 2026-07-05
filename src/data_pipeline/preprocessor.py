"""
Data preprocessing and cleaning
"""
import pandas as pd
import numpy as np

class IPLDataPreprocessor:
    """Clean and prepare IPL data for analysis"""
    
    def __init__(self):
        self.player_cache = {}
        
    def clean_player_names(self, df, name_column='player_name'):
        """Standardize player names across datasets"""
        # Remove extra spaces and standardize case
        df[name_column] = df[name_column].str.strip().str.title()
        return df
    
    def calculate_career_averages(self, batting_df, bowling_df):
        """
        Calculate career averages for each player
        """
        # Batting averages
        batting_avg = batting_df.groupby('player_name').agg({
            'runs_scored': 'sum',
            'innings': 'sum',
            'not_outs': 'sum',
            'balls_faced': 'sum'
        }).reset_index()
        
        batting_avg['career_batting_avg'] = batting_avg.apply(
            lambda x: x['runs_scored'] / (x['innings'] - x['not_outs']) 
            if (x['innings'] - x['not_outs']) > 0 else 0,
            axis=1
        )
        batting_avg['career_strike_rate'] = batting_avg.apply(
            lambda x: (x['runs_scored'] / x['balls_faced']) * 100 
            if x['balls_faced'] > 0 else 0,
            axis=1
        )
        
        # Bowling averages
        bowling_avg = bowling_df.groupby('player_name').agg({
            'total_wickets': 'sum',
            'balls_bowled': 'sum',
            'total_runs_conceded': 'sum'
        }).reset_index()
        
        bowling_avg['career_economy'] = bowling_avg.apply(
            lambda x: (x['total_runs_conceded'] / x['balls_bowled']) * 6 
            if x['balls_bowled'] > 0 else 0,
            axis=1
        )
        bowling_avg['career_bowling_avg'] = bowling_avg.apply(
            lambda x: x['total_runs_conceded'] / x['total_wickets'] 
            if x['total_wickets'] > 0 else 0,
            axis=1
        )
        
        return batting_avg, bowling_avg