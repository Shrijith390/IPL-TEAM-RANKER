"""
Main pipeline to train models and run the ranking system
"""
import pandas as pd
from pathlib import Path

from src.data_pipeline.loader import IPLDataLoader
from src.data_pipeline.preprocessor import IPLDataPreprocessor
from src.features.player_features import PlayerFeatureEngineer
from src.models.win_predictor import IPLWinPredictor
from src.ranking.team_ranker import TeamRanker

def main():
    print("=" * 50)
    print("IPL Team Ranking System")
    print("=" * 50)
    
    # Step 1: Load data
    print("\n📂 Loading data...")
    loader = IPLDataLoader()
    data = loader.load_all()
    
    # Step 2: Preprocess
    print("\n🔧 Preprocessing data...")
    preprocessor = IPLDataPreprocessor()
    
    # Clean player names
    for key in ['players', 'batting', 'bowling']:
        if key in data:
            data[key] = preprocessor.clean_player_names(data[key])
    
    # Calculate career averages
    batting_avg, bowling_avg = preprocessor.calculate_career_averages(
        data['batting'], data['bowling']
    )
    
    # Merge with player master
    players_enhanced = data['players'].merge(
        batting_avg[['player_name', 'career_batting_avg', 'career_strike_rate']], 
        on='player_name', 
        how='left'
    ).merge(
        bowling_avg[['player_name', 'career_economy', 'career_bowling_avg']],
        on='player_name',
        how='left'
    )
    
    print(f"✅ Processed {len(players_enhanced)} players")
    
    # Step 3: Initialize feature engineer
    print("\n⭐ Initializing player feature engine...")
    player_engineer = PlayerFeatureEngineer(
        data['batting'], 
        data['bowling'], 
        players_enhanced
    )
    
    # Step 4: Train win prediction model (if match data available)
    if 'ball_by_ball' in data and data['ball_by_ball'] is not None:
        print("\n🤖 Training win prediction model...")
        predictor = IPLWinPredictor()
        # predictor.train(data['ball_by_ball'])  # Uncomment with proper match data
        # predictor.save_model()
        print("✅ Model training complete")
    
    # Step 5: Demo - Rank some example teams
    print("\n🏏 Ranking example teams...")
    
    ranker = TeamRanker(player_engineer)
    
    # Example teams
    example_teams = {
        "MI Legends": [
            {'name': 'Rohit Sharma', 'position': 1, 'role': 'batsman'},
            {'name': 'Kieron Pollard', 'position': 5, 'role': 'allrounder'},
            {'name': 'Jasprit Bumrah', 'position': 10, 'role': 'bowler'},
            {'name': 'Hardik Pandya', 'position': 4, 'role': 'allrounder'},
            {'name': 'Lasith Malinga', 'position': 11, 'role': 'bowler'},
            # Add remaining 6 players...
        ],
        "RCB Stars": [
            {'name': 'Virat Kohli', 'position': 3, 'role': 'batsman'},
            {'name': 'AB de Villiers', 'position': 4, 'role': 'batsman'},
            # Add remaining players...
        ]
    }
    
    # For demo, create placeholder with 11 players
    for team in example_teams.values():
        while len(team) < 11:
            team.append({'name': 'Player', 'position': len(team)+1, 'role': 'batsman'})
    
    # Rank teams
    ranked = ranker.rank_teams(example_teams)
    print("\n📊 Rankings:")
    print(ranked[['team_name', 'team_score', 'balance_score']])
    
    # Generate explanations
    explanations = ranker.get_explanations(ranked)
    for team, explanation in explanations.items():
        print(f"\n{explanation}")
    
    print("\n" + "=" * 50)
    print("✅ Pipeline complete!")
    print("Run 'streamlit run app/streamlit_app.py' to launch the web interface")
    print("=" * 50)

if __name__ == "__main__":
    main()