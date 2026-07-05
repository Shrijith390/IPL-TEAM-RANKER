"""
Data loading module for IPL datasets
UPDATED to use matches.csv for MOTM, playoffs, finals data
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

class IPLDataLoader:
    """Load and validate IPL datasets"""
    
    def __init__(self, data_path="data/raw"):
        self.data_path = Path(data_path)
        self.players_df = None
        self.ipl_data = None
        self.matches_df = None  # New: matches.csv data
        self.matches_summary = None
        
    def load_all_data(self):
        """Load all IPL datasets"""
        # Load player registry
        player_file = self.data_path / "ipl_players_master.csv"
        if player_file.exists():
            self.players_df = pd.read_csv(player_file)
            print(f"✅ Loaded {len(self.players_df)} players from ipl_players_master.csv")
        
        # Load matches.csv (has MOTM, playoff/final info)
        matches_file = self.data_path / "matches.csv"
        if matches_file.exists():
            self.matches_df = pd.read_csv(matches_file)
            print(f"✅ Loaded {len(self.matches_df)} matches from matches.csv")
            print(f"   Columns: {self.matches_df.columns.tolist()}")
        else:
            print(f"⚠️ matches.csv not found at {matches_file}")
        
        # Load combined IPL data (ball-by-ball)
        ipl_file = self.data_path / "ipl_data.csv"
        if ipl_file.exists():
            self.ipl_data = pd.read_csv(ipl_file)
            print(f"✅ Loaded {len(self.ipl_data):,} records from ipl_data.csv")
            
            # Create match summary
            self._create_match_summary()
        else:
            print(f"⚠️ ipl_data.csv not found at {ipl_file}")
        
        return self.players_df
    
    def _create_match_summary(self):
        """Create aggregated match-level data"""
        if self.ipl_data is None:
            return
        
        # Group by match_id
        self.matches_summary = self.ipl_data.groupby('match_id').agg({
            'date': 'first',
            'venue': 'first',
            'batting_team': 'first',
            'bowling_team': 'first',
            'match_winner': 'first',
            'winning_outcome': 'first',
        }).reset_index()
        
        print(f"✅ Created match summary for {len(self.matches_summary)} matches")
    
    def get_player_motm_count(self, player_name: str) -> int:
        """Get Player of the Match count from matches.csv"""
        if self.matches_df is None or self.matches_df.empty:
            return 0
        
        # Count matches where player_of_match equals player_name
        motm_count = self.matches_df[
            self.matches_df['player_of_match'].str.contains(player_name, case=False, na=False)
        ].shape[0]
        
        return motm_count
    
    def get_playoff_performance(self, player_name: str) -> Dict:
        """Get playoff performance from matches.csv using match_type column"""
        if self.matches_df is None or self.matches_df.empty:
            return {'playoffs_played': 0, 'playoffs_potm': 0}
        
        # Filter playoff matches (qualifier, eliminator, playoff, final)
        playoff_matches = self.matches_df[
            self.matches_df['match_type'].str.contains('playoff|qualifier|eliminator|final', case=False, na=False)
        ]
        
        # Count matches where player was involved (as MOTM or in winning team)
        # For now, count MOTM in playoffs as a proxy
        playoffs_potm = playoff_matches[
            playoff_matches['player_of_match'].str.contains(player_name, case=False, na=False)
        ].shape[0]
        
        # Count playoffs played (if player was in team1 or team2)
        playoffs_played = playoff_matches[
            (playoff_matches['team1'].str.contains(player_name, case=False, na=False)) |
            (playoff_matches['team2'].str.contains(player_name, case=False, na=False))
        ].shape[0]
        
        return {
            'playoffs_played': playoffs_played,
            'playoffs_potm': playoffs_potm
        }
    
    def get_finals_performance(self, player_name: str) -> Dict:
        """Get finals performance from matches.csv"""
        if self.matches_df is None or self.matches_df.empty:
            return {'finals_played': 0, 'finals_won': 0, 'finals_potm': 0}
        
        # Filter final matches only
        finals_matches = self.matches_df[
            self.matches_df['match_type'].str.contains('final', case=False, na=False)
        ]
        
        # Count finals played
        finals_played = finals_matches[
            (finals_matches['team1'].str.contains(player_name, case=False, na=False)) |
            (finals_matches['team2'].str.contains(player_name, case=False, na=False))
        ].shape[0]
        
        # Count finals won (if player's team is winner)
        finals_won = finals_matches[
            (finals_matches['winner'].str.contains(player_name, case=False, na=False))
        ].shape[0]
        
        # Count finals POTM
        finals_potm = finals_matches[
            finals_matches['player_of_match'].str.contains(player_name, case=False, na=False)
        ].shape[0]
        
        return {
            'finals_played': finals_played,
            'finals_won': finals_won,
            'finals_potm': finals_potm
        }
    
    def get_clutch_performance(self, player_name: str) -> Dict:
        """Get clutch performance in close matches"""
        if self.matches_df is None or self.matches_df.empty:
            return {'close_matches_played': 0, 'clutch_runs': 0, 'clutch_wickets': 0, 'clutch_potm': 0}
        
        # Identify close matches (result_margin <= 10 runs or <= 2 wickets)
        close_matches = self.matches_df[
            ((self.matches_df['result'] == 'runs') & (self.matches_df['result_margin'] <= 10)) |
            ((self.matches_df['result'] == 'wickets') & (self.matches_df['result_margin'] <= 2))
        ]
        
        # Count MOTM in close matches
        clutch_potm = close_matches[
            close_matches['player_of_match'].str.contains(player_name, case=False, na=False)
        ].shape[0]
        
        # Get runs and wickets in close matches from ball-by-ball data
        clutch_runs = 0
        clutch_wickets = 0
        
        if self.ipl_data is not None and not close_matches.empty:
            close_match_ids = close_matches['id'].tolist()
            close_data = self.ipl_data[self.ipl_data['match_id'].isin(close_match_ids)]
            
            # Clutch runs
            clutch_runs = close_data[
                close_data['striker'].str.contains(player_name, case=False, na=False)
            ]['runs_batter'].sum()
            
            # Clutch wickets
            clutch_wickets = len(close_data[
                (close_data['bowler'].str.contains(player_name, case=False, na=False)) &
                (close_data['is_wicket'] == 1)
            ])
        
        return {
            'close_matches_played': len(close_matches),
            'clutch_runs': int(clutch_runs),
            'clutch_wickets': int(clutch_wickets),
            'clutch_potm': clutch_potm
        }
    
    def get_death_overs_stats(self, player_name: str) -> Dict:
        """Get death overs (overs 16-20) statistics for batsmen"""
        if self.ipl_data is None:
            return {'death_runs': 0, 'death_balls': 0, 'death_sr': 0}
        
        # Filter for death overs (over >= 15 because over starts at 0 = over 1)
        death_overs = self.ipl_data[
            (self.ipl_data['over'] >= 15) & 
            (self.ipl_data['striker'].str.contains(player_name, case=False, na=False))
        ]
        
        runs = death_overs['runs_batter'].sum()
        balls = len(death_overs)
        strike_rate = (runs / balls) * 100 if balls > 0 else 0
        
        return {
            'death_runs': int(runs),
            'death_balls': int(balls),
            'death_sr': round(strike_rate, 1)
        }
    
    def get_powerplay_stats(self, player_name: str) -> Dict:
        """Get powerplay (overs 1-6) statistics for bowlers"""
        if self.ipl_data is None:
            return {'pp_wickets': 0, 'pp_runs': 0, 'pp_economy': 0}
        
        # Filter for powerplay (over <= 5)
        powerplay = self.ipl_data[
            (self.ipl_data['over'] <= 5) & 
            (self.ipl_data['bowler'].str.contains(player_name, case=False, na=False))
        ]
        
        wickets = len(powerplay[powerplay['is_wicket'] == 1])
        runs_conceded = powerplay['runs_total'].sum()
        overs_bowled = len(powerplay) / 6
        economy = runs_conceded / overs_bowled if overs_bowled > 0 else 0
        
        return {
            'pp_wickets': int(wickets),
            'pp_runs': int(runs_conceded),
            'pp_economy': round(economy, 2)
        }
    
    def get_all_player_names(self) -> List[str]:
        """Get all player names from the dataset"""
        if self.players_df is not None:
            return sorted(self.players_df['player_name'].unique().tolist())
        
        # Fallback: extract from ipl_data
        if self.ipl_data is not None:
            batters = self.ipl_data['striker'].unique()
            bowlers = self.ipl_data['bowler'].unique()
            all_players = list(set(batters) | set(bowlers))
            return sorted([p for p in all_players if pd.notna(p)])
        
        return []