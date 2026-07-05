"""
Player feature engineering - COMPLETE with MOTM, playoffs, finals, clutch
Uses ipl_data.csv for advanced metrics
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

class PlayerFeatureEngineer:
    """Engineer all player features with advanced legacy metrics"""
    
    def __init__(self, batting_data, bowling_data, player_master, ipl_data_loader=None):
        self.batting_data = batting_data
        self.bowling_data = bowling_data
        self.player_master = player_master
        self.ipl_loader = ipl_data_loader
        self.player_features = {}
        
        self._precompute_player_types()
        self._precompute_player_metrics()
        
    def _precompute_player_types(self):
        """Determine if player is Batsman, Bowler, or All-rounder"""
        self.player_types = {}
        
        for _, player in self.player_master.iterrows():
            name = player['player_name']
            runs = player.get('career_runs', 0)
            wickets = player.get('career_wickets', 0)
            
            if runs > 1000 and wickets > 50:
                player_type = "allrounder"
            elif wickets > 50:
                player_type = "bowler"
            elif runs > 500:
                player_type = "batsman"
            else:
                player_type = "batsman"
            
            self.player_types[name] = player_type
        
    def _precompute_player_metrics(self):
        """Calculate all metrics once for efficiency"""
        self.player_metrics = {}
        
        for _, player in self.player_master.iterrows():
            name = player['player_name']
            
            runs = player.get('career_runs', 0)
            wickets = player.get('career_wickets', 0)
            batting_sr = player.get('career_batting_sr', 0)
            economy = player.get('career_bowling_economy', 10)
            batting_avg = player.get('career_batting_avg', 0)
            bowling_avg = player.get('career_bowling_avg', 0)
            
            runs_percentile = self._calculate_percentile_capped(
                self.player_master['career_runs'], runs
            ) if 'career_runs' in self.player_master else 50
            
            wickets_percentile = self._calculate_percentile_capped(
                self.player_master['career_wickets'], wickets
            ) if 'career_wickets' in self.player_master else 50
            
            sr_percentile = self._calculate_percentile_capped(
                self.player_master['career_batting_sr'], batting_sr
            ) if 'career_batting_sr' in self.player_master else 50
            
            economy_percentile = self._calculate_percentile_capped(
                self.player_master['career_bowling_economy'], economy, reverse=True
            ) if 'career_bowling_economy' in self.player_master else 50
            
            self.player_metrics[name] = {
                'runs': runs,
                'wickets': wickets,
                'batting_sr': batting_sr,
                'economy': economy,
                'batting_avg': batting_avg,
                'bowling_avg': bowling_avg,
                'runs_percentile': runs_percentile,
                'wickets_percentile': wickets_percentile,
                'sr_percentile': sr_percentile,
                'economy_percentile': economy_percentile,
                'player_type': self.player_types.get(name, 'batsman')
            }
    
    def _calculate_percentile_capped(self, series, value, reverse=False):
        """Calculate percentile with capping to avoid 0 and 100 extremes"""
        if pd.isna(value) or series.empty or series.nunique() < 2:
            return 50
        
        if reverse:
            percentile = (series > value).sum() / len(series) * 100
        else:
            percentile = (series < value).sum() / len(series) * 100
        
        return max(15, min(85, percentile))
    
    # ============ 1. STATISTICAL BASE SCORE ============
    
    def calculate_stats_score(self, player_name: str) -> float:
        """Calculate stats score - realistic range 50-95"""
        metrics = self.player_metrics.get(player_name)
        
        if not metrics:
            return 50
        
        player_type = metrics['player_type']
        
        if player_type == "batsman":
            batting_score = (
                metrics['runs_percentile'] * 0.40 +
                metrics['sr_percentile'] * 0.40 +
                (metrics.get('batting_avg', 0) / 50 * 100) * 0.20
            )
            return 50 + (batting_score * 0.45)
        
        elif player_type == "bowler":
            bowling_score = (
                metrics['wickets_percentile'] * 0.50 +
                metrics['economy_percentile'] * 0.50
            )
            return 50 + (bowling_score * 0.45)
        
        else:
            batting_score = metrics['runs_percentile'] * 0.60 + metrics['sr_percentile'] * 0.40
            bowling_score = metrics['wickets_percentile'] * 0.60 + metrics['economy_percentile'] * 0.40
            allrounder_score = (batting_score + bowling_score) / 2
            return 50 + (allrounder_score * 0.45)
    
    # ============ 2. IMPACT SCORE ============
    
    def calculate_impact_score(self, player_name: str) -> float:
        """Calculate impact - with death overs and powerplay bonuses"""
        metrics = self.player_metrics.get(player_name)
        
        if not metrics:
            return 50
        
        player_type = metrics['player_type']
        
        if player_type == "batsman":
            batting_impact = (
                metrics['sr_percentile'] * 0.60 +
                metrics['runs_percentile'] * 0.40
            )
            impact_score = 40 + (batting_impact * 0.50)
            
            # Death overs bonus from ipl_data
            if self.ipl_loader:
                death_stats = self.ipl_loader.get_death_overs_stats(player_name)
                if death_stats['death_sr'] > 160:
                    impact_score += 8
                elif death_stats['death_sr'] > 140:
                    impact_score += 4
            
            return min(90, max(40, impact_score))
        
        elif player_type == "bowler":
            bowling_impact = (
                metrics['economy_percentile'] * 0.60 +
                metrics['wickets_percentile'] * 0.40
            )
            impact_score = 40 + (bowling_impact * 0.50)
            
            # Powerplay wickets bonus
            if self.ipl_loader:
                pp_stats = self.ipl_loader.get_powerplay_stats(player_name)
                impact_score += min(8, pp_stats['pp_wickets'] * 2)
            
            if metrics['wickets'] > 150:
                impact_score = min(92, impact_score + 8)
            elif metrics['wickets'] > 100:
                impact_score = min(90, impact_score + 5)
            
            return min(92, max(40, impact_score))
        
        else:
            batting_impact = metrics['sr_percentile'] * 0.60 + metrics['runs_percentile'] * 0.40
            bowling_impact = metrics['economy_percentile'] * 0.60 + metrics['wickets_percentile'] * 0.40
            impact_score = 40 + (((batting_impact + bowling_impact) / 2) * 0.50)
            return min(90, max(40, impact_score))
    
    # ============ 3. POSITION-SPECIFIC SCORE ============
    
    def calculate_position_score(self, player_name: str, batting_position: int) -> float:
        """Adjust rating based on batting position"""
        metrics = self.player_metrics.get(player_name)
        
        if not metrics:
            return self.calculate_stats_score(player_name)
        
        player_type = metrics['player_type']
        
        if player_type == "bowler":
            return self.calculate_stats_score(player_name)
        
        if batting_position <= 2:
            position_type = 'opener'
        elif batting_position <= 4:
            position_type = 'top_order'
        else:
            position_type = 'finisher'
        
        base_stats = self.calculate_stats_score(player_name)
        batting_sr = metrics['batting_sr']
        
        if batting_sr > 140:
            if position_type == 'finisher':
                multiplier = 1.10
            elif position_type == 'opener':
                multiplier = 1.05
            else:
                multiplier = 1.00
        elif metrics['runs'] > 3000:
            if position_type == 'opener':
                multiplier = 1.10
            elif position_type == 'top_order':
                multiplier = 1.05
            else:
                multiplier = 0.95
        else:
            multiplier = 1.00
        
        return min(95, max(40, base_stats * multiplier))
    
    # ============ 4. LEGACY SCORE (UPDATED with MOTM, Playoffs, Finals, Clutch) ============
    
    def calculate_legacy_score(self, player_name: str) -> float:
        """
        Calculate legacy including:
        - Career achievements (runs/wickets)
        - Player of the Match awards
        - Playoff performance
        - Finals performance
        - Clutch in close matches
        """
        metrics = self.player_metrics.get(player_name)
        
        if not metrics:
            return 50
        
        player_type = metrics['player_type']
        legacy_score = 50  # Base score
        
        # ============ CAREER ACHIEVEMENTS (from CSV) ============
        if player_type == "batsman":
            if metrics['runs'] > 9000:
                legacy_score += 25
            elif metrics['runs'] > 5000:
                legacy_score += 18
            elif metrics['runs'] > 3000:
                legacy_score += 10
            elif metrics['runs'] > 1000:
                legacy_score += 5
        elif player_type == "bowler":
            if metrics['wickets'] > 170:
                legacy_score += 25
            elif metrics['wickets'] > 100:
                legacy_score += 18
            elif metrics['wickets'] > 50:
                legacy_score += 10
            elif metrics['wickets'] > 25:
                legacy_score += 5
        else:  # All-rounder
            if metrics['runs'] > 2000:
                legacy_score += 10
            if metrics['wickets'] > 80:
                legacy_score += 10
        
        # ============ PLAYER OF THE MATCH (from ipl_data) ============
        if self.ipl_loader:
            motm_count = self.ipl_loader.get_player_motm_count(player_name)
            if motm_count >= 20:
                legacy_score += 20
            elif motm_count >= 15:
                legacy_score += 15
            elif motm_count >= 10:
                legacy_score += 10
            elif motm_count >= 5:
                legacy_score += 5
        
        # ============ PLAYOFF PERFORMANCE ============
        if self.ipl_loader:
            playoff_stats = self.ipl_loader.get_playoff_performance(player_name)
            legacy_score += min(15, playoff_stats['playoffs_played'] * 2)
            legacy_score += playoff_stats['playoffs_potm'] * 5
        
        # ============ FINALS PERFORMANCE ============
        if self.ipl_loader:
            finals_stats = self.ipl_loader.get_finals_performance(player_name)
            legacy_score += finals_stats['finals_won'] * 5
            legacy_score += finals_stats['finals_potm'] * 10
        
        # ============ CLUTCH PERFORMANCE (Close Matches) ============
        if self.ipl_loader:
            clutch_stats = self.ipl_loader.get_clutch_performance(player_name)
            if clutch_stats['clutch_potm'] >= 3:
                legacy_score += 10
            elif clutch_stats['clutch_potm'] >= 1:
                legacy_score += 5
            
            # Bonus for clutch runs/wickets
            if clutch_stats['clutch_runs'] > 500:
                legacy_score += 5
            if clutch_stats['clutch_wickets'] > 20:
                legacy_score += 5
        
        # ============ LEGENDARY BONUSES (Hardcoded for now) ============
        legendary_bonus = {
            'rohit sharma': 15, 'ms dhoni': 15, 'kieron pollard': 12,
            'hardik pandya': 10, 'jasprit bumrah': 10, 'virat kohli': 12,
            'ab de villiers': 15, 'david warner': 10, 'sunil narine': 12,
            'andre russell': 8, 'lasith malinga': 10
        }
        
        player_lower = player_name.lower()
        if player_lower in legendary_bonus:
            legacy_score += legendary_bonus[player_lower]
        
        return min(100, legacy_score)
    
    # ============ 5. VERSATILITY SCORE ============
    
    def calculate_versatility_score(self, player_name: str) -> float:
        """Measure versatility"""
        metrics = self.player_metrics.get(player_name)
        
        if not metrics:
            return 40
        
        player_type = metrics['player_type']
        
        if player_type == "allrounder":
            return 85
        elif player_type == "batsman":
            versatility = 40
            if metrics['wickets'] > 10:
                versatility += 20
            return versatility
        elif player_type == "bowler":
            versatility = 40
            if metrics['runs'] > 500:
                versatility += 15
            if metrics['batting_sr'] > 130 and metrics['runs'] > 200:
                versatility += 10
            return versatility
        
        return 50
    
    # ============ COMPLETE PLAYER RATING ============
    
    def calculate_complete_rating(self, player_name: str, batting_position: Optional[int] = None) -> Dict:
        """Calculate complete player rating"""
        
        if batting_position is None:
            batting_position = 3
        
        stats_score = self.calculate_stats_score(player_name)
        impact_score = self.calculate_impact_score(player_name)
        position_score = self.calculate_position_score(player_name, batting_position)
        legacy_score = self.calculate_legacy_score(player_name)
        versatility_score = self.calculate_versatility_score(player_name)
        
        player_type = self.player_metrics.get(player_name, {}).get('player_type', 'batsman')
        
        if player_type == "bowler":
            final_rating = (
                stats_score * 0.35 +
                impact_score * 0.35 +
                legacy_score * 0.20 +
                versatility_score * 0.10
            )
        elif player_type == "batsman":
            final_rating = (
                stats_score * 0.35 +
                impact_score * 0.30 +
                position_score * 0.15 +
                legacy_score * 0.15 +
                versatility_score * 0.05
            )
        else:
            final_rating = (
                stats_score * 0.30 +
                impact_score * 0.25 +
                position_score * 0.15 +
                legacy_score * 0.20 +
                versatility_score * 0.10
            )
        
        return {
            'player_name': player_name,
            'player_type': player_type,
            'stats_score': round(stats_score, 1),
            'impact_score': round(impact_score, 1),
            'position_score': round(position_score, 1),
            'legacy_score': round(legacy_score, 1),
            'versatility_score': round(versatility_score, 1),
            'final_rating': round(final_rating, 1)
        }