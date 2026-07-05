"""
Team ranking engine with CRICKET-SPECIFIC explanations
Talks about: attacking players, anchors, clutch players, wicket-takers, economy bowlers
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

class TeamRanker:
    """Rank multiple teams with cricket-specific detailed explanations"""
    
    def __init__(self, player_engineer):
        self.player_engineer = player_engineer
        
    def evaluate_team(self, team_name: str, players: List[Dict]) -> Dict:
        """Evaluate a single team and collect detailed cricket metrics"""
        if len(players) != 11:
            raise ValueError(f"Team must have exactly 11 players. Got {len(players)}")
        
        team_scores = []
        player_details = []
        position_breakdown = {'opener': [], 'top_order': [], 'middle_order': [], 'bowlers': []}
        
        # Cricket-specific collections
        attacking_batsmen = []
        anchor_batsmen = []
        clutch_players = []
        wicket_taking_bowlers = []
        economical_bowlers = []
        power_hitters = []
        
        for player in players:
            player_name = player['name']
            batting_pos = player.get('position', 5)
            role = player.get('role', 'batsman')
            
            rating = self.player_engineer.calculate_complete_rating(player_name, batting_pos)
            metrics = self.player_engineer.player_metrics.get(player_name, {})
            
            team_scores.append(rating['final_rating'])
            
            player_details.append({
                'name': player_name,
                'position': batting_pos,
                'role': role,
                'rating': rating['final_rating'],
                'stats_score': rating['stats_score'],
                'impact_score': rating['impact_score'],
                'legacy_score': rating['legacy_score'],
                'player_type': rating.get('player_type', 'batsman'),
                'metrics': metrics
            })
            
            # ============ CRICKET-SPECIFIC CLASSIFICATIONS ============
            
            batting_sr = metrics.get('batting_sr', 0)
            runs = metrics.get('runs', 0)
            wickets = metrics.get('wickets', 0)
            economy = metrics.get('economy', 10)
            player_type = rating.get('player_type', 'batsman')
            
            # 1. POWER HITTERS (SR > 160, ultra-aggressive) - Check FIRST
            if batting_sr > 160 and runs > 500:
                power_hitters.append(player_name)
                attacking_batsmen.append(player_name)
            
            # 2. ATTACKING BATSMEN (SR > 140, not already counted as power hitter)
            elif batting_sr > 140 and runs > 500 and player_type in ['batsman', 'allrounder']:
                attacking_batsmen.append(player_name)
            
            # 3. ANCHOR BATSMEN (SR < 135, slow players) - ONLY pure batsmen
            elif player_type == 'batsman' and batting_sr < 135 and runs > 1000:
                anchor_batsmen.append(player_name)
            
            # 4. CLUTCH PLAYERS (high impact + legacy)
            if rating['impact_score'] > 70 and rating['legacy_score'] > 65:
                clutch_players.append(player_name)
            
            # 5. WICKET-TAKING BOWLERS
            if player_type in ['bowler', 'allrounder'] and wickets > 100:
                wicket_taking_bowlers.append(player_name)
            elif player_type in ['bowler', 'allrounder'] and wickets > 50:
                economical_bowlers.append(player_name)
            
            # 6. ECONOMICAL BOWLERS
            if economy < 7.5 and economy > 0 and wickets > 30:
                if player_name not in economical_bowlers:
                    economical_bowlers.append(player_name)
            
            # Categorize by position
            if batting_pos <= 2:
                position_breakdown['opener'].append(player_name)
            elif batting_pos <= 4:
                position_breakdown['top_order'].append(player_name)
            elif batting_pos <= 7:
                position_breakdown['middle_order'].append(player_name)
            
            if player_type == 'bowler' or batting_pos >= 8:
                if player_name not in position_breakdown['bowlers']:
                    position_breakdown['bowlers'].append(player_name)
        
        # Calculate team metrics
        avg_rating = np.mean(team_scores)
        
        # Balance score
        balance_score, balance_issues = self._calculate_balance_score_detailed(position_breakdown)
        
        # Cricket-specific synergy analysis
        synergy_penalty, synergy_issues = self._calculate_cricket_synergy(
            attacking_batsmen, anchor_batsmen, clutch_players,
            wicket_taking_bowlers, economical_bowlers, power_hitters,
            position_breakdown
        )
        
        # Final team score
        team_score = (avg_rating * 0.6 + balance_score * 0.3) - synergy_penalty
        
        return {
            'team_name': team_name,
            'team_score': round(team_score, 1),
            'avg_player_rating': round(avg_rating, 1),
            'balance_score': round(balance_score, 1),
            'balance_issues': balance_issues,
            'synergy_penalty': round(synergy_penalty, 1),
            'synergy_issues': synergy_issues,
            'player_details': player_details,
            'position_breakdown': position_breakdown,
            'attacking_batsmen': attacking_batsmen,
            'anchor_batsmen': anchor_batsmen,
            'clutch_players': clutch_players,
            'wicket_taking_bowlers': wicket_taking_bowlers,
            'economical_bowlers': economical_bowlers,
            'power_hitters': power_hitters
        }
    
    def _calculate_balance_score_detailed(self, position_breakdown: Dict) -> Tuple[float, List[str]]:
        """Calculate balance score with specific issues"""
        score = 100
        issues = []
        
        openers_count = len(position_breakdown['opener'])
        if openers_count < 2:
            penalty = 15 * (2 - openers_count)
            score -= penalty
            issues.append(f"⚠️ Only {openers_count} opener(s) (need 2) → -{penalty}")
        else:
            issues.append(f"✅ {openers_count} openers selected")
        
        bowlers_count = len(position_breakdown['bowlers'])
        if bowlers_count < 3:
            penalty = 20 * (3 - bowlers_count)
            score -= penalty
            issues.append(f"⚠️ Only {bowlers_count} bowler(s) (need 3) → -{penalty}")
        elif bowlers_count >= 4:
            issues.append(f"✅ Strong bowling attack with {bowlers_count} bowlers")
        
        return max(0, score), issues
    
    def _calculate_cricket_synergy(self, attacking_batsmen, anchor_batsmen, clutch_players,
                                    wicket_taking_bowlers, economical_bowlers, power_hitters,
                                    position_breakdown) -> Tuple[float, List[str]]:
        """Calculate synergy penalty with CRICKET-SPECIFIC metrics"""
        penalty = 0
        issues = []
        
        # 1. TOO MANY ANCHORS (slow batsmen)
        num_anchors = len(anchor_batsmen)
        if num_anchors >= 3:
            penalty += 15
            issues.append(f"⚠️ TOO MANY ANCHORS ({num_anchors}): {', '.join(anchor_batsmen[:3])}")
            issues.append(f"   → Anchors have SR < 135, they consume balls without scoring quickly")
        elif num_anchors == 2:
            issues.append(f"📊 {num_anchors} anchor batsmen (SR < 135) - acceptable but optimize")
        elif num_anchors == 1:
            issues.append(f"✅ Only 1 anchor - good balance")
        
        # 2. POWER HITTERS (SR > 160)
        num_power_hitters = len(power_hitters)
        if num_power_hitters < 2:
            penalty += 10
            issues.append(f"⚠️ LACK OF POWER HITTERS: Only {num_power_hitters} player(s) with SR > 160")
            issues.append(f"   → Need batsmen who can clear the boundary (Russell, Pollard type)")
        elif num_power_hitters >= 3:
            issues.append(f"✅ Excellent: {num_power_hitters} power hitters (SR > 160)")
        else:
            issues.append(f"✅ {num_power_hitters} power hitter(s) - acceptable")
        
        # 3. ATTACKING BATSMEN
        num_attacking = len(attacking_batsmen)
        if num_attacking < 3:
            penalty += 12
            issues.append(f"⚠️ LOW ATTACKING OPTIONS: Only {num_attacking} aggressive batsmen (SR > 140)")
            issues.append(f"   → Need more players who can score quickly")
        elif num_attacking >= 5:
            issues.append(f"✅ Strong attacking lineup: {num_attacking} aggressive batsmen")
        
        # 4. CLUTCH PLAYERS
        num_clutch = len(clutch_players)
        if num_clutch < 2:
            penalty += 10
            issues.append(f"⚠️ FEW CLUTCH PLAYERS: Only {num_clutch} proven match-winners")
            issues.append(f"   → Need players who perform under pressure")
        else:
            issues.append(f"✅ {num_clutch} clutch players who can win matches")
        
        # 5. WICKET-TAKING BOWLERS
        num_wicket_takers = len(wicket_taking_bowlers)
        if num_wicket_takers < 2:
            penalty += 10
            issues.append(f"⚠️ WEAK WICKET-TAKING ATTACK: Only {num_wicket_takers} bowler(s) with 100+ wickets")
        elif num_wicket_takers >= 3:
            issues.append(f"✅ Strong wicket-taking attack: {num_wicket_takers} bowlers with 100+ wickets")
        
        # 6. ECONOMICAL BOWLERS
        num_economical = len(economical_bowlers)
        if num_economical < 2:
            penalty += 8
            issues.append(f"⚠️ EXPENSIVE BOWLING: Only {num_economical} bowler(s) with economy < 7.5")
        else:
            issues.append(f"✅ {num_economical} economical bowlers (economy < 7.5)")
        
        # 7. FINISHERS IN LOWER ORDER
        finishers_in_position = len(position_breakdown.get('middle_order', []))
        if finishers_in_position < 2:
            penalty += 8
            issues.append(f"⚠️ WEAK FINISHING: Only {finishers_in_position} player(s) at positions 5-7")
        
        return penalty, issues
    
    def rank_teams(self, teams: Dict[str, List[Dict]]) -> pd.DataFrame:
        """Rank multiple teams"""
        results = []
        for team_name, players in teams.items():
            evaluation = self.evaluate_team(team_name, players)
            results.append(evaluation)
        
        self.last_evaluations = results
        df = pd.DataFrame(results)
        df = df.sort_values('team_score', ascending=False).reset_index(drop=True)
        return df
    
    def get_cricket_explanations(self, ranked_teams: pd.DataFrame) -> Dict:
        """Generate CRICKET-SPECIFIC explanations"""
        explanations = {}
        
        if not hasattr(self, 'last_evaluations'):
            return {}
        
        for idx, row in ranked_teams.iterrows():
            rank = idx + 1
            team_name = row['team_name']
            team_eval = next((t for t in self.last_evaluations if t['team_name'] == team_name), None)
            
            if not team_eval:
                continue
            
            explanation = []
            explanation.append(f"\n{'='*55}")
            explanation.append(f"🏆 RANK #{rank}: {team_name} - {row['team_score']:.1f}/100")
            explanation.append(f"{'='*55}\n")
            
            # ============ BATTING ANALYSIS ============
            explanation.append("🏏 BATTING ANALYSIS:")
            explanation.append("-" * 35)
            
            if team_eval['attacking_batsmen']:
                explanation.append(f"✅ ATTACKING BATSMEN ({len(team_eval['attacking_batsmen'])}):")
                explanation.append(f"   {', '.join(team_eval['attacking_batsmen'][:4])}")
            
            if team_eval['power_hitters']:
                explanation.append(f"\n💪 POWER HITTERS ({len(team_eval['power_hitters'])}):")
                explanation.append(f"   {', '.join(team_eval['power_hitters'][:3])}")
                explanation.append(f"   → SR > 160, can clear boundaries")
            
            if team_eval['anchor_batsmen']:
                explanation.append(f"\n⚠️ ANCHOR BATSMEN ({len(team_eval['anchor_batsmen'])}):")
                explanation.append(f"   {', '.join(team_eval['anchor_batsmen'][:3])}")
                explanation.append(f"   → SR < 130, consume balls slowly")
            
            if team_eval['clutch_players']:
                explanation.append(f"\n⭐ CLUTCH PLAYERS ({len(team_eval['clutch_players'])}):")
                explanation.append(f"   {', '.join(team_eval['clutch_players'][:3])}")
            
            # ============ BOWLING ANALYSIS ============
            explanation.append(f"\n🎯 BOWLING ANALYSIS:")
            explanation.append("-" * 35)
            
            if team_eval['wicket_taking_bowlers']:
                explanation.append(f"✅ WICKET-TAKERS ({len(team_eval['wicket_taking_bowlers'])}):")
                explanation.append(f"   {', '.join(team_eval['wicket_taking_bowlers'][:3])}")
            
            if team_eval['economical_bowlers']:
                explanation.append(f"\n💰 ECONOMICAL BOWLERS ({len(team_eval['economical_bowlers'])}):")
                explanation.append(f"   {', '.join(team_eval['economical_bowlers'][:3])}")
            
            # ============ ISSUES ============
            if team_eval['synergy_penalty'] > 0:
                explanation.append(f"\n⚠️ ISSUES FOUND (-{team_eval['synergy_penalty']} points):")
                explanation.append("-" * 35)
                for issue in team_eval['synergy_issues']:
                    explanation.append(f"   {issue}")
            
            # ============ COMPARISON ============
            if rank > 1:
                prev_team = ranked_teams.iloc[idx - 1]
                prev_eval = next((t for t in self.last_evaluations if t['team_name'] == prev_team['team_name']), None)
                
                if prev_eval:
                    explanation.append(f"\n🔍 WHY {prev_team['team_name']} IS BETTER:")
                    explanation.append("-" * 35)
                    
                    if len(prev_eval['attacking_batsmen']) > len(team_eval['attacking_batsmen']):
                        diff = len(prev_eval['attacking_batsmen']) - len(team_eval['attacking_batsmen'])
                        explanation.append(f"   • More attacking batsmen (+{diff})")
                    
                    if len(prev_eval['power_hitters']) > len(team_eval['power_hitters']):
                        diff = len(prev_eval['power_hitters']) - len(team_eval['power_hitters'])
                        explanation.append(f"   • More power hitters (+{diff})")
                    
                    if len(team_eval['anchor_batsmen']) > len(prev_eval['anchor_batsmen']):
                        diff = len(team_eval['anchor_batsmen']) - len(prev_eval['anchor_batsmen'])
                        explanation.append(f"   • Fewer anchor batsmen by {diff}")
                    
                    if len(prev_eval['clutch_players']) > len(team_eval['clutch_players']):
                        diff = len(prev_eval['clutch_players']) - len(team_eval['clutch_players'])
                        explanation.append(f"   • More clutch players (+{diff})")
                    
                    score_diff = prev_team['team_score'] - row['team_score']
                    explanation.append(f"\n   📊 SCORE DIFFERENCE: {score_diff:.1f} points")
            
            # ============ RECOMMENDATIONS ============
            explanation.append(f"\n💡 RECOMMENDATIONS:")
            explanation.append("-" * 35)
            
            recommendations = []
            if len(team_eval['power_hitters']) < 2:
                recommendations.append("   • Add POWER HITTERS (Russell, Pollard, Pandya type) for death overs")
            if len(team_eval['attacking_batsmen']) < 3:
                recommendations.append("   • Add more ATTACKING BATSMEN (SR > 140)")
            if len(team_eval['anchor_batsmen']) >= 3:
                recommendations.append("   • Replace some ANCHOR BATSMEN with aggressive players")
            if len(team_eval['wicket_taking_bowlers']) < 2:
                recommendations.append("   • Add WICKET-TAKERS (Bumrah, Rabada, Rashid type)")
            if len(team_eval['economical_bowlers']) < 2:
                recommendations.append("   • Add ECONOMICAL BOWLERS (economy < 7.5)")
            
            if not recommendations:
                recommendations.append("   ✅ Team looks well-balanced!")
            
            for rec in recommendations[:4]:
                explanation.append(rec)
            
            explanations[team_name] = '\n'.join(explanation)
        
        return explanations
    
    def rank_teams_with_explanations(self, teams: Dict[str, List[Dict]]) -> Tuple[pd.DataFrame, Dict]:
        """Rank teams and return cricket-specific explanations"""
        self.last_evaluations = []
        
        for team_name, players in teams.items():
            evaluation = self.evaluate_team(team_name, players)
            self.last_evaluations.append(evaluation)
        
        df = pd.DataFrame(self.last_evaluations)
        df = df.sort_values('team_score', ascending=False).reset_index(drop=True)
        
        explanations = self.get_cricket_explanations(df)
        
        return df, explanations
    
    def get_explanations(self, ranked_teams: pd.DataFrame) -> Dict:
        """Legacy method for backward compatibility"""
        return self.get_cricket_explanations(ranked_teams)