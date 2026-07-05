"""
Streamlit web application for IPL Team Ranking
WITH BULK COPY/PASTE - Displays each player's rating
"""
import streamlit as st
import pandas as pd
import sys
import re
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_pipeline.player_loader import IPLDataLoader
from src.features.player_features import PlayerFeatureEngineer
from src.ranking.team_ranker import TeamRanker

# Page configuration
st.set_page_config(
    page_title="IPL Team Ranker",
    page_icon="🏏",
    layout="wide"
)

# Title
st.title("🏏 IPL Fantasy Team Ranker")
st.markdown("Compare multiple IPL teams and get **AI-powered rankings** with detailed explanations.")

# ============ LOAD DATA FROM DATASET ============
@st.cache_resource
def load_data():
    """Load player data and initialize the ranking engine"""
    try:
        # Use the updated loader
        loader = IPLDataLoader()
        players_df = loader.load_all_data()
        
        # Load batting and bowling progression
        batting_path = Path("data/raw/ipl_batting_career_progression.csv")
        bowling_path = Path("data/raw/ipl_bowling_career_progression.csv")
        
        batting_df = pd.read_csv(batting_path) if batting_path.exists() else pd.DataFrame()
        bowling_df = pd.read_csv(bowling_path) if bowling_path.exists() else pd.DataFrame()
        
        # Pass the ipl_data loader to feature engineer
        engineer = PlayerFeatureEngineer(batting_df, bowling_df, players_df, ipl_data_loader=loader)
        ranker = TeamRanker(engineer)
        all_players = loader.get_all_player_names()
        
        return engineer, ranker, all_players, loader, players_df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        import traceback
        st.code(traceback.format_exc())
        return None, None, [], None, None

# Load data
engineer, ranker, ALL_PLAYERS, ALL_PLAYERS_SET, players_df = load_data()

if not ALL_PLAYERS:
    st.stop()

st.sidebar.success(f"✅ Loaded {len(ALL_PLAYERS)} players from dataset")

# ============ INPUT METHOD SELECTION ============
input_method = st.sidebar.radio(
    "Choose input method:",
    ["📝 Dropdown Selection", "📋 Bulk Copy/Paste"],
    help="Dropdown: Select players one by one | Bulk: Copy-paste entire team"
)

# ============ TEAM INPUT SECTION ============
if 'teams' not in st.session_state:
    st.session_state.teams = {}
if 'teams_with_ratings' not in st.session_state:
    st.session_state.teams_with_ratings = {}
if 'num_teams' not in st.session_state:
    st.session_state.num_teams = 2
if 'rankings_computed' not in st.session_state:
    st.session_state.rankings_computed = False
if 'ranked_df' not in st.session_state:
    st.session_state.ranked_df = None
if 'explanations' not in st.session_state:
    st.session_state.explanations = None

num_teams = st.sidebar.number_input(
    "Number of teams to compare",
    min_value=2,
    max_value=5,
    value=2,
    step=1
)

if num_teams != st.session_state.num_teams:
    st.session_state.num_teams = num_teams
    st.session_state.teams = {}
    st.session_state.teams_with_ratings = {}
    st.session_state.rankings_computed = False

# ============ FUNCTION TO GET PLAYER RATING ============
def get_player_rating_with_position(player_name, position):
    """Get player rating with specific batting position"""
    try:
        rating = engineer.calculate_complete_rating(player_name, position)
        return rating
    except:
        return {'final_rating': 0, 'player_type': 'unknown', 'stats_score': 0, 
                'impact_score': 0, 'legacy_score': 0, 'versatility_score': 0}

# ============ BULK PARSING FUNCTION ============
def parse_bulk_team(text, team_name):
    players = []
    lines = text.strip().split('\n')
    not_found_players = []
    
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        
        clean_line = line.strip()
        original_line = clean_line
        
        clean_line = re.sub(r'^\d+[\.\)]\s*', '', clean_line)
        clean_line = re.sub(r'^[\-\*•]\s*', '', clean_line)
        clean_line = re.sub(r'\([^)]*\)', '', clean_line)
        clean_line = re.sub(r'\s*[-\|]\s*[A-Za-z/]+$', '', clean_line)
        clean_line = re.sub(r'\s+(WK|wk|C|c|VC|vc|ALL|all)$', '', clean_line)
        clean_line = re.sub(r'\s+', ' ', clean_line)
        clean_line = clean_line.strip()
        
        if clean_line:
            player_lower = clean_line.lower()
            matched_player = None
            
            for p in ALL_PLAYERS:
                if p.lower() == player_lower:
                    matched_player = p
                    break
            
            if not matched_player:
                for p in ALL_PLAYERS:
                    if p.lower() in player_lower or player_lower in p.lower():
                        if matched_player is None or len(p) < len(matched_player):
                            matched_player = p
            
            if matched_player:
                position = idx + 1
                player_rating = get_player_rating_with_position(matched_player, position)
                
                player_info = players_df[players_df['player_name'] == matched_player]
                if not player_info.empty:
                    runs = player_info['career_runs'].values[0] if 'career_runs' in player_info.columns else 0
                    wickets = player_info['career_wickets'].values[0] if 'career_wickets' in player_info.columns else 0
                    
                    if runs > 1000 and wickets > 50:
                        role = "allrounder"
                    elif wickets > 50:
                        role = "bowler"
                    else:
                        role = "batsman"
                else:
                    role = "batsman"
                
                players.append({
                    'name': matched_player,
                    'position': position,
                    'role': role,
                    'rating': player_rating['final_rating'],
                    'player_type': player_rating['player_type'],
                    'stats_score': player_rating['stats_score'],
                    'impact_score': player_rating['impact_score'],
                    'legacy_score': player_rating['legacy_score']
                })
            else:
                not_found_players.append(original_line)
    
    if not_found_players:
        st.warning(f"⚠️ Players not found in dataset for {team_name}:")
        for p in not_found_players[:5]:
            st.write(f"   • {p}")
    
    return players

# ============ CREATE INPUT FORMS FOR EACH TEAM ============
for team_idx in range(st.session_state.num_teams):
    with st.sidebar.expander(f"Team {team_idx + 1} Details", expanded=(team_idx == 0)):
        team_name = st.text_input(
            f"Team Name",
            value=f"Team {chr(65 + team_idx)}",
            key=f"team_name_{team_idx}"
        )
        
        if input_method == "📝 Dropdown Selection":
            st.markdown("**Select 11 players in batting order:**")
            st.caption("Player 1 = Opener → Player 11 = Bowler #11")
            
            players = []
            
            for player_idx in range(11):
                if player_idx == 0:
                    pos_label = "🥇 Opener #1"
                elif player_idx == 1:
                    pos_label = "🥈 Opener #2"
                elif player_idx == 2:
                    pos_label = "🥉 No. 3"
                elif player_idx == 3:
                    pos_label = "4️⃣ No. 4"
                elif player_idx == 4:
                    pos_label = "5️⃣ No. 5"
                elif player_idx == 5:
                    pos_label = "6️⃣ No. 6"
                elif player_idx == 6:
                    pos_label = "7️⃣ No. 7"
                elif player_idx == 7:
                    pos_label = "8️⃣ No. 8"
                elif player_idx == 8:
                    pos_label = "9️⃣ No. 9"
                elif player_idx == 9:
                    pos_label = "🔟 No. 10"
                else:
                    pos_label = "1️⃣1️⃣ No. 11"
                
                player = st.selectbox(
                    pos_label,
                    options=[""] + ALL_PLAYERS,
                    key=f"{team_name}_dropdown_p{player_idx}"
                )
                
                if player:
                    position = player_idx + 1
                    player_rating = get_player_rating_with_position(player, position)
                    
                    player_info = players_df[players_df['player_name'] == player]
                    if not player_info.empty:
                        runs = player_info['career_runs'].values[0] if 'career_runs' in player_info.columns else 0
                        wickets = player_info['career_wickets'].values[0] if 'career_wickets' in player_info.columns else 0
                        
                        if runs > 1000 and wickets > 50:
                            role = "allrounder"
                        elif wickets > 50:
                            role = "bowler"
                        else:
                            role = "batsman"
                    else:
                        role = "batsman"
                    
                    players.append({
                        'name': player,
                        'position': position,
                        'role': role,
                        'rating': player_rating['final_rating'],
                        'player_type': player_rating['player_type'],
                        'stats_score': player_rating['stats_score'],
                        'impact_score': player_rating['impact_score'],
                        'legacy_score': player_rating['legacy_score']
                    })
            
            if len(players) == 11:
                st.session_state.teams[team_name] = players
                st.session_state.teams_with_ratings[team_name] = players
                st.success(f"✅ Team {team_name} complete!")
                
                # Show players with ratings
                with st.expander("📊 View Players with Ratings"):
                    for p in players:
                        st.write(f"{p['position']}. **{p['name']}** - {p['rating']:.1f}/100 ({p['player_type']})")
            else:
                remaining = 11 - len(players)
                if remaining > 0:
                    st.warning(f"⚠️ Select {remaining} more player{'s' if remaining > 1 else ''}")
        
        else:
            st.markdown("**Paste your 11 players in batting order:**")
            st.caption("Supported formats: Jos Buttler (WK) or 1. Jos Buttler or - Jos Buttler")
            
            bulk_text = st.text_area(
                "Paste team list here:",
                height=300,
                key=f"{team_name}_bulk",
                placeholder="Jos Buttler (WK)\nVirat Kohli\nSuryakumar Yadav\nAB de Villiers\nDavid Warner\nAndre Russell\nHardik Pandya\nSunil Narine\nJasprit Bumrah\nYuzvendra Chahal\nLasith Malinga"
            )
            
            if bulk_text:
                players = parse_bulk_team(bulk_text, team_name)
                
                if len(players) == 11:
                    st.session_state.teams[team_name] = players
                    st.session_state.teams_with_ratings[team_name] = players
                    st.success(f"✅ Team {team_name} complete! ({len(players)} players)")
                    
                    with st.expander("📊 View Players with Ratings"):
                        for p in players:
                            rating_color = "🟢" if p['rating'] >= 80 else "🟡" if p['rating'] >= 65 else "🔴"
                            st.write(f"{p['position']}. {rating_color} **{p['name']}** - {p['rating']:.1f}/100 ({p['player_type']})")
                elif len(players) > 0:
                    st.warning(f"⚠️ Found {len(players)} players. Need exactly 11 players for {team_name}")
                else:
                    st.warning("⚠️ No valid players found. Check the format.")

# ============ MAIN CONTENT - RANKINGS ============
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Team Rankings")
    
    # Show current teams with detailed player ratings
    if st.session_state.teams_with_ratings:
        for team_name, players in st.session_state.teams_with_ratings.items():
            if len(players) == 11:
                with st.expander(f"🏏 {team_name} - Click to view full team with ratings", expanded=False):
                    # Create detailed dataframe with ratings
                    batting_order = []
                    for player in players:
                        # Determine color based on rating
                        if player['rating'] >= 80:
                            rating_display = f"🟢 {player['rating']:.1f}"
                        elif player['rating'] >= 65:
                            rating_display = f"🟡 {player['rating']:.1f}"
                        else:
                            rating_display = f"🔴 {player['rating']:.1f}"
                        
                        batting_order.append({
                            "Pos": player['position'],
                            "Player": player['name'],
                            "Role": player['role'].capitalize(),
                            "Type": player['player_type'].capitalize(),
                            "Rating": rating_display,
                            "Stats": f"{player['stats_score']:.0f}",
                            "Impact": f"{player['impact_score']:.0f}",
                            "Legacy": f"{player['legacy_score']:.0f}"
                        })
                    
                    df = pd.DataFrame(batting_order)
                    st.dataframe(df, use_container_width=True)
                    
                    # Team summary stats
                    avg_rating = sum(p['rating'] for p in players) / 11
                    st.caption(f"📊 Team Average Rating: **{avg_rating:.1f}/100** | 🟢 ≥80 | 🟡 65-79 | 🔴 <65")
    
    # Check if all teams are complete
    all_complete = False
    if len(st.session_state.teams) == st.session_state.num_teams:
        all_complete = all(len(players) == 11 for players in st.session_state.teams.values())
    
    if all_complete:
        if st.button("🏆 Rank Teams", type="primary", use_container_width=True):
            with st.spinner("🔄 Analyzing teams with detailed metrics..."):
                try:
                    teams_for_ranking = {}
                    for team_name, players in st.session_state.teams.items():
                        teams_for_ranking[team_name] = [
                            {'name': p['name'], 'position': p['position'], 'role': p['role']}
                            for p in players
                        ]
                    
                    ranked_df, explanations = ranker.rank_teams_with_explanations(teams_for_ranking)
                    
                    st.session_state.ranked_df = ranked_df
                    st.session_state.explanations = explanations
                    st.session_state.rankings_computed = True
                    
                except Exception as e:
                    st.error(f"Error during ranking: {e}")
        
        if st.session_state.rankings_computed and st.session_state.ranked_df is not None:
            ranked_df = st.session_state.ranked_df
            explanations = st.session_state.explanations
            
            st.success("✅ Rankings Complete!")
            
            for idx, row in ranked_df.iterrows():
                rank = idx + 1
                team_name = row['team_name']
                
                with st.expander(f"{'🏆' if rank == 1 else '📌'} #{rank}: {team_name} - {row['team_score']:.1f}/100", expanded=(rank == 1)):
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        st.metric("Team Score", f"{row['team_score']:.1f}")
                    with col_b:
                        st.metric("Avg Player Rating", f"{row['avg_player_rating']:.1f}")
                    with col_c:
                        st.metric("Balance Score", f"{row['balance_score']:.1f}")
                    with col_d:
                        if row['synergy_penalty'] > 0:
                            st.metric("Penalty", f"-{row['synergy_penalty']:.1f}", delta="⚠️")
                        else:
                            st.metric("Synergy", "Good", delta="✓")
                    
                    # Show player ratings for this team
                    if team_name in st.session_state.teams_with_ratings:
                        st.markdown("**📋 Player Ratings in this Team:**")
                        players = st.session_state.teams_with_ratings[team_name]
                        rating_cols = st.columns(11)
                        for i, player in enumerate(players):
                            with rating_cols[i % 11]:
                                color = "🟢" if player['rating'] >= 80 else "🟡" if player['rating'] >= 65 else "🔴"
                                st.metric(f"{i+1}", f"{color} {player['rating']:.0f}", help=player['name'])
                    
                    st.markdown("---")
                    st.text(explanations.get(team_name, "Detailed explanation not available"))
            
            winner = ranked_df.iloc[0]
            st.balloons()
            st.success(f"🏆 WINNER: **{winner['team_name']}** with {winner['team_score']:.1f}/100!")
            
            st.subheader("📊 Head-to-Head Comparison")
            chart_data = pd.DataFrame({
                'Team': ranked_df['team_name'],
                'Overall Score': ranked_df['team_score'],
                'Player Rating': ranked_df['avg_player_rating'],
                'Balance': ranked_df['balance_score']
            })
            st.bar_chart(chart_data.set_index('Team'))
            
            if st.button("🔄 Start Over", use_container_width=True):
                st.session_state.rankings_computed = False
                st.session_state.ranked_df = None
                st.session_state.explanations = None
                st.rerun()
    
    elif len(st.session_state.teams) == st.session_state.num_teams:
        incomplete_teams = [name for name, players in st.session_state.teams.items() if len(players) != 11]
        if incomplete_teams:
            st.warning(f"⚠️ Complete team selection for: {', '.join(incomplete_teams)}")
    else:
        st.info(f"👈 Configure {st.session_state.num_teams - len(st.session_state.teams)} more team(s)")

with col2:
    st.subheader("ℹ️ How Rankings Work")
    st.markdown("""
    **Input Methods:** Dropdown or Bulk Copy/Paste
    
    **Rating Colors:**
    - 🟢 **80+** : Elite player
    - 🟡 **65-79** : Good player  
    - 🔴 **<65** : Needs improvement
    
    **Ranking Components:**
    - Stats Score (30%)
    - Impact Score (25%)
    - Position Fit (15%)
    - Legacy Score (20%)
    - Versatility (10%)
    
    **What We Analyze:**
    - 🏏 Attacking batsmen (SR > 140)
    - 💪 Power hitters (SR > 160)
    - ⚠️ Anchor batsmen (SR < 135)
    - ⭐ Clutch players
    - 🎯 Wicket-taking bowlers
    - 💰 Economical bowlers
    """)

st.markdown("---")
st.caption(f"🏏 IPL Team Ranker | Powered by IPL dataset ({len(ALL_PLAYERS)} players, 2008-2025) | 🟢 Elite 🟡 Good 🔴 Needs Improvement")