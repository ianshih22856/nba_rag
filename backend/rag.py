import os
import json
import sqlalchemy as sa
from sqlalchemy import text
from backend.config import DB_DSN, EMBED_MODEL, LLM_MODEL
from backend.utils import ollama_embed, ollama_generate

BASE_DIR = os.path.dirname(__file__)
QUESTIONS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "questions.json"))
ANSWERS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "answers.json"))
TEMPLATE_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "answers_template.json"))


# def retrieve(cx, qvec, k=5):
#     sql = (
#        "SELECT game_id, game_timestamp, home_team_id, away_team_id, home_points, away_points, "
#         "1 - (embedding <=> (:q)::vector) AS score FROM game_details ORDER BY embedding <-> (:q)::vector LIMIT :k"
#     )
#     return cx.execute(text(sql), {"q": qvec, "k": k}).mappings().all()


# def build_context(rows):
#     return "\n".join(
#         [
#             f"{r['game_id']} {r['game_timestamp']} {r['home_team_id']} vs {r['away_team_id']} {r['home_points']}-{r['away_points']}"
#             for r in rows
#         ]
#     )

def retrieve(cx, qvec, k=10):  # Increase k for better coverage
    sql = """
    SELECT gd.game_id, gd.game_timestamp, gd.home_team_id, gd.away_team_id, 
           gd.home_points, gd.away_points, gd.winning_team_id,
           ht.name as home_team_name, at.name as away_team_name, wt.name as winning_team_name
    FROM game_details gd
    LEFT JOIN teams ht ON gd.home_team_id = ht.team_id
    LEFT JOIN teams at ON gd.away_team_id = at.team_id
    LEFT JOIN teams wt ON gd.winning_team_id = wt.team_id
    ORDER BY gd.embedding <-> (:q)::vector LIMIT :k
    """
    return cx.execute(text(sql), {"q": qvec, "k": k}).mappings().all()

# def simple_retrieve(cx, qvec, k=5):
#     """Simple retrieve function for server.py that handles vector casting"""
#     sql = """
#     SELECT game_id, game_timestamp, home_team_id, away_team_id, home_points, away_points
#     FROM game_details 
#     ORDER BY embedding <-> (:q)::vector LIMIT :k
#     """
#     return cx.execute(text(sql), {"q": qvec, "k": k}).mappings().all()

def get_player_team(cx, player_name):
    """Get team name for a specific player"""
    sql = """
    SELECT DISTINCT t.name as team_name, t.city as team_city, t.abbreviation as team_abbrev
    FROM players p
    JOIN teams t ON p.team_id = t.team_id
    WHERE LOWER(p.first_name || ' ' || p.last_name) LIKE LOWER(:player_name)
    LIMIT 1
    """
    result = cx.execute(text(sql), {"player_name": f"%{player_name}%"}).mappings().first()
    return result if result else None

def get_team_variations(team_info):
    """Get all variations of a team name for matching"""
    if not team_info:
        return []
    
    variations = [team_info['team_name']]
    if team_info['team_city']:
        variations.append(team_info['team_city'])
    if team_info['team_abbrev']:
        variations.append(team_info['team_abbrev'])
    
    return variations

def new_retrieve(cx, qvec, question, k=5):
    rows = retrieve(cx, qvec, k)
    
    import re
    potential_players = re.findall(r'[A-Z][a-z]+ [A-Z][a-z]+', question)
    
    additional_rows = []
    for player_name in potential_players:
        if len(player_name.split()) == 2:
            team_info = get_player_team(cx, player_name)
            if team_info:
                team_variations = get_team_variations(team_info)
                
                season_match = re.search(r'(20\d{2})', question)
                season = int(season_match.group(1)) if season_match else None
                
                team_conditions = []
                params = {}
                for i, variation in enumerate(team_variations):
                    team_conditions.append(f"(ht.name = :team{i} OR ht.city = :team{i} OR ht.abbreviation = :team{i} OR at.name = :team{i} OR at.city = :team{i} OR at.abbreviation = :team{i})")
                    params[f"team{i}"] = variation
                
                team_sql = f"""
                SELECT gd.game_id, gd.game_timestamp, gd.home_team_id, gd.away_team_id, 
                       gd.home_points, gd.away_points, gd.winning_team_id,
                       ht.name as home_team_name, at.name as away_team_name, wt.name as winning_team_name
                FROM game_details gd
                LEFT JOIN teams ht ON gd.home_team_id = ht.team_id
                LEFT JOIN teams at ON gd.away_team_id = at.team_id
                LEFT JOIN teams wt ON gd.winning_team_id = wt.team_id
                WHERE ({' OR '.join(team_conditions)})
                """
                
                if season:
                    team_sql += " AND gd.season = :season"
                    params["season"] = season
                
                team_sql += " ORDER BY gd.game_timestamp LIMIT 5"
                
                team_rows = cx.execute(text(team_sql), params).mappings().all()
                additional_rows.extend(team_rows)
    
    if additional_rows:
        seen_games = set()
        combined_rows = []
        
        for row in additional_rows:
            if row['game_id'] not in seen_games:
                combined_rows.append(row)
                seen_games.add(row['game_id'])
        
        for row in rows:
            if row['game_id'] not in seen_games and len(combined_rows) < k:
                combined_rows.append(row)
                seen_games.add(row['game_id'])
        
        return combined_rows
    
    return rows

def get_player_stats(cx, game_ids, player_name=None):
    if not game_ids:
        return []
    placeholders = ','.join([f':id{i}' for i in range(len(game_ids))])
    
    sql = f"""
    SELECT pbs.game_id, p.first_name, p.last_name, pbs.points, pbs.assists, 
           (pbs.defensive_reb + pbs.offensive_reb) as rebounds
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    WHERE pbs.game_id IN ({placeholders})
    """
    
    params = {f'id{i}': gid for i, gid in enumerate(game_ids)}
    
    if player_name:
        sql += " AND LOWER(p.first_name || ' ' || p.last_name) LIKE LOWER(:player_name)"
        params['player_name'] = f"%{player_name}%"
    
    sql += " ORDER BY pbs.points DESC"
    
    return cx.execute(text(sql), params).mappings().all()

def build_context(rows, player_stats=None):
    context = []
    for r in rows:
        winner = r.get('winning_team_name', 'Unknown')
        final_score = f"{r['away_points']}-{r['home_points']}"
        game_line = f"Game {r['game_id']} on {r['game_timestamp']}: {r['away_team_name']} {r['away_points']} at {r['home_team_name']} {r['home_points']} (Winner: {winner}, Final Score: {final_score})"
        context.append(game_line)
        
        if player_stats:
            game_players = [p for p in player_stats if p['game_id'] == r['game_id']]
            for p in game_players:
                context.append(f"  {p['first_name']} {p['last_name']}: {p['points']} pts, {p['rebounds']} reb, {p['assists']} ast")
    
    return "\n".join(context)


def get_context_and_rows(cx, qvec, question, k=5):
    """Get both context and rows for server.py"""
    rows = new_retrieve(cx, qvec, question, k)
    
    player_stats = None
    
    if any(word in question.lower() for word in ['scorer', 'points', 'triple', 'rebounds', 'assists', 'player', 'score', 'stats', 'statline']):
        game_ids = [r['game_id'] for r in rows]
        player_stats = get_player_stats(cx, game_ids)
    
    context = build_context(rows, player_stats)
    return context, rows



def answer(q, rows, player_stats=None):
    question = q["question"]
    return_format = q["return"]
    question_id = q["id"]
    
    ctx = build_context(rows, player_stats)
    
    example_format = {"id": str(question_id)}
    for key, value in return_format.items():
        if key == "evidence":
            example_format["evidence"] = [{"table": "game_details", "id": "0"}]
        elif value == "int":
            example_format[key] = "0"
        elif value == "str":
            example_format[key] = ""
    
    print("q_id:", question_id, ". q:", question)
    
    prompt = f"""Answer this NBA question using the provided context. Return ONLY valid JSON.

Format: {json.dumps(example_format)}

IMPORTANT:
- Question ID must be {question_id}
- Use ONLY the FIRST game in the context as your data source
- For player questions: Look at ALL player stats for the first game only
- For leading scorer: Find player with HIGHEST points in the first game
- For triple-double: Find player with 10+ points, 10+ rebounds, 10+ assists in first game
- For specific player: Find that exact player's stats in the first game
- Use exact player names as shown in context (e.g., "Anthony Davis", "Nikola Jokic")
- For scores: Use format "113-105" (away-home)
- Use the first game's game_id for evidence

Step-by-step:
1. Identify the FIRST game in context
2. Look at ONLY that game's player stats
3. Find the answer from those stats
4. Use that game's ID for evidence

Context:
{ctx}

Question: {question}
JSON:"""
    
    return ollama_generate(LLM_MODEL, prompt)




if __name__ == "__main__":
    eng = sa.create_engine(DB_DSN)
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        qs = json.load(f)
    outs = []
    with eng.begin() as cx:
        for q in qs:
            qvec = ollama_embed(EMBED_MODEL, q["question"])
            rows = new_retrieve(cx, qvec, q["question"], 10)
            
            print(f"\nRetrieved games for Q{q['id']}:")
            for i, r in enumerate(rows):
                print(f"  {i+1}. Game {r['game_id']} on {r['game_timestamp']}: {r['away_team_name']} {r['away_points']} vs {r['home_team_name']} {r['home_points']}")
            
            # Get player stats for player questions
            game_ids = [r['game_id'] for r in rows]
            player_stats = None
            if any(key in q['return'] for key in ['player_name', 'rebounds', 'assists']):
                # Extract player name from question
                import re
                player_names = re.findall(r'[A-Z][a-z]+ [A-Z][a-z]+', q['question'])
                target_player = player_names[0] if player_names else None
                
                print(f"Question {q['id']}: {q['question']}")
                print(f"Extracted player names: {player_names}")
                print(f"Target player: {target_player}")
                
                # Always get all player stats for the retrieved games
                player_stats = get_player_stats(cx, game_ids)
                print(f"Player stats found: {len(player_stats)} entries")
                
                # If specific player mentioned, also try to get their stats
                if target_player:
                    target_stats = get_player_stats(cx, game_ids, target_player)
                    print(f"Target player stats: {len(target_stats)} entries")
                    if target_stats:
                        player_stats = target_stats + [p for p in player_stats if p not in target_stats]
                
                for p in player_stats[:10]:
                    print(f"  {p['first_name']} {p['last_name']}: {p['points']} pts, {p['rebounds']} reb, {p['assists']} ast (Game {p['game_id']})")
            
            ans = answer(q, rows, player_stats)
            print("ans: ", ans)
            outs.append({
                "answer": ans,
                "evidence": [{"table": "game_details", "id": int(r["game_id"])} for r in rows],
            })
    with open(ANSWERS_PATH, "w", encoding="utf-8") as f:
        json.dump(outs, f, ensure_ascii=False, indent=2)
