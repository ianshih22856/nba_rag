import pandas as pd
import sqlalchemy as sa
from sqlalchemy import text
from backend.config import DB_DSN, EMBED_MODEL
from backend.utils import ollama_embed

# Example of a row embedding for the game_details table
# TODO: Customize this
def row_text(r):
    ts = pd.to_datetime(r.game_timestamp, utc=True)
    date = ts.strftime('%Y-%m-%d')
    month_day = ts.strftime('%B %d')
    alt_date = ts.strftime('%m/%d/%Y')
    
    home_team = r.get('home_team_name', f"team_{r.home_team_id}")
    away_team = r.get('away_team_name', f"team_{r.away_team_id}")
    home_city = r.get('home_team_city', '')
    away_city = r.get('away_team_city', '')
    home_abbrev = r.get('home_team_abbrev', '')
    away_abbrev = r.get('away_team_abbrev', '')
    
    home_aliases = f"{home_city} {home_abbrev}".strip()
    away_aliases = f"{away_city} {away_abbrev}".strip()
    
    if r.home_points > r.away_points:
        winning_team = home_team
        victory_desc = f"{home_team} {r.home_points}-{r.away_points} victory over {away_team}"
    else:
        winning_team = away_team
        victory_desc = f"{away_team} {r.away_points}-{r.home_points} victory over {home_team}"
    
    special_date = ""
    if ts.month == 12 and ts.day == 25:
        special_date = "Christmas Day"
    elif ts.month == 12 and ts.day == 31:
        special_date = "New Year's Eve"
    
    return (
        f"NBA game {date} {alt_date} {month_day} {special_date} "
        f"{away_team} {away_aliases} at {home_team} {home_aliases} "
        f"final score {away_team} {r.away_points} {home_team} {r.home_points} "
        f"{victory_desc} winner {winning_team} season {r.season}"
    )

def main():
    print("Starting Embedding Process")
    eng = sa.create_engine(DB_DSN)
    with eng.begin() as cx:
        cx.execute(text('ALTER DATABASE nba REFRESH COLLATION VERSION'))
        # TODO: Try with different embeddings, feel free to try different index type/distance functions as well
        cx.execute(text("ALTER TABLE IF EXISTS game_details ADD COLUMN IF NOT EXISTS embedding vector(768);"))
        cx.execute(text("CREATE INDEX IF NOT EXISTS idx_game_details_embedding ON game_details USING hnsw (embedding vector_cosine_ops);"))
        df = pd.read_sql("""
    SELECT gd.game_id, gd.season, gd.game_timestamp, gd.home_team_id, gd.away_team_id, 
           gd.home_points, gd.away_points, gd.winning_team_id,
           ht.name as home_team_name, at.name as away_team_name, wt.name as winning_team_name,
           ht.city as home_team_city, at.city as away_team_city,
           ht.abbreviation as home_team_abbrev, at.abbreviation as away_team_abbrev
    FROM game_details gd
    LEFT JOIN teams ht ON gd.home_team_id = ht.team_id
    LEFT JOIN teams at ON gd.away_team_id = at.team_id
    LEFT JOIN teams wt ON gd.winning_team_id = wt.team_id
    ORDER BY gd.game_timestamp DESC, gd.game_id DESC
""", cx)

        for _, r in df.iterrows():
            vec = ollama_embed(EMBED_MODEL, row_text(r))
            cx.execute(text("UPDATE game_details SET embedding = :v WHERE game_id = :gid"), {"v": vec, "gid": int(r.game_id)})
    print(f"Finished Embeddings: {len(df)} Rows Updated")


if __name__ == "__main__":
    
    main()
