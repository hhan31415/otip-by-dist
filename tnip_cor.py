import numpy as np
import pandas as pd

a_league_stats = pd.read_csv("data/a_league_season_2024-2025_stats.csv")
match_stats = pd.read_csv("p10tnip_by_match.csv")

wide = a_league_stats.pivot(index=["match_id","date"], columns="side", values=["team", "expected_goals_xg"])
wide.columns = [f"{side}_{col}" for col, side in wide.columns]
wide = wide.reset_index()
wide["home_xg_diff"] = wide["home_expected_goals_xg"] - wide["away_expected_goals_xg"]

wide.to_csv("a_league_xgdiff.csv")