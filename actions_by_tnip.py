from kloppy import skillcorner
import numpy as np
import pandas as pd
import requests
from pathlib import Path

BASE = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"

#distance from ball to be considered "near"
KEY_DIST = 15
#for each frame, check this many seconds before and after for nip status to count frame as nip
WINDOW_S = 1.5

POSITIVE = ["direct_regain", "direct_disruption", "indirect_regain", "indirect_disruption"]
DIRECT = ["direct_regain", "direct_disruption"]
ALL = POSITIVE + ["def_actions", "dir_def_actions", "fouls", "beaten_poss", "beaten_mov", "beaten", "def_mistakes"]

# --- access match ids and data ---

matches_raw = requests.get(f"{BASE}/matches.json").json()
matches = pd.json_normalize(matches_raw)

MATCH_IDS = matches["id"].tolist()

def match_urls(match_id):
    m = f"{BASE}/matches/{match_id}/{match_id}"
    return {
        "match":    f"{m}_match.json",
        "events":   f"{m}_dynamic_events.csv",
        #"phases":   f"{m}_phases_of_play.csv",
        #"tracking": f"https://github.com/SkillCorner/opendata/raw/master/data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl",
    }

# --- compute metrics ---

#import and reshape tracking data
def import_tracking(match_id):
	dataset = skillcorner.load_open_data(match_id=match_id, coordinates="skillcorner")
	meta = dataset.metadata
	df = dataset.to_df()
	fps = meta.frame_rate
	date = meta.date
	players = players = pd.DataFrame([{"player_id": p.player_id,
                         "name": p.name,
						 "no": p.jersey_no,
						 "position": str(p.starting_position),
						 "position_group": str(p.starting_position.position_group),
						 "team_id": team.team_id, 
						 "team": team.name,
						 "home_away": team.ground.value}
						for team in meta.teams 
                        for p in team.players])
	base_cols = ["frame_id", "period_id", "ball_x", "ball_y", "ball_z", "ball_owning_team_id"]
	rows = []

	#collect all frames for each player
	for id in players.player_id:
		xcol, ycol = f"{id}_x", f"{id}_y"
		if xcol not in df.columns:
			continue
		row = df[base_cols].copy()
		row["player_id"] = id
		row["x"] = df[xcol]
		row["y"] = df[ycol]
		rows.append(row)
	t = pd.concat(rows, ignore_index=True)
	t = t.rename(columns={"frame_id": "frame"})

	#remove empty rows (e.g. frames before a subsitute came on)
	t = t.dropna(subset=["x", "y"])

	#join with players
	t = t.merge(players[["player_id", "name", "team_id", "team", "position", "position_group"]], on = "player_id", how = "left")
	return t, players, fps, date

#compute tnip and tnip near values
def compute_tnip(t, fps):
	w = int(WINDOW_S * fps) 

	#for each player, xy distance to ball
	t["dist_to_ball"] = np.hypot(t.x - t.ball_x, t.y - t.ball_y)

	#a ball is "near" (i.e. in range for a defender to be responsible) if the distance to ball is <= KEY_DIST
	#and the height of the ball is <= 2.5 meters
	t["near_ball"] = ((t.dist_to_ball <= KEY_DIST) 
					& (t.ball_z <= 2.5))

	#when opposition is in possession
	t["opp_in_poss"] = (
		t.ball_owning_team_id.notna()
		& (t.ball_owning_team_id != t.team_id)
	)
	#when no one is in possession
	t["loose_ball"] = t.ball_owning_team_id.isna()

	#frames we want to count (ie frames when a defender is responsible when the ball is nearby)
	t["active_ball_nip"] = (t.ball_owning_team_id != t.team_id)

	#we count frames where active_ball_nip occured within a 3 sec window (1.5 before and after)
	#to account for how "in possession" is counted between event and tracking
	team_frames = t[["frame", "team_id", "active_ball_nip"]].drop_duplicates(["frame", "team_id"])
	parts = []
	for team_id, g in team_frames.groupby("team_id"):
		s = g.set_index("frame").active_ball_nip.astype(int)
		full = s.reindex(range(s.index.min(), s.index.max() + 1), fill_value=0)
		widened = full.rolling(2 * w + 1, center=True, min_periods=1).max().astype(bool)
		parts.append(pd.DataFrame({"frame": widened.index, "team_id": team_id,
								"active_ball_nip_win": widened.values}))

	win = pd.concat(parts, ignore_index=True)
	t = t.merge(win, on=["frame", "team_id"], how="left")

	t["near_active_ball_nip"] = t.active_ball_nip_win & t.near_ball
	return t

#aggregate tnip columns
def aggregate_tnip(t, fps):
	aggregate = t.groupby(["player_id", "name", "team", "position", "position_group"], as_index=False
                ).agg(frames_total=("frame", "size"),
                  frames_active_ball_nip_win=("active_ball_nip_win", "sum"),
                  frames_nearby_active_nip=("near_active_ball_nip", "sum"))

	cols = ["total", "active_ball_nip_win", "nearby_active_nip"]
	for col in cols:
		aggregate[f"min_{col}"] = (aggregate[f"frames_{col}"] / fps) / 60

	return aggregate

#count defensive actions and mistakes by player
def count_def_actions(match_id):
	ev = pd.read_csv(match_urls(match_id)["events"])

	obe = ev[ev.event_type == "on_ball_engagement"].copy()
	obe["player_id"] = obe.player_id.astype(str)

	actions = obe[obe.end_type.isin(POSITIVE)]
	#count positive actions
	counts = (pd.crosstab(actions.player_id, actions.end_type)
				.reindex(columns=POSITIVE, fill_value=0))
	counts["def_actions"] = counts[POSITIVE].sum(axis=1)
	counts["dir_def_actions"] = counts[DIRECT].sum(axis=1)

	#fouls and beaten_by dont collide so we can combine them
	#print(obe[((obe.beaten_by_movement == True) | (obe.beaten_by_possession == True)) & (obe.end_type == "foul_committed")])

	#count negative actions
	beaten_poss = obe[obe.beaten_by_possession == True].groupby("player_id").size().rename("beaten_poss")
	beaten_mov = obe[obe.beaten_by_movement == True].groupby("player_id").size().rename("beaten_mov")
	fouls = obe[obe.end_type == "foul_committed"].groupby("player_id").size().rename("fouls")

	#join everything
	counts = counts.join(fouls, how="outer").fillna(0).astype(int)
	counts = counts.join(beaten_mov, how="outer").fillna(0).astype(int)
	counts = counts.join(beaten_poss,how="outer").fillna(0).astype(int)
	counts["beaten"] = counts["beaten_mov"] + counts["beaten_poss"]
	counts["def_mistakes"] = counts["beaten"] + counts["fouls"]
	counts.sort_values("def_actions", ascending=False).head(10)
	return counts

#compute p10tnip for each action
def compute_actions_ptnip(match_id):
	t, players, fps, date = import_tracking(match_id)
	t = compute_tnip(t, fps)
	aggregate = aggregate_tnip(t, fps)
	counts = count_def_actions(match_id)
	summary = (aggregate.merge(counts, on="player_id", how="left"))

	count_cols = ALL
	summary[count_cols] = summary[count_cols].fillna(0).astype(int)

	#compute actions per 10 minutes (nearby) active ball not in possession
	for col in count_cols:
		summary[f"{col}_p10tnip_near"] = summary[col] / summary.min_nearby_active_nip * 10
		summary[f"{col}_p10tnip"] = summary[col] / summary.min_active_ball_nip_win * 10
	#summary[summary["position_group"] == "Defender"].sort_values(by = "def_actions_p10tnip_near", ascending=False)
	return summary

# --- aggregate across availible matches ---
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)

#cache match info so we don't have to reload the event data
#clear cached data if you change KEY_DIST or WINDOW_S
def get_summary(match_id):
    path = CACHE / f"summary_{match_id}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    s = compute_actions_ptnip(match_id)
    s.to_parquet(path)
    return s

all_matches = pd.concat([get_summary(m) for m in MATCH_IDS], ignore_index=True)

#aggregate season data
def aggregate_season():
	cols = ALL + ["min_nearby_active_nip", "min_active_ball_nip_win"]
	season = all_matches.groupby(["player_id", "name","team"], as_index=False)[cols].sum()
	for a in ALL:
		season[f"{a}_p10tnip_near"] = season[a] / season.min_nearby_active_nip * 10
		season[f"{a}_p10tnip"] = season[a] / season.min_active_ball_nip_win * 10
	return season

#aggregate_season().to_csv("p10tnip_season.csv", index=False)

# --- isolate match data to analyze the metric ---
def find_match_diff(match_id):
	t, players, fps, date = import_tracking(match_id)
	summary = get_summary(match_id)
	#take the top 4 defenders with most minutes for each team
	top = (summary[summary["position_group"] == "Defender"]
		.sort_values("min_total", ascending = False)
		.groupby("team")
		.head(4))
	num_cols = top.select_dtypes(include='number').columns

	#add up the totals of each metric for each team and subtract (home - away)
	top = top.groupby("team")[num_cols].sum()
	top = top.merge(players[["team", "home_away"]].drop_duplicates(), on = "team", how = "left")

	home = top[top["home_away"] == "home"].reset_index(drop = True)
	away = top[top["home_away"] == "away"].reset_index(drop = True)

	match_diff = (home[num_cols] - away[num_cols]).add_suffix("_diff")
	match_diff.insert(0, "match_id", match_id)
	match_diff.insert(0, "match_date", date)
	match_diff.insert(0, "match_name", home["team"] + " - " + away["team"])
	return match_diff

match_diffs = pd.concat([find_match_diff(m) for m in MATCH_IDS], ignore_index=True)
match_diffs.to_csv("p10tnip_by_match.csv", index=False)
