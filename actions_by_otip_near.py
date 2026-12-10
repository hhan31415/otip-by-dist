from kloppy import skillcorner
import numpy as np
import pandas as pd
import requests
from pathlib import Path

BASE = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"

#distance from ball to be considered "near"
KEY_DIST = 10
#for each frame, check this many seconds before and after for opponent-in-possession status to count frame as otip
WINDOW_S = 1.5

#positive obe end types
OBE_POSITIVE = ["direct_regain", "direct_disruption", "indirect_regain", "indirect_disruption"]
#all positive actions summed into def_actions (obe + interceptions not already credited to an obe)
POSITIVE = OBE_POSITIVE + ["interceptions_not_obe"]
DIRECT = ["direct_regain", "direct_disruption"]
INDIRECT = ["indirect_regain", "indirect_disruption"]
REGAIN = ["direct_regain", "indirect_regain"]
DISRUPTION = ["direct_disruption", "indirect_disruption"]
#player_possession start types that count as an interception
INTERCEPT_STARTS = ["pass_interception", "throw_in_interception", "goal_kick_interception",
					"free_kick_interception", "corner_interception"]
#obe outcome attributes (counted separately, not part of def_actions)
DANGER = ["stop_possession_danger", "reduce_possession_danger", "force_backward"]
#max seconds between an obe ending and the same player's possession starting for them to be the same action
LINK_S = 10
#dynamic events frame rate
EVENT_FPS = 10
ALL = POSITIVE + ["def_actions", "dir_def_actions", "ind_def_actions", "regains", "disruptions", "fouls", "beaten_poss", "beaten_mov", "beaten", "def_mistakes",
				  "interceptions", "recoveries", "recoveries_not_obe"] + DANGER
ID_ALIASES = {"972981": "973077"}   # SkillCorner duplicate: M. Ghossaini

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

	t["player_id"] = t.player_id.replace(ID_ALIASES)

	#remove empty rows (e.g. frames before a subsitute came on)
	t = t.dropna(subset=["x", "y"])

	#join with players
	t = t.merge(players[["player_id", "name", "team_id", "team", "position", "position_group"]], on = "player_id", how = "left")
	return t, players, fps, date

#compute otip and otip near values
def compute_otip(t, fps):
	w = int(WINDOW_S * fps) 

	#for each player, xy distance to ball
	t["dist_to_ball"] = np.hypot(t.x - t.ball_x, t.y - t.ball_y)

	#a ball is "near" (i.e. in range for a defender to be responsible) if the distance to ball is <= KEY_DIST
	#and the height of the ball is <= 2.5 meters
	t["near_ball"] = ((t.dist_to_ball <= KEY_DIST) 
					& (t.ball_z <= 2.5))

	#skillcorner only leaves possession empty during stoppages (contested moments are assigned to a team),
	#so frames with no owning team are dead ball and are excluded
	t["ball_alive"] = t.ball_owning_team_id.notna()

	#when opposition is in possession
	t["opp_in_poss"] = t.ball_alive & (t.ball_owning_team_id != t.team_id)

	#we count frames where opp_in_poss occured within a 3 sec window (1.5 before and after)
	#to account for how "in possession" is counted between event and tracking
	team_frames = t[["frame", "team_id", "opp_in_poss"]].drop_duplicates(["frame", "team_id"])
	parts = []
	for team_id, g in team_frames.groupby("team_id"):
		s = g.set_index("frame").opp_in_poss.astype(int)
		full = s.reindex(range(s.index.min(), s.index.max() + 1), fill_value=0)
		widened = full.rolling(2 * w + 1, center=True, min_periods=1).max().astype(bool)
		parts.append(pd.DataFrame({"frame": widened.index, "team_id": team_id,
								"opp_in_poss_win": widened.values}))

	win = pd.concat(parts, ignore_index=True)
	t = t.merge(win, on=["frame", "team_id"], how="left")

	#frames we want to count: opponent in possession (with window), ball alive (applied after the
	#window so it doesn't reach into stoppages), and for otip_near, the ball nearby
	t["otip"] = t.opp_in_poss_win & t.ball_alive
	t["otip_near"] = t.otip & t.near_ball
	return t

#aggregate otip columns
def aggregate_otip(t, fps):
	aggregate = t.groupby(["player_id", "name", "team", "position", "position_group"], as_index=False
                ).agg(frames_total=("frame", "size"),
                  frames_otip=("otip", "sum"),
                  frames_otip_near=("otip_near", "sum"))

	cols = ["total", "otip", "otip_near"]
	for col in cols:
		aggregate[f"min_{col}"] = (aggregate[f"frames_{col}"] / fps) / 60

	return aggregate

#event_ids of possessions already credited to an obe, i.e. the same player's next possession
#after one of their positive obes, within LINK_S seconds, with no teammate possession in between
#(e.g. a direct_regain followed by that player's recovery is one action, not two)
def linked_obe_possessions(ev):
	pp = ev[ev.event_type == "player_possession"].sort_values(["period", "frame_start"])
	obe = ev[(ev.event_type == "on_ball_engagement") & ev.end_type.isin(OBE_POSITIVE)]
	linked = set()
	for _, o in obe.iterrows():
		nxt = pp[(pp.period == o.period) & (pp.frame_start >= o.frame_start)]
		own = nxt[nxt.player_id == o.player_id]
		if own.empty:
			continue
		p = own.iloc[0]
		gap_s = (p.frame_start - o.frame_end) / EVENT_FPS
		teammate_between = ((nxt.frame_start < p.frame_start) & (nxt.team_id == o.team_id)).any()
		if gap_s <= LINK_S and not teammate_between:
			linked.add(p.event_id)
	return linked

#count defensive actions and mistakes by player
def count_def_actions(match_id):
	ev = pd.read_csv(match_urls(match_id)["events"], low_memory=False).copy()
	ev["player_id"] = ev.player_id.astype("Int64").astype(str).replace(ID_ALIASES)

	obe = ev[ev.event_type == "on_ball_engagement"].copy()
	obe["player_id"] = obe.player_id.astype(str)

	#interceptions and recoveries come from player_possession start types
	pp = ev[ev.event_type == "player_possession"]
	linked = linked_obe_possessions(ev)
	inter = pp[pp.start_type.isin(INTERCEPT_STARTS)]
	rec = pp[pp.start_type == "recovery"]
	interceptions = inter.groupby("player_id").size().rename("interceptions")
	interceptions_not_obe = inter[~inter.event_id.isin(linked)].groupby("player_id").size().rename("interceptions_not_obe")
	recoveries = rec.groupby("player_id").size().rename("recoveries")
	recoveries_not_obe = rec[~rec.event_id.isin(linked)].groupby("player_id").size().rename("recoveries_not_obe")

	actions = obe[obe.end_type.isin(OBE_POSITIVE)]
	#count positive actions
	counts = (pd.crosstab(actions.player_id, actions.end_type)
				.reindex(columns=OBE_POSITIVE, fill_value=0))
	counts = counts.join(interceptions_not_obe, how="outer").fillna(0).astype(int)
	counts["def_actions"] = counts[POSITIVE].sum(axis=1)
	counts["dir_def_actions"] = counts[DIRECT].sum(axis=1)
	counts["ind_def_actions"] = counts[INDIRECT].sum(axis=1)
	counts["disruptions"] = counts[DISRUPTION].sum(axis=1)
	counts["regains"] = counts[REGAIN].sum(axis=1)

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

	#obe outcome attributes, interceptions, and recoveries (separate columns, not in def_actions)
	for c in DANGER:
		counts = counts.join(obe[obe[c] == True].groupby("player_id").size().rename(c), how="outer")
	for s in [interceptions, recoveries, recoveries_not_obe]:
		counts = counts.join(s, how="outer")
	counts = counts.fillna(0).astype(int)
	return counts

#compute p10otip for each action
def compute_actions_potip(match_id):
	t, players, fps, date = import_tracking(match_id)
	t = compute_otip(t, fps)
	aggregate = aggregate_otip(t, fps)
	counts = count_def_actions(match_id)
	summary = (aggregate.merge(counts, on="player_id", how="left"))

	count_cols = ALL
	summary[count_cols] = summary[count_cols].fillna(0).astype(int)

	#compute actions per 10 minutes of otip (near)
	for col in count_cols:
		summary[f"{col}_p10otip_near"] = summary[col] / summary.min_otip_near * 10
		summary[f"{col}_p10otip"] = summary[col] / summary.min_otip * 10
		summary[f"{col}_p90"] = summary[col] / summary.min_total * 90
	#summary[summary["position_group"] == "Defender"].sort_values(by = "def_actions_p10otip_near", ascending=False)
	return summary

# --- aggregate across availible matches ---
def match_csvs():
	for m in MATCH_IDS:
		compute_actions_potip(m).to_csv(f"match_output/{m}_otip.csv")
#uncomment this if you want to recompute the match csvs (takes a while)
match_csvs()

all_matches = pd.concat([pd.read_csv(f"match_output/{m}_otip.csv") for m in MATCH_IDS], ignore_index=True)

#aggregate season data
def most_common(df, col):
    return (df.groupby(["player_id", col])
              .size()
              .sort_values(ascending=False)
              .reset_index()
              .drop_duplicates("player_id")
              .set_index("player_id")[col])

def aggregate_season():
	cols = ALL + ["min_otip_near", "min_otip", "min_total"]
	season = all_matches.groupby(["player_id", "name","team"], as_index=False)[cols].sum()
	for a in ALL:
		season[f"{a}_p10otip_near"] = season[a] / season.min_otip_near * 10
		season[f"{a}_p10otip"] = season[a] / season.min_otip * 10
		season[f"{a}_p90"] = season[a] / season.min_total * 90
	for col in ["position_group", "position"]:
		season[col] = season.player_id.map(most_common(all_matches, col))
	return season

aggregate_season().to_csv("p10otip_season.csv", index=False)
