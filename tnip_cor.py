import numpy as np
import pandas as pd
from scipy import stats

MIN_NEARBY = 17

season = pd.read_csv("p10tnip_season.csv")

#print(season["min_nearby_active_nip"].mean())
#print(season["min_nearby_active_nip"].quantile(0.75))
#print(season.shape)

#computing correlation between nip_nearby vs nip overall values
def cor_near_all():
	season = season[season["min_nearby_active_nip"] >= MIN_NEARBY].copy()
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10tnip_near")]:
		b = c.replace("_near", "")
		rows.append({"metric": c.replace("_p10tnip_near", ""),
					"pearson": stats.pearsonr(season[c], season[b])[0],
					"spearman": stats.spearmanr(season[c], season[b])[0]})
	res = pd.DataFrame(rows).sort_values("pearson")
	print(res.round(2).to_string(index=False))
	res.to_csv("player_near_vs_all.csv", index=False)
#cor_near_all()

#compute the share of nip time the player was near the ball and correlate it with nip and nip_near
action_stats = ["def_actions", "dir_def_actions"]
CB = ["Left Center Back", "Right Center Back", "Center Back"]
FB = ["Left Back", "Right Back"]

def near_share(position_group = "All", position = "All"):
	df = season.copy()
	if position_group != "All":
		df = df[df["position_group"] == position_group].copy()
	if position != "All":
			df = df[df["position"].isin(position)].copy()
	min_qnt = df["min_nearby_active_nip"].quantile(0.50)
	act_qnt = df["def_actions"].quantile(0.50)
	df = df[(df["min_nearby_active_nip"] >= min_qnt) | (df["def_actions"] >= act_qnt)]
	df["near_share"] = df.min_nearby_active_nip / df.min_active_ball_nip_win
	print(df.shape)
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10tnip_near")]:
		b = c.replace("_near", "")
		rows.append({"metric": c.replace("_p10tnip_near", ""),
					"pearson_nip_near": stats.pearsonr(df[c], df["near_share"])[0],
					"pearson_nip": stats.pearsonr(df[b], df["near_share"])[0],
					"spearman_nip_near": stats.spearmanr(df[c], df["near_share"])[0],
					"spearman_nip": stats.spearmanr(df[b], df["near_share"])[0]}
				)

	near_compare = pd.DataFrame(rows).sort_values("metric")
	near_compare["pearson_diff"] = near_compare.pearson_nip_near - near_compare.pearson_nip
	near_compare["spearman_diff"] = near_compare.spearman_nip_near - near_compare.spearman_nip
	print(near_compare.round(2).to_string(index=False))
	return near_compare.round(2)

#near_share()
#near_share("Defender", CB)
near_share("Attacker")