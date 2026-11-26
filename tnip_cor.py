import numpy as np
import pandas as pd
from scipy import stats

MIN_NEARBY = 20

season = pd.read_csv("p10tnip_season.csv")
filtered = season[season["min_nearby_active_nip"] >= MIN_NEARBY].copy()

#computing correlation between nip_nearby vs nip overall values
rows = []
for c in [c for c in season.columns if c.endswith("_p10tnip_near")]:
    b = c.replace("_near", "")
    rows.append({"metric": c.replace("_p10tnip_near", ""),
                 "pearson": stats.pearsonr(filtered[c], filtered[b])[0],
                 "spearman": stats.spearmanr(filtered[c], filtered[b])[0]})
res = pd.DataFrame(rows).sort_values("pearson")
print(res.round(2).to_string(index=False))
#res.to_csv("player_near_vs_all.csv", index=False)

#compute the share of nip time the player was near the ball
def near_share(position_group = "All"):
	df = filtered.copy()
	if position_group != "All":
		df = df[df["position_group"] == position_group].copy()
	df["near_share"] = df.min_nearby_active_nip / df.min_active_ball_nip_win
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10tnip_near")]:
		b = c.replace("_near", "")
		rows.append({"metric": c.replace("_p10tnip_near", ""),
					"pearson_nip_near": stats.pearsonr(df[c], df["near_share"])[0],
					"pearson_nip": stats.pearsonr(df[b], df["near_share"])[0]}
					)

	near_compare = pd.DataFrame(rows).sort_values("metric")
	near_compare["pearson_diff"] = near_compare.pearson_nip_near - near_compare.pearson_nip
	print(near_compare.round(2).to_string(index=False))

near_share("Defender")
near_share("Midfielder")