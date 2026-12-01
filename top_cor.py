import numpy as np
import pandas as pd
from scipy import stats

MIN_NEARBY = 17

CB = ["Center Back", "Right Center Back", "Left Center Back"]
FB = ["Right Back", "Left Back"]
WINGER = ["Right Wing", "Left Wing"]
DM = ["Defensive Midfield","Right Defensive Midfield", "Left Defensive Midfield"]
CM = ["Right Midfield", "Left Midfield"]
AM = ["Attacking Midfield"]
ST = ["Striker", "Left Forward", "Right Forward"]
pos = [CB, FB, DM, CM, AM, WINGER, ST]

season = pd.read_csv("p10top_season.csv")
season["near_share"] = season.min_nearby_active_nip / season.min_active_ball_nip_win

def print_near_share_pos():
	for p in pos:
		df = season[season["position"].isin(p)].copy()
		min_qnt = df["min_nearby_active_nip"].quantile(0.40)
		df = df[(df["min_nearby_active_nip"] >= min_qnt)]
		print(f"{df["near_share"].mean()}, {df["near_share"].std()} {df.shape[0]}")

#computing correlation between nip_nearby vs nip overall values
def cor_near_all():
	season = season[season["min_nearby_active_nip"] >= MIN_NEARBY].copy()
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10top_near")]:
		b = c.replace("_near", "")
		rows.append({"metric": c.replace("_p10top_near", ""),
					"pearson": stats.pearsonr(season[c], season[b])[0],
					"spearman": stats.spearmanr(season[c], season[b])[0]})
	res = pd.DataFrame(rows).sort_values("pearson")
	print(res.round(2).to_string(index=False))
	res.to_csv("player_near_vs_all.csv", index=False)
#cor_near_all()

#compute the share of nip time the player was near the ball and correlate it with nip and nip_near

def near_share(position_group = "All", position = "All"):
	df = season.copy()
	if position_group != "All":
		df = df[df["position_group"] == position_group].copy()
	if position != "All":
			df = df[df["position"].isin(position)].copy()
	min_qnt = df["min_nearby_active_nip"].quantile(0.50)
	act_qnt = df["def_actions"].quantile(0.50)
	df = df[(df["min_nearby_active_nip"] >= min_qnt) | (df["def_actions"] >= act_qnt)]
	print(df.shape)
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10top_near")]:
		b = c.replace("_near", "")
		def perm_p(a, b, corr, seed=0):
			res = stats.permutation_test(
				(a,), lambda x: corr(x, b).statistic,
				permutation_type="pairings", n_resamples=999, random_state=seed)
			return res.pvalue

		rows.append({
			"metric": c.replace("_p10top_near", ""),
			"spearman_op_near": stats.spearmanr(df[c], df.near_share).statistic,
			"spearman_op_near_p": perm_p(df[c], df.near_share, stats.spearmanr),
			"spearman_op": stats.spearmanr(df[b], df.near_share).statistic,
			"spearman_op_p": perm_p(df[b], df.near_share, stats.spearmanr),
			"pearson_op_near": stats.pearsonr(df[c], df.near_share).statistic,
			"pearson_op_near_p": perm_p(df[c], df.near_share, stats.pearsonr),
			"pearson_op": stats.pearsonr(df[b], df.near_share).statistic,
			"pearson_op_p": perm_p(df[b], df.near_share, stats.pearsonr),
		})
	res = pd.DataFrame(rows)

	#FDR
	res["spearman_op_near_q"] = stats.false_discovery_control(res.spearman_op_near_p, method="bh")
	res["spearman_op_q"] = stats.false_discovery_control(res.spearman_op_p, method="bh")
	res["pearson_op_near_q"] = stats.false_discovery_control(res.pearson_op_near_p, method="bh")
	res["pearson_op_q"] = stats.false_discovery_control(res.pearson_op_p, method="bh")
	remove = {"spearman_op_p", "spearman_op_near_p", "pearson_op_near_p", "pearson_op_p"}
	cols = res.columns.tolist()
	cols = [x for x in cols if x not in remove]

	out = res[cols]
	out.insert(out.columns.get_loc("spearman_op")+1,"spearman_op_near_q", out.pop("spearman_op_near_q"))
	out.insert(out.columns.get_loc("spearman_op_near_q")+1,"spearman_op_q", out.pop("spearman_op_q"))
	out = out.sort_values(by = "spearman_op", ascending=False)
	return out.round(2)

#near_share()
#near_share("Defender", CB)
print(near_share("Midfielder"))
#near_share("Midfielder").to_csv("mf_near_share_cor.csv", index=False)
#near_share("Defender", FB)