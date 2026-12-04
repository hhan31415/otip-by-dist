import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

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
#share of top near the ball over total top
season["near_share_team"] = season.min_nearby_active_nip / season.min_active_ball_nip_win
#share of top near the ball over total minutes
season["near_share"] = season.min_nearby_active_nip / season.min_total
#share of top over total minutes
season["top_share"] = season.min_active_ball_nip_win / season.min_total

def print_near_share_pos():
	for p in pos:
		df = season[season["position"].isin(p)].copy()
		min_qnt = df["min_nearby_active_nip"].quantile(0.50)
		act_qnt = df["def_actions"].quantile(0.50)
		df = df[(df["min_nearby_active_nip"] >= min_qnt) | (df["def_actions"] >= act_qnt)]
		print(f"{df["near_share"].mean()}, {df["near_share"].std()} {df.shape[0]}")
#print_near_share_pos()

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

def near_share(position_group = "All", position = "All", small_sample = True, scatter = "def_actions", cor_against = "near_share"):
	df = season.copy()
	if position_group != "All":
		df = df[df["position_group"] == position_group].copy()
	if position != "All":
			df = df[df["position"].isin(position)].copy()
	min_qnt = df["min_total"].quantile(0.40)
	df = df[(df["min_total"] >= min_qnt)]
	print(df.shape)
	df.plot.scatter(x=f"{scatter}_p90", y=cor_against)
	df.plot.scatter(x=f"{scatter}_p10top", y=cor_against)
	df.plot.scatter(x=f"{scatter}_p10top_near", y=cor_against)
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10top_near")]:
		b = c.replace("_near", "")
		a = b.replace("_p10top", "_p90")
		def perm_p(a, b, corr, seed=0):
			res = stats.permutation_test(
				(a,), lambda x: corr(x, b).statistic,
				permutation_type="pairings", n_resamples=999, random_state=seed)
			return res.pvalue
		if small_sample:
			rows.append({
				"metric": b.replace("_p10top", ""),
				"spearman_top_near_r": stats.spearmanr(df[c], df[cor_against]).statistic,
				"spearman_top_near_p": perm_p(df[c], df[cor_against], stats.spearmanr),
				"spearman_top_r": stats.spearmanr(df[b], df[cor_against]).statistic,
				"spearman_top_p": perm_p(df[b], df[cor_against], stats.spearmanr),
				"pearson_top_near_r": stats.pearsonr(df[c], df[cor_against]).statistic,
				"pearson_top_near_p": perm_p(df[c], df[cor_against], stats.pearsonr),
				"pearson_top_r": stats.pearsonr(df[b], df[cor_against]).statistic,
				"pearson_top_p": perm_p(df[b], df[cor_against], stats.pearsonr),
				"spearman_p90_r": stats.spearmanr(df[a], df[cor_against]).statistic,
				"spearman_p90_p": perm_p(df[a], df[cor_against], stats.spearmanr),
				"pearson_p90_r": stats.pearsonr(df[a], df[cor_against]).statistic,
				"pearson_p90_p": perm_p(df[a], df[cor_against], stats.pearsonr)
			})
		else: 
			rows.append({
				"metric": b.replace("_p10top", ""),
				"spearman_top_near_r": stats.spearmanr(df[c], df[cor_against]).statistic,
				"spearman_top_near_p": stats.spearmanr(df[c], df[cor_against]).pvalue,
				"spearman_top_r": stats.spearmanr(df[b], df[cor_against]).statistic,
				"spearman_top_p": stats.spearmanr(df[b], df[cor_against]).pvalue,
				"pearson_top_near_r": stats.pearsonr(df[c], df[cor_against]).statistic,
				"pearson_top_near_p": stats.pearsonr(df[c], df[cor_against]).pvalue,
				"pearson_top_r": stats.pearsonr(df[b], df[cor_against]).statistic,
				"pearson_top_p": stats.pearsonr(df[b], df[cor_against]).pvalue,
				"spearman_p90_r": stats.spearmanr(df[a], df[cor_against]).statistic,
				"spearman_p90_p": stats.spearmanr(df[a], df[cor_against]).pvalue,
				"pearson_p90_r": stats.pearsonr(df[a], df[cor_against]).statistic,
				"pearson_p90_p": stats.pearsonr(df[a], df[cor_against]).pvalue
			})
	res = pd.DataFrame(rows)

	#FDR
	res["spearman_top_near_q"] = stats.false_discovery_control(res.spearman_top_near_p, method="bh")
	res["spearman_top_q"] = stats.false_discovery_control(res.spearman_top_p, method="bh")
	res["spearman_p90_q"] = stats.false_discovery_control(res.spearman_p90_p, method="bh")
	res["pearson_top_near_q"] = stats.false_discovery_control(res.pearson_top_near_p, method="bh")
	res["pearson_top_q"] = stats.false_discovery_control(res.pearson_top_p, method="bh")
	res["pearson_p90_q"] = stats.false_discovery_control(res.pearson_p90_p, method="bh")
	remove = {"spearman_top_p", "spearman_top_near_p", "pearson_top_near_p", "pearson_top_p", "pearson_p90_p", "spearman_p90_p"}
	cols = res.columns.tolist()
	cols = [x for x in cols if x not in remove]

	out = res[cols]
	out.insert(out.columns.get_loc("spearman_top_r")+1,"spearman_top_near_q", out.pop("spearman_top_near_q"))
	out.insert(out.columns.get_loc("spearman_top_near_q")+1,"spearman_top_q", out.pop("spearman_top_q"))
	out = out.sort_values(by = "spearman_top_near_r", ascending=False)
	return out.round(2)

order = ["metric", "spearman_top_near_r", "spearman_top_near_q", "spearman_top_r", "spearman_top_q",  "spearman_p90_r", "spearman_p90_q", "pearson_top_near_r", "pearson_top_near_q", "pearson_top_r", "pearson_top_q",  "pearson_p90_r", "pearson_p90_q"]
spearman = [x for x in order if "spearman" in x or "metric" in x]
pearson = [x for x in order if "pearson" in x or "metric" in x]
not_near = ["metric", "spearman_top_r", "spearman_top_q", "spearman_p90_r", "spearman_p90_q", "pearson_top_r", "pearson_top_q", "pearson_p90_r", "pearson_p90_q"]

near_share(small_sample = False)[order].to_csv("results/near_share_cor.csv", index=False)
#near_share("Defender", position = CB, small_sample = True, scatter = "beaten")[order].to_csv("results/cb_near_share_cor.csv", index=False)
#near_share("Midfielder", small_sample = False)[order][not_near].sort_values(by="spearman_top_r", ascending=False).to_csv("results/mf_near_share_no_near_cor.csv", index=False)
#near_share("Midfielder", small_sample = False)[order].sort_values(by="spearman_top_r", ascending=False).to_csv("results/mf_near_share_cor.csv", index=False)
#near_share("Midfielder", small_sample = False)[order][spearman].sort_values(by="spearman_top_r", ascending=False).to_csv("results/mf_near_share_spearman.csv", index=False)
#near_share("Midfielder", small_sample = False)[order][pearson].sort_values(by="pearson_top_r", ascending=False).to_csv("results/mf_near_share_pearson.csv", index=False)
#plt.show()