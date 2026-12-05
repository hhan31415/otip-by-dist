import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

MIN_NEARBY = 17

CB = ["Center Back", "Right Center Back", "Left Center Back"]
FB = ["Right Back", "Left Back"]
WINGER = ["Right Wing", "Left Wing"]
DM = ["Defensive Midfield","Right Defensive Midfield", "Left Defensive Midfield"]
CM = ["Right Midfield", "Left Midfield"]
AM = ["Attacking Midfield"]
ST = ["Striker", "Left Forward", "Right Forward"]
pos = [CB, FB, DM, CM, AM, WINGER, ST]

season = pd.read_csv("p10otip_season.csv")
#share of otip near the ball over total otip
season["near_share_team"] = season.min_otip_near / season.min_otip
#share of otip near the ball over total minutes
season["near_share"] = season.min_otip_near / season.min_total
#share of otip over total minutes
season["otip_share"] = season.min_otip / season.min_total

METRICS = [c.replace("_p10otip_near", "") for c in season.columns if c.endswith("_p10otip_near")]

def exposure_regression(df, metrics=METRICS):
	df = df.copy()
	df = df[df["position_group"] == "Midfielder"].copy()
	min_qnt = df["min_total"].quantile(0.40)
	df = df[(df["min_total"] >= min_qnt)]
	rows = []
	for m in metrics:
		df["log_near"] = np.log(df.min_otip_near)
		df["log_otip"] = np.log(df.min_otip)
		df["log_share"] = np.log(df.min_otip_near / df.min_otip)
		formula = f"{m} ~ log_share + log_otip"
		nb = smf.negativebinomial(formula, data=df).fit(disp=0)
		qp = smf.glm(formula, data=df, family=sm.families.Poisson()).fit(scale="X2", disp=0)
		pois = smf.glm(formula, data=df, family=sm.families.Poisson()).fit(disp=0)
		LR = 2 * (nb.llf - pois.llf)
		LR_p = 0.5 * stats.chi2.sf(LR, 1)
		rows.append({
			"metric": m.replace("_p10otip_near", ""),
			"count": df[m].sum(),
			"shr_cf_nb": nb.params["log_share"],
			"shr_cf_nb_ci_lo": nb.conf_int().loc["log_share", 0],
			"shr_cf_nb_ci_hi": nb.conf_int().loc["log_share", 1],
			"otip_cf_nb": nb.params["log_otip"],
			"otip_cf_nb_ci_lo": nb.conf_int().loc["log_otip", 0],
			"otip_cf_nb_ci_hi": nb.conf_int().loc["log_otip", 1],
			"shr_cf_qp_ci_lo": qp.conf_int().loc["log_share", 0],
			"shr_cf_qp_ci_hi": qp.conf_int().loc["log_share", 1],
			"alpha": nb.params["alpha"],
			"spread": np.sqrt(nb.params["alpha"]),
			"LR_p": LR_p
		})
	return pd.DataFrame(rows)

res = exposure_regression(season)
res.to_csv("results/mf_exposure_regression.csv", index=False)
#print(res.round(2).to_string(index=False))

#compute the share of otip time the player was near the ball and correlate it with otip and otip_near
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
	df.plot.scatter(x=f"{scatter}_p10otip", y=cor_against)
	df.plot.scatter(x=f"{scatter}_p10otip_near", y=cor_against)
	rows = []
	for c in [c for c in season.columns if c.endswith("_p10otip_near")]:
		b = c.replace("_near", "")
		a = b.replace("_p10otip", "_p90")
		def perm_p(a, b, corr, seed=0):
			res = stats.permutation_test(
				(a,), lambda x: corr(x, b).statistic,
				permutation_type="pairings", n_resamples=999, random_state=seed)
			return res.pvalue
		if small_sample:
			rows.append({
				"metric": b.replace("_p10otip", ""),
				"spearman_otip_near_r": stats.spearmanr(df[c], df[cor_against]).statistic,
				"spearman_otip_near_p": perm_p(df[c], df[cor_against], stats.spearmanr),
				"spearman_otip_r": stats.spearmanr(df[b], df[cor_against]).statistic,
				"spearman_otip_p": perm_p(df[b], df[cor_against], stats.spearmanr),
				"pearson_otip_near_r": stats.pearsonr(df[c], df[cor_against]).statistic,
				"pearson_otip_near_p": perm_p(df[c], df[cor_against], stats.pearsonr),
				"pearson_otip_r": stats.pearsonr(df[b], df[cor_against]).statistic,
				"pearson_otip_p": perm_p(df[b], df[cor_against], stats.pearsonr),
				"spearman_p90_r": stats.spearmanr(df[a], df[cor_against]).statistic,
				"spearman_p90_p": perm_p(df[a], df[cor_against], stats.spearmanr),
				"pearson_p90_r": stats.pearsonr(df[a], df[cor_against]).statistic,
				"pearson_p90_p": perm_p(df[a], df[cor_against], stats.pearsonr)
			})
		else: 
			rows.append({
				"metric": b.replace("_p10otip", ""),
				"spearman_otip_near_r": stats.spearmanr(df[c], df[cor_against]).statistic,
				"spearman_otip_near_p": stats.spearmanr(df[c], df[cor_against]).pvalue,
				"spearman_otip_r": stats.spearmanr(df[b], df[cor_against]).statistic,
				"spearman_otip_p": stats.spearmanr(df[b], df[cor_against]).pvalue,
				"pearson_otip_near_r": stats.pearsonr(df[c], df[cor_against]).statistic,
				"pearson_otip_near_p": stats.pearsonr(df[c], df[cor_against]).pvalue,
				"pearson_otip_r": stats.pearsonr(df[b], df[cor_against]).statistic,
				"pearson_otip_p": stats.pearsonr(df[b], df[cor_against]).pvalue,
				"spearman_p90_r": stats.spearmanr(df[a], df[cor_against]).statistic,
				"spearman_p90_p": stats.spearmanr(df[a], df[cor_against]).pvalue,
				"pearson_p90_r": stats.pearsonr(df[a], df[cor_against]).statistic,
				"pearson_p90_p": stats.pearsonr(df[a], df[cor_against]).pvalue
			})
	res = pd.DataFrame(rows)

	#FDR
	res["spearman_otip_near_q"] = stats.false_discovery_control(res.spearman_otip_near_p, method="bh")
	res["spearman_otip_q"] = stats.false_discovery_control(res.spearman_otip_p, method="bh")
	res["spearman_p90_q"] = stats.false_discovery_control(res.spearman_p90_p, method="bh")
	res["pearson_otip_near_q"] = stats.false_discovery_control(res.pearson_otip_near_p, method="bh")
	res["pearson_otip_q"] = stats.false_discovery_control(res.pearson_otip_p, method="bh")
	res["pearson_p90_q"] = stats.false_discovery_control(res.pearson_p90_p, method="bh")
	remove = {"spearman_otip_p", "spearman_otip_near_p", "pearson_otip_near_p", "pearson_otip_p", "pearson_p90_p", "spearman_p90_p"}
	cols = res.columns.tolist()
	cols = [x for x in cols if x not in remove]

	out = res[cols]
	out.insert(out.columns.get_loc("spearman_otip_r")+1,"spearman_otip_near_q", out.pop("spearman_otip_near_q"))
	out.insert(out.columns.get_loc("spearman_otip_near_q")+1,"spearman_otip_q", out.pop("spearman_otip_q"))
	out = out.sort_values(by = "spearman_otip_near_r", ascending=False)
	return out.round(2)

order = ["metric", "spearman_otip_near_r", "spearman_otip_near_q", "spearman_otip_r", "spearman_otip_q",  "spearman_p90_r", "spearman_p90_q", "pearson_otip_near_r", "pearson_otip_near_q", "pearson_otip_r", "pearson_otip_q",  "pearson_p90_r", "pearson_p90_q"]
spearman = [x for x in order if "spearman" in x or "metric" in x]
pearson = [x for x in order if "pearson" in x or "metric" in x]
not_near = ["metric", "spearman_otip_r", "spearman_otip_q", "spearman_p90_r", "spearman_p90_q", "pearson_otip_r", "pearson_otip_q", "pearson_p90_r", "pearson_p90_q"]

#near_share("Midfielder", small_sample = False, scatter = "regains")[order].sort_values(by="spearman_otip_r", ascending=False).to_csv("results/mf_near_share_cor.csv", index=False)

#plt.show()