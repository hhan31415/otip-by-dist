import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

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
season["near_share"] = season.min_otip_near / season.min_otip
#share of otip over total minutes
season["otip_share"] = season.min_otip / season.min_total

METRICS = [c.replace("_p10otip_near", "") for c in season.columns if c.endswith("_p10otip_near")]

TERMS = ["log_share", "log_min", "log_poss"]
#equivalence margins for beta_share around 1 (near share matters proportionally) and around 0 (near share doesn't matter).
#If the true beta_share is off from the assumed value by delta, a player one SD from average near share (~1.43x)
#gets their normalized rate distorted by ~1.43^delta: ~9% at 0.25, ~20% at 0.5
DELTA_GREAT = 0.25
DELTA_OKAY = 0.5
POS_MAP = {p: name for name, group in
			{"CB": CB, "FB": FB, "DM": DM, "CM": CM, "AM": AM, "W": WINGER, "ST": ST}.items()
			for p in group}

#print average near share and std for each position group, filtering out players with less than 90 minutes
def print_near_share_pos():
	for p in pos:
		df = season[season["position"].isin(p)].copy()
		df = df[(df["min_total"] >= 90)]
		print(f"{df["near_share"].mean()}, {df["near_share"].std()} {df.shape[0]}")
#print_near_share_pos()

#helper function to extract coefficients and confidence intervals
def coef_row(metric, fit, model_name, terms=TERMS):
	ci = fit.conf_int()
	return [{"metric": metric, "model": model_name, "term": t,
			 "coef": fit.params[t], "lo": ci.loc[t, 0], "hi": ci.loc[t, 1]}
			for t in terms]

#exposure regression models
def exposure_regression(df, metrics=METRICS, test_0 = "share"):
	test = f"log_{test_0}"
	df = df.copy()
	df = df[df.position_group != "Goalkeeper"].copy()
	df = df[(df["min_total"] >= 90)]
	df["position_subgroup"] = df.position.map(POS_MAP)
	df = df[df.position_subgroup.notna()]
	df["log_share"] = np.log(df.min_otip_near / df.min_otip)
	df["log_min"] = np.log(df.min_total)
	df["log_poss"] = np.log(df.min_otip / df.min_total)
	#print(df["log_min"].mean(), df["log_min"].std())
	#print(df["log_share"].mean(), df["log_share"].std())
	summary_rows = []
	coef_rows = []
	for m in metrics:
		formula = f"{m} ~ log_share + log_min + log_poss + C(position_subgroup)"
		nb = smf.negativebinomial(formula, data=df).fit(disp=0, maxiter=200)
		nb_cl = smf.negativebinomial(formula, data=df).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": pd.factorize(df.team)[0]})
		qp = smf.glm(formula, data=df, family=sm.families.Poisson()).fit(scale="X2", disp=0)
		pois = smf.glm(formula, data=df, family=sm.families.Poisson()).fit(disp=0)
		LR = 2 * (nb.llf - pois.llf)
		LR_p = 0.5 * stats.chi2.sf(LR, 1)
		coef_rows.extend(coef_row(m, nb, "nb"))
		coef_rows.extend(coef_row(m, nb_cl, "nb_cl"))
		coef_rows.extend(coef_row(m, qp, "qp"))
		#when alpha sits at its 0 boundary the nb CI is NaN (counts are effectively Poisson); fall back to quasi-Poisson
		verdict_fit, verdict_model = nb, "nb"
		if nb.conf_int().loc[test].isna().any():
			verdict_fit, verdict_model = qp, "qp"
		lo, hi = verdict_fit.conf_int().loc[test]
		#verdict: equivalence test (TOST), 90% CI inside [target - delta, target + delta] for target 1 or 0.
		#effect: ordinary two-sided test, 95% CI excludes 0. The different CI levels are intentional (TOST uses 5% per side).
		lo90, hi90 = verdict_fit.conf_int(alpha=0.10).loc[test]
		dist = max(abs(lo90 - 1), abs(hi90 - 1))
		dist_0 = max(abs(lo90), abs(hi90))
		if dist <= DELTA_GREAT:
			# betais close to 1: with other variables held fixed, the count grows proportionally with the test variable.
			#  For near share, supports the near-share part of otip_near.
			verdict = "1_strong"
		elif dist <= DELTA_OKAY:
			# beta is roughly 1: same as above, within the looser margin
			verdict = "1_okay"
		elif dist_0 <= DELTA_GREAT:
			# beta is close to 0: near share has little effect on the count beyond minutes and possession,
			# so dividing by otip_near would over-correct
			verdict = "0_strong"
		elif dist_0 <= DELTA_OKAY:
			# beta is roughly 0: same as above, within the looser margin
			verdict = "0_okay"
		else:
			# CI too wide to be equivalent to either 0 or 1
			verdict = "inconclusive"
		if lo > 0:
			# beta is > 0: players with more near share make more of the metric
			effect = "positive"
		elif hi < 0:
			# beta is < 0: players with more near share make less of the metric
			effect = "negative"
		else:
			# CI includes 0: no detectable effect of near share in either direction
			effect = "inconclusive"

		if hi < 1 or lo >1: 
			rejects_1 = True
		else:
			rejects_1 = False
		

		summary_rows.append({
			"metric": m,
			f"{test_0}_coef": verdict_fit.params[test],
			f"{test_0}_lo": lo,
			f"{test_0}_hi": hi,
			"effect": effect,
			"verdict": verdict,
			"rej_1": rejects_1,
			"count": df[m].sum(),
			"alpha": nb.params["alpha"],
			"spread": np.sqrt(nb.params["alpha"]),
			"LR": LR,
			"LR_p": LR_p,
			"1_dist": dist,
			"0_dist": dist_0,
			"conv": nb.mle_retvals["converged"],
			"model": verdict_model,
			"p": verdict_fit.pvalues[test],
		})
	return pd.DataFrame(summary_rows), pd.DataFrame(coef_rows)

key_metrics = ["def_actions", "regains", "disruptions", "indirect_actions", "direct_actions", "defensive_mistakes", "interceptions", "recoveries"]

#compute p value adjustments and save regression results to csv
def reg_csvs():
	for test in ["share", "min"]:
		summary, coefs = exposure_regression(season, test_0=test)
		reject, p_adj, _, _ = multipletests(summary["p"], alpha=0.05, method="bonferroni")
		summary["p"] = np.where(summary["p"] >= 0.01, summary["p"].round(2), "<0.01")
		summary["p_adj"] = np.where(p_adj >= 0.01, p_adj.round(2), "<0.01")
		summary["sig_bonf"] = reject
		summary.round(2).to_csv(f"results/exposure_regression_summary_{test}.csv", index=False)
		coefs.round(2).to_csv(f"results/exposure_regression_coefs.csv", index=False)
reg_csvs()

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

#near_share("Midfielder", small_sample = False)[order][not_near].sort_values(by="spearman_otip_r", ascending=False).to_csv("results/mf_near_share_cor.csv", index=False)

#plt.show()