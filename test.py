import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

season = pd.read_csv("p10otip_season.csv")

# same sample as near_share("Midfielder"): midfielders above the 40th percentile of minutes
df = season[season.position_group == "Midfielder"]
df = df[df.min_total >= df.min_total.quantile(0.40)].copy()

# the two exposures, on the log scale (the model is linear in these)
df["log_near"] = np.log(df.min_otip_near)
df["log_otip"] = np.log(df.min_otip)

#print(len(df))
#print(df[["regains", "min_otip_near", "min_otip"]].describe())
#print(df[["log_near", "log_otip"]].corr())

model = smf.glm("regains ~ log_near + log_otip", data=df, family=sm.families.Poisson())
fit = model.fit()
#print(fit.summary())

df["log_share"] = df.log_near - df.log_otip      # log(near / otip)
fit2 = smf.glm("regains ~ log_share + log_otip", data=df, family=sm.families.Poisson()).fit()
from scipy import stats

# 3a. each player's expected count and standardized miss
df["mu"] = fit2.fittedvalues
df["pearson_resid"] = fit2.resid_pearson          # (y - mu) / sqrt(mu)

# 3b. dispersion
phi = fit2.pearson_chi2 / fit2.df_resid
print("phi:", phi)

formula = "regains ~ log_share + log_otip"

# quasi-Poisson: same estimates, standard errors scaled by sqrt(phi)
qp = smf.glm(formula, data=df, family=sm.families.Poisson()).fit(scale="X2")

# negative binomial: a full model, estimates the extra-variance parameter alpha too
nb = smf.negativebinomial(formula, data=df).fit()
groups = pd.factorize(df.team)[0]     # integer team id per player

nb_cl = smf.negativebinomial(formula, data=df).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
print(nb_cl.summary())
print(df.team.nunique())