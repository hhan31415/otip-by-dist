# Metric Normalization by Ball Distance and Opponent Time in Possession

### by Heechan Han

## Contents
- [Introduction](#introduction)
- [Computation](#computation)
- [Analysis](#analysis)
    - [Negative Binomial Regression](#negative-binomial-regression)
    - [Results](#results)
- [Further Improvements](#further-improvements)
    - [Metric Definition](#metric-definition)
    - [Regression Models](#regression-models)

## Introduction

When working with player stats, it is well known that raw numbers oftentimes do little to help in understanding a player's actual capabilities. Even if normalized by time (e.g. per 90), a player may be unfairly penalized or benefited by their club's playstyle or share of possession. This is especially the case for defensive stats, where metrics like clearances and tackles often depend on how much the opposition attacks.

A variety of football data providers have developed methods of normalization. In 2014, StatsBomb introduced [Possession-Adjusted (PAdj) metrics](https://blogarchive.statsbomb.com/articles/soccer/introducing-possession-adjusted-player-stats/), which normalize by possession share. In particular, they use a sigmoid function to level out cases of extreme possession disparity. SkillCorner uses Time in Possession (TIP) or Opponent Time in Possession (OTIP) for its normalizations.

However, neither PAdj nor TIP/OTIP normalization accounts for "responsibility". For example, a center-back in a high-pressing team spends more of their team's out-of-possession time far from the ball, compared to a center-back in a low block. Normalizing both by the same OTIP penalizes the first.

We can test this observation by looking at how various normalized metrics correlate with time spent near the ball. The following table lists correlation tests on a set of 74 midfielders in SkillCorner's open data who meet a minutes threshold. Each test is between a defensive metric, normalized per 90 or per 10 minutes of opponent time in possession (OTIP), and the player's near-ball share: their OTIP minutes near the ball divided by their total OTIP minutes.

| metric                   | spearman_otip_r | spearman_otip_q | spearman_p90_r | spearman_p90_q | pearson_otip_r | pearson_otip_q | pearson_p90_r | pearson_p90_q |
|--------------------------|-----------------|-----------------|----------------|----------------|----------------|----------------|---------------|---------------|
| ind_def_actions          | 0.56            | <0.01           | 0.57           | <0.01          | 0.59           | <0.01          | 0.61          | <0.01         |
| indirect_regain          | 0.55            | <0.01           | 0.56           | <0.01          | 0.57           | <0.01          | 0.59          | <0.01         |
| regains                  | 0.52            | <0.01           | 0.55           | <0.01          | 0.56           | <0.01          | 0.57          | <0.01         |
| def_actions              | 0.45            | <0.01           | 0.45           | <0.01          | 0.48           | <0.01          | 0.5           | <0.01         |
| direct_regain            | 0.26            | 0.1             | 0.28           | 0.06           | 0.29           | 0.04           | 0.28          | 0.05          |
| dir_def_actions          | 0.24            | 0.11            | 0.25           | 0.08           | 0.21           | 0.17           | 0.21          | 0.16          |
| stop_possession_danger   | 0.24            | 0.11            | 0.25           | 0.08           | 0.18           | 0.19           | 0.18          | 0.2           |
| recoveries               | 0.24            | 0.11            | 0.27           | 0.08           | 0.27           | 0.07           | 0.27          | 0.06          |
| indirect_disruption      | 0.23            | 0.11            | 0.24           | 0.1            | 0.29           | 0.04           | 0.3           | 0.04          |
| beaten_poss              | 0.21            | 0.14            | 0.2            | 0.15           | 0.2            | 0.18           | 0.19          | 0.2           |
| fouls                    | 0.21            | 0.14            | 0.22           | 0.12           | 0.18           | 0.19           | 0.18          | 0.2           |
| reduce_possession_danger | 0.19            | 0.17            | 0.18           | 0.19           | 0.18           | 0.19           | 0.18          | 0.2           |
| def_mistakes             | 0.19            | 0.17            | 0.19           | 0.18           | 0.23           | 0.13           | 0.21          | 0.16          |
| disruptions              | 0.19            | 0.17            | 0.2            | 0.15           | 0.21           | 0.17           | 0.22          | 0.16          |
| force_backward           | 0.15            | 0.27            | 0.15           | 0.27           | 0.17           | 0.19           | 0.16          | 0.22          |
| recoveries_not_obe       | 0.13            | 0.38            | 0.13           | 0.34           | 0.14           | 0.29           | 0.15          | 0.26          |
| beaten_mov               | 0.1             | 0.46            | 0.1            | 0.45           | 0.06           | 0.62           | 0.06          | 0.63          |
| beaten                   | 0.1             | 0.46            | 0.1            | 0.45           | 0.17           | 0.19           | 0.16          | 0.22          |
| interceptions_not_obe    | 0.07            | 0.61            | 0.06           | 0.62           | 0.07           | 0.56           | 0.08          | 0.5           |
| interceptions            | 0.07            | 0.61            | 0.07           | 0.59           | 0.08           | 0.54           | 0.1           | 0.49          |
| direct_disruption        | -0.05           | 0.68            | -0.05          | 0.7            | -0.09          | 0.52           | -0.09         | 0.5           |

We will more clearly define the metrics and procedures later. The key here is that a number of normalized defensive metrics have a moderate correlation with near-ball share, and this correlation is significant after FDR adjustment, across both normalizations and both Spearman and Pearson correlation tests.

Thus if we want to ask, "when a player is faced with a defensive opportunity, how effective are they?", we want to remove this source of bias. One potential solution is to normalize not only by possession, but also by some measure of responsibility. Recently, StatsBomb developed a model-focused approach by computing what they call ["Defensive Responsibility" (DefR)](https://www.hudl.com/blog/defensive-responsibility-defr-statsbomb), which assigns, for each event, defensive accountability to the defending players. Combining these metrics with value stats like On-Ball Value (OBV) can produce a measure of a player's defensive contribution relative to expectation that can be compared across players.

This project proposes a metric in a similar spirit to DefR, but relying on raw counts and tracking-derived quantities rather than models. There are a number of ways to do this, and this project implements a simpler option as a proof of concept. The idea is that for each player, we count the time they spend "near" the ball while the opponent is in possession, e.g. within 10 meters. This can be used like OTIP and p90 to normalize data while hopefully removing near-ball share bias. While it is not as sophisticated and encompassing as a metric like DefR, one benefit is that this metric, which we can call Opponent Time in Possession Near (OTIP near), is not dependent on models of responsibility, defensive shape, etc. 

To compute this metric, we need every position of every player at every frame, which is provided by SkillCorner's tracking data. Thus we will compute and analyze these stats using the 20 matches in SkillCorner's open data. We will then run negative binomial regressions on a formula derived from OTIP near to see how fair a normalization OTIP near is for a variety of defensive metrics.

## Computation

The [Jupyter notebook](actions_by_otip_near.ipynb) explains the details of computing this metric, though it is a pretty standard custom metric derived from tracking data. The full code is at [actions_by_otip_near.py](actions_by_otip_near.py). The resulting data gives the full aggregated player data for each player in the SkillCorner open data, their defensive metrics, and their normalized versions (`p90`, `p10otip`, `p10otip_near`).

A few notable decisions went into this metric. First, we chose "nearness" at 10 meters. This number of course could and should be adjusted to a number that best fits a reasonable distance for defensive engagements, but for the sake of testing we felt this was a good starting point. We also put a maximum height of 2.5 meters above the ground to not penalize times when the ball is too high to reach. So we can imagine a 2.5-meter-tall, 10-meter-radius cylinder around each player, and we track each frame that the ball enters this area while the opposing team is in possession. We used SkillCorner's tracking possession flags for this. Note that SkillCorner's tracking data marks no team in possession only during stoppages (throw-ins, free kicks, the ball out of play, etc.); contested moments are assigned to one of the two teams. So frames with no team in possession are treated as dead balls and excluded. 

A slight discrepancy came up: a decent share of defensive engagements begin in frames where the tracking data says a player's own team has the ball. Some of this could result from chaotic moments of possession, but there may also be a timing discrepancy or a difference between what "in possession" means in SkillCorner's tracking and event data. In either case, we count as OTIP any frame within 1.5 seconds of an "opponent in possession" frame, never extending into dead-ball frames. Basically the spirit of this metric is to count times when a defender could potentially make a defensive action. This allowed a larger share of defensive engagements to fall within OTIP, as desired.

As a note, one might want to normalize by "time out of possession" rather than OTIP, to also include moments when neither team has the ball. However, since SkillCorner's tracking data only has neither team in possession during stoppages, the two are the same once dead-ball frames are removed, so we use SkillCorner's usual OTIP. We still count defensive actions that are not On-Ball Engagements (OBEs), SkillCorner's defensive actions against an opponent in possession (for example, a large majority of interception events are not OBEs, and we want to count these). Still, note that the OTIP near normalization fits better with OBEs since they're the metrics that depend on having a nearby opposition player in possession.

Finally, let us define the actual defensive metrics. Most come directly from SkillCorner's definitions. For each OBE that results in an outcome, there are five distinct `end_type` values: direct/indirect regains/disruptions, and fouls. Each OBE also has a number of outcome attributes, of which we are interested in `beaten_by_possession`, `beaten_by_movement`, `stop_possession_danger`, `reduce_possession_danger`, and `force_backward`. As mentioned, we also count non-OBE events; the vast majority that don't coincide with what we've mentioned are either recoveries or interceptions. We make sure not to double count interceptions that are also OBEs. We count the sum of all regains, disruptions, and non-OBE interceptions as defensive actions (`def_actions`) and all `beaten_by` and `fouls` events as defensive mistakes (`def_mistakes`). Recoveries are generally a lot more passive and often occur away from engagements, so we don't count these in defensive actions and count them separately. Exact computations can be found in the code/notebook.

Note that we are not necessarily trying to normalize all of these metrics; the ones we are most interested in are regains and disruptions, which we hypothesize depend more on time near the ball. But seeing how this normalization affects other metrics could be useful.

## Analysis

### Negative Binomial Regression

The key purpose of this metric is to remove any potential bias towards players with a greater share of time near the ball while the opponent is in possession. More precisely, we want to ask, for each metric, how does its count change as OTIP near minutes increase? The best scenario for OTIP near normalization is that each metric increases proportionally as OTIP near does. But it is possible there is no effect, or that there is a more or less than proportional effect. For example, defensive counts may not grow in proportion to opponent possession, which is why StatsBomb applies a sigmoid adjustment in PAdj.

Furthermore, note that OTIP near depends on other variables, each of which may affect the metric counts in its own way. Indeed, we have that 
$$\text{otip near} = \text{total minutes}\times\text{opponent possession time}\%\times \text{near share}$$
where $\text{opponent possession time}\% = \text{otip} / \text{total minutes}$ and $\text{near share} = \text{otip near}/\text{otip}$. (As a note, the "possession time" here is a bit different from the traditional possession metric that uses touches, not time).

And of course, each such variable may affect the total count in different ways. Thus to see how OTIP near changes metric counts, we must ask, for each of total minutes, opponent possession time%, and near share, if the other two are kept constant, how does the metric count increase as the variable increases? 

This sort of question is answerable by count data regression models. For each defensive metric, say regains, we want to define a count formula using a log link:
$$\mu_{\text{regains}} = \exp(\beta_0 + \beta_{\text{min}}\cdot \text{minutes}+\beta_{\text{opp poss}}\cdot\text{opp poss time}\% + \beta_{\text{share}}\cdot\text{near share})$$
where $\mu_{\text{regains}}$ is the expected count, $\beta_0$ is the intercept (log expected count when all predictor variables = 0) and the other $\beta$'s are the coefficients for each predictor variable; in this case, minutes, opposition possession, and near share. More specifically, $\beta_{\text{share}}$, for example, is the constant such that assuming minutes and opposition possession are constant, and $\text{near share}$ increases by $x$, $\mu_{\text{regains}}$ is multiplied by $\exp(\beta_{\text{share}}\cdot x)$.

For our purposes, to simplify reading the coefficients, we will take logarithms of our predictors; i.e.
$$\mu_{\text{regains}} = \exp(\beta_0 + \beta_{\text{min}}\log(\text{minutes})+\beta_{\text{opp poss}}\log(\text{opp poss time}\%) + \beta_{\text{share}}\log(\text{near share}))$$
which simplifies to 
$$\mu_{\text{regains}}= C_0\cdot \text{minutes}^{\beta_{\text{min}}}\cdot\text{opp poss time}\%^{\beta_{\text{opp poss}}}\cdot \text{near share}^{\beta_{\text{share}}}$$
for $C_0= \exp(\beta_0)$. What this means is that if a raw predictor like near share is multiplied by some constant $k$, then $\log(\text{near share})$ increases by $\log(k)$ and so our expected count is multiplied by $e^{\beta_{\text{share}}\log(k)}=k^{\beta_{\text{share}}}$. Thus, depending on our estimate of each $\beta$, we can know if each normalization may over- or under-correct a player's true rate (under the assumption that other predictors are constant). If $\beta>1$, then expected counts increase more than proportionally as the predictor increases and so the normalization undercorrects and benefits players with the higher predictor. If $\beta<1$, then the normalization overcorrects and hurts players with the higher predictor. Ideally, we want $\beta = 1$, so that our expected count is also multiplied by $k$, thus showing proportional growth of estimated count relative to the predictor, assuming the other two are constant.

Thus to see if "per OTIP near" as a whole is a good normalization, we would ideally want the coefficients of all three predictors to be around 1. Indeed, in this case, our count estimation formula becomes
$$\mu_{\text{regains}} = C_0\cdot \text{minutes}\cdot\text{opp poss time}\%\cdot \text{near share}= C_0\cdot \text{otip near}$$
And so our counts scale proportionally to OTIP near. This means that normalizing by OTIP near is fair for players regardless of how they accumulated OTIP near (minutes, possession faced, or near share). In general, we can pick the best normalization for each metric depending on the estimated value of the three coefficients:

| $\beta_{\text{min}}$ | $\beta_{\text{opp poss}}$ | $\beta_{\text{share}}$ | Best normalization |
|---|---|---|---|
|0|0|0|Raw values|
|1|0|0|per 90|
|1|1|0|OTIP|
|1|1|1|OTIP near|

Of course, it is very possible that these coefficients are not 1 or 0, and thus scale, but not proportionally. This means some sort of adjustment might be useful to accurately normalize by each predictor. For example, StatsBomb's PAdj suggests possession may not scale proportionally at the extremes, thus the need for sigmoid adjustment. If this is true, then $\beta_{\text{opp poss}}$ is not 1. Since OTIP near uses exactly the same possession adjustment as OTIP, this is a potential issue for OTIP-based normalization in general rather than something OTIP near introduces. Figuring out the correct way to adjust for possession is a different project. Thus our focus is the step OTIP near adds on top of OTIP: $\beta_{\text{share}}$.

Now that we have our formula, we of course need a way to actually compute these coefficients. The classic count data regression is Poisson regression; however, the standard errors are too small when our data has overdispersion. This can occur, for example, if the subjects in our sample have different true rates even when their predictor variables are the same. This holds for football players who have different skills, positional archetypes, team tactics, etc. So we use negative binomial regression, which models this overdispersion directly as variation in player rates. We also use quasi-Poisson, another model that accounts for overdispersion, as a robustness check.

Also note that a player's near share value heavily depends on their position. An average center-back's near share is around 9.7%, full-backs 13.8%, wingers 19.6%, and other outfield positions hover around 21-22%. Thus there is a substantial difference between defenders and other positions in terms of near share. As a result, a pooled regression would mix the effect of near share with differences between positions, so we compare players within the same position. In the code, this gives us the formula `f"{m} ~ log_share + log_min + log_poss + C(position_subgroup)"` for each metric m. The full code can be found in [otip_cor.py](otip_cor.py).

Finally, regarding possession specifically, opposition possession is largely determined by a player's team. To see this, we can compute the intraclass correlation of opposition possession % by team, which gives us 0.85, i.e., 85% of the variation in possession is between teams. What this means is that the estimate of $\beta_{\text{opp poss}}$ isn't really comparing players, but rather teams. Usually, we can account for this by computing clustered SEs. However, our data has only 13 teams, and so our CIs are too wide to derive any meaningful results. Thus we will mostly focus on results for near share and minutes. With a larger sample size of teams, this will be less of a problem. As a note, near share's ICC is about 0, so its clustered CIs are almost unchanged from the normal negative binomial CIs. 

### Results

The results of the regression models are summarized in [exposure_regression_summary_share.csv](results/exposure_regression_summary_share.csv) for near share and [exposure_regression_summary_min.csv](results/exposure_regression_summary_min.csv) for minutes. The full list of coefficients for each predictor and metric is given in [exposure_regression_coefs.csv](results/exposure_regression_coefs.csv). Let us look at the table for minutes:

| metric                   | min_coef | min_lo | min_hi | effect   | verdict      | rej_1 | count | alpha | spread | LR    | LR_p | 1_dist | 0_dist | conv  | model | p     | p_adj | sig_bonf |
|--------------------------|----------|--------|--------|----------|--------------|-------|-------|-------|--------|-------|------|--------|--------|-------|-------|-------|-------|----------|
| direct_regain            | 1.22     | 0.93   | 1.51   | positive | 1_okay       | False | 429   | 0.04  | 0.2    | 1.19  | 0.14 | 0.46   | 1.46   | True  | nb    | <0.01 | <0.01 | True     |
| direct_disruption        | 1.03     | 0.48   | 1.58   | positive | 1_okay       | False | 116   | 0.1   | 0.32   | 0.79  | 0.19 | 0.49   | 1.49   | True  | nb    | <0.01 | <0.01 | True     |
| indirect_regain          | 0.91     | 0.78   | 1.05   | positive | 1_strong     | False | 2006  | 0.01  | 0.1    | 1.71  | 0.1  | 0.2    | 1.03   | True  | nb    | <0.01 | <0.01 | True     |
| indirect_disruption      | 1.23     | 0.99   | 1.48   | positive | 1_okay       | False | 526   | 0.01  | 0.08   | 0.06  | 0.4  | 0.44   | 1.44   | True  | nb    | <0.01 | <0.01 | True     |
| interceptions_not_obe    | 1.13     | 0.95   | 1.31   | positive | 1_okay       | False | 1328  | 0.03  | 0.17   | 7.24  | 0.0  | 0.28   | 1.28   | True  | nb    | <0.01 | <0.01 | True     |
| def_actions              | 1.05     | 0.94   | 1.16   | positive | 1_strong     | False | 4405  | 0.02  | 0.13   | 14.7  | 0.0  | 0.14   | 1.14   | True  | nb    | <0.01 | <0.01 | True     |
| dir_def_actions          | 1.18     | 0.93   | 1.43   | positive | 1_okay       | False | 545   | 0.02  | 0.15   | 0.73  | 0.2  | 0.39   | 1.39   | True  | nb    | <0.01 | <0.01 | True     |
| ind_def_actions          | 0.98     | 0.86   | 1.1    | positive | 1_strong     | False | 2532  | 0.01  | 0.1    | 3.38  | 0.03 | 0.12   | 1.08   | True  | nb    | <0.01 | <0.01 | True     |
| regains                  | 0.97     | 0.84   | 1.09   | positive | 1_strong     | False | 2435  | 0.01  | 0.1    | 2.66  | 0.05 | 0.14   | 1.07   | True  | nb    | <0.01 | <0.01 | True     |
| disruptions              | 1.19     | 0.97   | 1.41   | positive | 1_okay       | False | 642   | 0.0   | 0.05   | 0.01  | 0.46 | 0.37   | 1.37   | True  | nb    | <0.01 | <0.01 | True     |
| fouls                    | 1.21     | 0.74   | 1.68   | positive | inconclusive | False | 149   | 0.05  | 0.22   | 0.39  | 0.27 | 0.61   | 1.61   | True  | nb    | <0.01 | <0.01 | True     |
| beaten_poss              | 1.28     | 0.73   | 1.83   | positive | inconclusive | False | 117   | 0.1   | 0.32   | 0.7   | 0.2  | 0.74   | 1.74   | True  | nb    | <0.01 | <0.01 | True     |
| beaten_mov               | 1.01     | 0.56   | 1.47   | positive | 1_okay       | False | 146   | 0.0   | 0.0    | -0.0  | 0.5  | 0.4    | 1.4    | True  | qp    | <0.01 | <0.01 | True     |
| beaten                   | 1.14     | 0.8    | 1.48   | positive | 1_okay       | False | 263   | 0.01  | 0.09   | 0.02  | 0.45 | 0.43   | 1.43   | True  | nb    | <0.01 | <0.01 | True     |
| def_mistakes             | 1.16     | 0.86   | 1.47   | positive | 1_okay       | False | 412   | 0.06  | 0.24   | 2.77  | 0.05 | 0.42   | 1.42   | True  | nb    | <0.01 | <0.01 | True     |
| interceptions            | 1.14     | 0.96   | 1.32   | positive | 1_okay       | False | 1388  | 0.03  | 0.17   | 6.63  | 0.01 | 0.29   | 1.29   | True  | nb    | <0.01 | <0.01 | True     |
| recoveries               | 1.24     | 1.04   | 1.44   | positive | 1_okay       | True  | 1097  | 0.04  | 0.19   | 4.15  | 0.02 | 0.41   | 1.41   | True  | nb    | <0.01 | <0.01 | True     |
| recoveries_not_obe       | 1.29     | 1.08   | 1.49   | positive | 1_okay       | True  | 727   | 0.0   | 0.06   | 0.02  | 0.44 | 0.46   | 1.46   | True  | nb    | <0.01 | <0.01 | True     |
| stop_possession_danger   | 1.35     | 0.95   | 1.75   | positive | inconclusive | False | 181   | 0.0   | 0.0    | -0.0  | 0.5  | 0.69   | 1.69   | True  | qp    | <0.01 | <0.01 | True     |
| reduce_possession_danger | 1.19     | 0.92   | 1.47   | positive | 1_okay       | False | 470   | 0.0   | 0.0    | -0.0  | 0.5  | 0.43   | 1.43   | False | qp    | <0.01 | <0.01 | True     |
| force_backward           | 0.91     | 0.64   | 1.18   | positive | 1_okay       | False | 767   | 0.09  | 0.3    | 14.54 | 0.0  | 0.32   | 1.13   | True  | nb    | <0.01 | <0.01 | True     |

The columns are defined as such:
- `min_coef`: The $\beta_{\text{min}}$ coefficient for each regression model.
- `min_lo`, `min_hi`: 95% CI lower and upper bounds for $\beta_{\text{min}}$.
- `effect`: The effect that minutes has on the metric count as it increases (if other predictors constant). `positive` if `min_lo` > 0, `negative` if `min_hi` < 0. `inconclusive` if neither hold.
- `verdict`: How certain we are that $\beta_{\text{min}}$ is near 1 or 0 (within $\pm\delta$). `1_strong` if we are 95% confident for $\delta = 0.25$. `1_okay` if we are 95% confident for $\delta= 0.5$. Similarly `0_strong` if confident for $\delta = 0.25$ and `0_okay` if confident for $\delta=0.5$. `inconclusive` otherwise.
- `rej_1`: If we can reject that $\beta_{\text{min}}$ is 1. `True` if the 95% CI does not contain 1. `False` if the CI contains 1.
- `count`: total count of this metric in the data.
- `alpha`, `spread`: The alpha (overdispersion parameter) and spread ($\sqrt{\alpha}$) of the negative binomial regression.
- `LR`, `LR_p`: Likelihood-ratio test between negative binomial and Poisson regressions. `LR` measures how much better negative binomial fits by allowing extra variance. Larger means stronger evidence of overdispersion. `LR_p` is the p-value of `LR`. Smaller means overdispersion is significant and negative binomial is necessary over Poisson. As a note, the `LR = 0` and `LR_p = 0.5` rows are a result of alpha being too close to 0; this implies no overdispersion and so essentially a Poisson distribution.
- `1_dist`, `0_dist`: `1_dist` is the max distance from CI bounds to 1 we use for our `verdict` column. In particular here we use 90% CIs because `verdict` is an equivalence test (TOST). To claim $\beta_{\text{min}}$ is within $1\pm\delta$, we have two one-sided tests at the 5% level. A false claim can only come from one side, so the overall error rate is still 5%. Both tests reject exactly when the 90% CI lies inside $1\pm\delta$. `0_dist` is defined the same way but with the claim $\beta_{\text{min}}$ is within $0\pm \delta$.
- `conv`: `True` if the negative binomial regression converged. `converged = False` may occur if alpha is too close to 0.
- `model`: The type of regression model we used for the `verdict` column. `nb` if negative binomial, `qp` if quasi-Poisson. All regressions are by default negative binomial, unless the alpha is estimated at the boundary of 0 such that the CI cannot be computed, so we use quasi-Poisson's CI.
- `p`, `p_adj`, `sig_bonf`: `p` is the p-value for $\beta_{\text{min}}=0$ from the model in the `model` column. `p_adj` is the p-value with Bonferroni correction (i.e. `p` times the number of tested metrics, capped at 1). `sig_bonf` returns `True` if `p_adj`<0.05, `False` otherwise.

Let us explain the $\delta$ values for the `verdict` column. We call $\beta_{\text{min}}$ "equivalent" (with respect to $\delta$) to 1 (or 0) if its 90% CI lies within $\pm\delta$ of it. The standard deviation of `log_min` is about 0.366, so a player one standard deviation above the typical player (here, the geometric mean) of our dataset has about $e^{0.366}=1.442$ times the typical minutes. Suppose $\beta_{\text{min}}=1+\delta$. Thus, for all other predictors constant, a player with 1.442 times the typical minutes played has expected count multiplied by $1.442^{\beta_{\text{min}}}=1.442^{1+\delta}=1.442\cdot 1.442^\delta$ relative to a player with the typical minutes. Thus their rate is inflated by a factor of $1.442^\delta$. Similarly a player one SD below the geometric mean (and thus $1.442^{-1}\approx 0.694$ times the geometric mean) has expected count multiplied by $(1.442^{-1})^{\beta_{\text{min}}}\approx 0.694\cdot 1.442^{-\delta}$, thus their rate is deflated by a factor of $1.442^{-\delta}$. We can similarly compute the case for $\beta_{\text{min}}=1-\delta$.

Thus $\delta$ bounds the distortion of a normalization using a predictor by at most a factor of $\exp(\sigma\delta)$ in either direction, given a (logged) predictor's SD $\sigma$. More precisely, the distortion of players one SD away from the logged predictor's average is bounded by these factors, with 95% confidence. In this case, $\delta=0.25$ (rows where `verdict = 1_strong`) implies rates inflated by at most 9.6% or deflated by at most 8.7%. $\delta=0.50$ (rows where `verdict = 1_okay`) implies rates inflated by at most 20.1% or deflated by at most 16.7%. As a note, these values are a bit more conservative since they're given by the full dataset of players. More often it is enough to compare within positions, and this would bring down the SD and thus the distortion rates.

We can see that every metric's count increases with minutes, as expected. A majority of metrics also have at least `1_okay` in their verdict columns. Next we look at the same table for near share:

| metric                   | share_coef | share_lo | share_hi | effect       | verdict      | rej_1 | count | alpha | spread | LR    | LR_p | 1_dist | 0_dist | conv  | model | p     | p_adj | sig_bonf |
|--------------------------|------------|----------|----------|--------------|--------------|-------|-------|-------|--------|-------|------|--------|--------|-------|-------|-------|-------|----------|
| direct_regain            | 0.91       | 0.13     | 1.69     | positive     | inconclusive | False | 429   | 0.04  | 0.2    | 1.19  | 0.14 | 0.74   | 1.57   | True  | nb    | 0.02  | 0.45  | False    |
| direct_disruption        | 0.65       | -0.87    | 2.17     | inconclusive | inconclusive | False | 116   | 0.1   | 0.32   | 0.79  | 0.19 | 1.62   | 1.93   | True  | nb    | 0.4   | 1.0   | False    |
| indirect_regain          | 1.23       | 0.85     | 1.62     | positive     | inconclusive | False | 2006  | 0.01  | 0.1    | 1.71  | 0.1  | 0.56   | 1.56   | True  | nb    | <0.01 | <0.01 | True     |
| indirect_disruption      | 0.39       | -0.31    | 1.09     | inconclusive | inconclusive | False | 526   | 0.01  | 0.08   | 0.06  | 0.4  | 1.2    | 0.98   | True  | nb    | 0.27  | 1.0   | False    |
| interceptions_not_obe    | 0.18       | -0.28    | 0.65     | inconclusive | inconclusive | True  | 1328  | 0.03  | 0.17   | 7.24  | 0.0  | 1.21   | 0.57   | True  | nb    | 0.44  | 1.0   | False    |
| def_actions              | 0.73       | 0.44     | 1.03     | positive     | inconclusive | False | 4405  | 0.02  | 0.13   | 14.7  | 0.0  | 0.51   | 0.98   | True  | nb    | <0.01 | <0.01 | True     |
| dir_def_actions          | 0.87       | 0.19     | 1.55     | positive     | inconclusive | False | 545   | 0.02  | 0.15   | 0.73  | 0.2  | 0.7    | 1.44   | True  | nb    | 0.01  | 0.26  | False    |
| ind_def_actions          | 1.08       | 0.73     | 1.43     | positive     | 1_okay       | False | 2532  | 0.01  | 0.1    | 3.38  | 0.03 | 0.37   | 1.37   | True  | nb    | <0.01 | <0.01 | True     |
| regains                  | 1.18       | 0.82     | 1.53     | positive     | 1_okay       | False | 2435  | 0.01  | 0.1    | 2.66  | 0.05 | 0.47   | 1.47   | True  | nb    | <0.01 | <0.01 | True     |
| disruptions              | 0.46       | -0.17    | 1.08     | inconclusive | inconclusive | False | 642   | 0.0   | 0.05   | 0.01  | 0.46 | 1.07   | 0.98   | True  | nb    | 0.15  | 1.0   | False    |
| fouls                    | 0.73       | -0.57    | 2.04     | inconclusive | inconclusive | False | 149   | 0.05  | 0.22   | 0.39  | 0.27 | 1.36   | 1.83   | True  | nb    | 0.27  | 1.0   | False    |
| beaten_poss              | 0.27       | -1.21    | 1.76     | inconclusive | inconclusive | False | 117   | 0.1   | 0.32   | 0.7   | 0.2  | 1.97   | 1.52   | True  | nb    | 0.72  | 1.0   | False    |
| beaten_mov               | 0.06       | -1.12    | 1.23     | inconclusive | inconclusive | False | 146   | 0.0   | 0.0    | -0.0  | 0.5  | 1.93   | 1.05   | True  | qp    | 0.93  | 1.0   | False    |
| beaten                   | 0.2        | -0.7     | 1.09     | inconclusive | inconclusive | False | 263   | 0.01  | 0.09   | 0.02  | 0.45 | 1.55   | 0.95   | True  | nb    | 0.67  | 1.0   | False    |
| def_mistakes             | 0.39       | -0.42    | 1.2      | inconclusive | inconclusive | False | 412   | 0.06  | 0.24   | 2.77  | 0.05 | 1.29   | 1.07   | True  | nb    | 0.34  | 1.0   | False    |
| interceptions            | 0.23       | -0.22    | 0.68     | inconclusive | inconclusive | True  | 1388  | 0.03  | 0.17   | 6.63  | 0.01 | 1.15   | 0.61   | True  | nb    | 0.32  | 1.0   | False    |
| recoveries               | 0.63       | 0.11     | 1.15     | positive     | inconclusive | False | 1097  | 0.04  | 0.19   | 4.15  | 0.02 | 0.8    | 1.06   | True  | nb    | 0.02  | 0.35  | False    |
| recoveries_not_obe       | 0.49       | -0.04    | 1.02     | inconclusive | inconclusive | False | 727   | 0.0   | 0.06   | 0.02  | 0.44 | 0.96   | 0.93   | True  | nb    | 0.07  | 1.0   | False    |
| stop_possession_danger   | 0.9        | -0.12    | 1.91     | inconclusive | inconclusive | False | 181   | 0.0   | 0.0    | -0.0  | 0.5  | 0.95   | 1.75   | True  | qp    | 0.08  | 1.0   | False    |
| reduce_possession_danger | 0.53       | -0.2     | 1.26     | inconclusive | inconclusive | False | 470   | 0.0   | 0.0    | -0.0  | 0.5  | 1.08   | 1.14   | False | qp    | 0.16  | 1.0   | False    |
| force_backward           | 1.16       | 0.4      | 1.92     | positive     | inconclusive | False | 767   | 0.09  | 0.3    | 14.54 | 0.0  | 0.8    | 1.8    | True  | nb    | <0.01 | 0.06  | False    |

The columns are all essentially the same but now `min` is replaced with `share`. Immediately we can see that the results for this regression model are a lot more varied. Only two metrics have verdicts that are not inconclusive: indirect defensive actions and regains are both given `1_okay`. 

Let us compute the inflation rates given by $\delta$ for this predictor. The SD of `log_share` is about 0.355, so at $\delta=0.25$ the inflation rate is $\exp(0.355\cdot 0.25)-1\approx 9.3\%$ and the deflation rate is $1-\exp(0.355\cdot -0.25)\approx 8.5\%$. For $\delta=0.5$, the inflation rate is about 19.4% and the deflation rate is about 16.3%.

The biggest problem here really is that the CIs are too wide to make any statistically meaningful inferences about the exact estimates of coefficients. Still, the fact that regains, which is a key metric in terms of defensive effectiveness, has a coefficient around 1 is an early sign that OTIP near normalization may be useful. In particular, we can reject $\beta_{\text{share}}=0$ for regains, implying that plain OTIP normalization is not the best normalization even assuming $\beta_{\text{opp poss}}=1$. Furthermore, we can note that eight metrics have `effect = positive`, i.e., near share is associated with higher counts. Also, interceptions have `rej_1 = True`, showing us that OTIP near overcorrects this metric. 

For now, we take this as a preliminary look at what the numbers might look like. A larger sample size will be incredibly beneficial. 

## Further Improvements

### Metric Definition

When defining this metric, one weakness is that it cannot distinguish between different types of "near-ball time". For example, time spent defending zones and pressing without direct engagement is counted the same as time spent engaging in duels or chasing players with the ball. 

Of course, the distance for defining "nearness" could also be modified. Furthermore, it might be more apt to try and define a sensible "defensive zone" around a player. For example, a player is more likely to be expected to engage a ball-carrier in front of their line rather than past it, so it may be unfair to count time when the ball is behind their line, which is technically within range but which most players would not be expected to challenge.

Still, at a certain point, this sort of thinking is better suited for a more model-based approach like DefR. If anything, looking at individual differences between these normalizations can still provide an additional piece of data for a player's playstyle and offer another perspective when computing a player's defensive ability.

### Regression Models

We have already mentioned the major limitations of our regression models, namely the small sample size. This leads to wide CIs, as well as problems with clustering when estimating the effect of possession. Also, note that $\beta_{\text{share}}$ mixes exposure to the ball with direct engagement. Engaging itself generates near-ball time, and more aggressive defenders may position closer to the ball, so $\beta_{\text{share}}$ may be somewhat inflated. Excluding the seconds around each engagement from near-ball time would be a way to test this. Furthermore, we tested 21 metrics, so some individual results may be due to chance. Our pre-specified metrics were regains and disruptions. For regains, the positive effect of near share survives a Bonferroni correction across all 21 tests; disruptions was inconclusive. Results for other metrics should be treated as exploratory.

Beyond that, I want to mention a couple of potential extensions once this test is done with a large enough sample. Once good estimates of the $\beta$ values are available, various adjustments similar to PAdj can be done to manage any potential over/undercorrection.

Another interesting potential application is to use these expected count models themselves to define a baseline. For example, you can define a rudimentary "expected regains" model using the formula and see if players over- or underperform their expected stats given their minutes, possession faced, and near share. 

I encourage anyone with access to more SkillCorner data to run the regressions and play around with the metrics. Let me know if you find anything interesting!
