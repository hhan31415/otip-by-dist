# Stat Normalization by Ball Distance and Time Out of Possession

## Introduction

When working with player stats, it is well known that raw numbers oftentimes do little to help in understanding a player's actual capabilities. Even if normalized by time (e.g. per 90), a player may be unfairly penalized or benefitted by their club's playstyle or share of possession. This is especially the case for defensive stats, where increasing a player's defensive metrics like clearances and tackles often depend on how much the opposition attacks.

A variety of football data providers have found methods of normalization. In 2014 StatsBomb introduced their Possession-Adjusted (PAdj) that normaize by possession share. In particular, they used a sigmoid function to level out cases of extreme possession disparity. SkillCorner uses Time in Possession (tip) or Opponent Time in Possession (otip) for their normalizations.

When looking at raw PAdj or tip metrics, however, there is no way to normalize "responsibility". For example, a team that presses higher and more often will spend more of their out of possession share in the opposition half, reducing the time which allows a defender to make defensive actions. 

We can solidify observation by looking at how various normalized metrics correlate with time spent near the ball. The following table is a list of correlation tests done on a set of 164 midfielders within SkillCorner's open data meeting a minutes threshold, between defensive metrics normalized per90 or per15top (time out of possession), and their out-of-possession share of time near the ball (i.e., their minutes out of possession near the ball divided by minutes out of possession when they were on the pitch). 

| metric              | spearman_top_r | spearman_top_q | spearman_p90_r | spearman_p90_q | pearson_top_r | pearson_top_q | pearson_p90_r | pearson_p90_q |
|---------------------|----------------|----------------|----------------|----------------|---------------|---------------|---------------|---------------|
| indirect_regain     | 0.72           | 0.0            | 0.72           | 0.0            | 0.72          | 0.0           | 0.72          | 0.0           |
| ind_def_actions     | 0.72           | 0.0            | 0.72           | 0.0            | 0.75          | 0.0           | 0.75          | 0.0           |
| def_actions         | 0.71           | 0.0            | 0.71           | 0.0            | 0.73          | 0.0           | 0.73          | 0.0           |
| regains             | 0.69           | 0.0            | 0.7            | 0.0            | 0.69          | 0.0           | 0.7           | 0.0           |
| indirect_disruption | 0.42           | 0.0            | 0.42           | 0.0            | 0.48          | 0.0           | 0.48          | 0.0           |
| disruptions         | 0.42           | 0.0            | 0.42           | 0.0            | 0.49          | 0.0           | 0.49          | 0.0           |
| fouls               | 0.25           | 0.0            | 0.25           | 0.0            | 0.28          | 0.0           | 0.28          | 0.0           |
| direct_disruption   | 0.05           | 0.58           | 0.05           | 0.58           | 0.11          | 0.18          | 0.11          | 0.19          |
| direct_regain       | 0.21           | 0.01           | 0.22           | 0.01           | 0.24          | 0.0           | 0.24          | 0.0           |
| dir_def_actions     | 0.23           | 0.0            | 0.24           | 0.0            | 0.24          | 0.0           | 0.25          | 0.0           |
| beaten_poss         | -0.02          | 0.88           | -0.02          | 0.85           | 0.05          | 0.52          | 0.05          | 0.5           |
| def_mistakes        | 0.01           | 0.89           | 0.01           | 0.93           | 0.07          | 0.44          | 0.07          | 0.42          |
| beaten              | -0.21          | 0.01           | -0.21          | 0.01           | -0.12         | 0.16          | -0.11         | 0.19          |
| beaten_mov          | -0.28          | 0.0            | -0.28          | 0.0            | -0.22         | 0.01          | -0.2          | 0.01          |

We will more clearly define the metrics and procedures later. The key here is that a number of normalized defensive metrics have a moderate to strong correlation with near-ball share and this correlation is significant after FDR-adjustment, across both normalizations and both Spearman and Pearson correlation tests. 

Thus if we want to ask, "when a player is faced with a defensive oppertunity, how effective are they?", we want to remove this source of bias. One potential solution for this is to not only normalize by possession, but also some metric of responsibility. This has been done at Statsbomb recently. This year, they developed a model-focused approach by computing what they called "Defensive Responsibility" (DefR) which assigns for each event, defensive accountability towards the defending players. Combining these metrics with value stats like On-Ball Value (OBV) can provide a metric which defines a player's defensive contribution compared to their expectation, and can be compared across players.

This project proposes a metric in a similar spirit to DefR, but reliant more metrics derived from raw stats and numbers rather than models. There are a number of ways to do this, and this project implements a simpler option as a proof of concept. The idea is that for each player, we count the time they spend out of posession "near" the active ball, e.g. within 10 meters. This can be used like otop and p90 to normalize data while hopefully removing near-ball share bias. While it is not as sophisicated and encompassing as a metric like DefR, one benefit is that this metric, which we can call Time Out of Possession Near (top_near), is not dependent on models of responsibility, defensive shape, etc. 

Currently, SkillCorner has the best tracking data to compute this sort of metric. Thus we will compute and analyze these stats using the 20 matches given by SkillCorner's open data. We will then do similar correlation tests to see how effective it is at removing this bias, and note differences between positions and defensive metrics during this process.

## Computation

The [Jupyter notebook](actions_by_top.ipynb) explains the details of computing this metric, though it is a pretty standard custom metric derived from tracking data. The full code is at [actions_by_top_py](actions_by_top.py). The resulting data gives the full aggregated player data for each player in the SkillCorner open data, their defensive metrics, and their normalized versions (p90, ptop, ptop_near).

A few notable decisions for this metric. First, I chose "nearness" at 10 meters. This number of course could and should be adjusted to a number that best fits a reasonable distance for defensive engagements, but for the sake of testing I felt this was a good starting point. I also put a maximum height of 2.5 meters above the ground to not penalize times when the ball is too high to reach. So we can imagine a 2.5 meter tall, 10 meter radius cylindar around each player, and we track each frame that the ball enters this area when it is active and that player's team is out of possession. I used SkillCorner's flags for when a ball was not in that player's possession. Note that SkillCorner also has events where neither team is in possession; we count these loose ball moments as well. 

A slight discrepency came up in that a decent share defensive engagements begin in frames where the tracking data says a player's own team has the ball. Some of this could result from chaotic moments of possession, but it is possible that there may be a timing discrepency or a disparity between what "in possession" means for the tracking and event data for SkillCorner. In either case, we gave a 3 second window around each "out of possession" frame from tracking that still counts as "out of possession". Basically the spirit of this metric is to count times when a defender could potentially make a defensive action. This allowed a bigger share of defensive engagements to occur in "out of possession" moments as desired.

As a note, we use "out of possession" while SkillCorner traditionally uses opponent time in possession. 

## Analysis

First, it is important to note that each player, even when playing a full 90, often spends less than 15 minutes near the ball. Thus this metric should really be used from a decent stretch of matches

The key purpose of this metric is to remove any potential bias towards players with more share of their team's top. 



## Further Improvements

For example, oftentimes a player is more responsible for defending against 


In a sense, we are crafting a version of DefR without the help of models. 
