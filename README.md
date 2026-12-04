# Stat Normalization by Ball Distance and Opponent Time in Possession

## Introduction

When working with player stats, it is well known that raw numbers oftentimes do little to help in understanding a player's actual capabilities. Even if normalized by time (e.g. per 90), a player may be unfairly penalized or benefited by their club's playstyle or share of possession. This is especially the case for defensive stats, where metrics like clearances and tackles often depend on how much the opposition attacks.

A variety of football data providers have developed methods of normalization. In 2014, StatsBomb introduced [Possession-Adjusted (PAdj) metrics](https://blogarchive.statsbomb.com/articles/soccer/introducing-possession-adjusted-player-stats/), which normalize by possession share. In particular, they use a sigmoid function to level out cases of extreme possession disparity. SkillCorner uses Time in Possession (TIP) or Opponent Time in Possession (OTIP) for its normalizations.

However, neither PAdj nor TIP/OTIP normalization accounts for "responsibility". For example, a centre-back in a high-pressing team spends more of their team's out-of-possession time far from the ball, compared to a centre-back in a low block. Normalizing both by the same OTIP penalizes the first.

We can test this observation by looking at how various normalized metrics correlate with time spent near the ball. The following table lists correlation tests on a set of 74 midfielders in SkillCorner's open data who meet a minutes threshold. Each test is between a defensive metric, normalized per 90 or per 10 minutes of opponent time in possession (OTIP), and the player's near-ball share: their OTIP minutes near the ball divided by their total minutes played.

| metric                   | spearman_otip_r | spearman_otip_q | spearman_p90_r | spearman_p90_q | pearson_otip_r | pearson_otip_q | pearson_p90_r | pearson_p90_q |
|--------------------------|----------------|----------------|----------------|----------------|---------------|---------------|---------------|---------------|
| ind_def_actions          | 0.41           | 0.0            | 0.48           | 0.0            | 0.47          | 0.0           | 0.55          | 0.0           |
| indirect_regain          | 0.41           | 0.0            | 0.46           | 0.0            | 0.41          | 0.0           | 0.5           | 0.0           |
| regains                  | 0.37           | 0.01           | 0.44           | 0.0            | 0.39          | 0.0           | 0.47          | 0.0           |
| def_actions              | 0.3            | 0.05           | 0.36           | 0.01           | 0.31          | 0.02          | 0.4           | 0.0           |
| stop_possession_danger   | 0.26           | 0.1            | 0.3            | 0.04           | 0.14          | 0.33          | 0.18          | 0.18          |
| force_backward           | 0.25           | 0.11           | 0.29           | 0.04           | 0.36          | 0.01          | 0.38          | 0.0           |
| fouls                    | 0.23           | 0.15           | 0.24           | 0.1            | 0.17          | 0.25          | 0.21          | 0.14          |
| def_mistakes             | 0.22           | 0.15           | 0.24           | 0.1            | 0.29          | 0.04          | 0.32          | 0.02          |
| beaten_poss              | 0.22           | 0.15           | 0.23           | 0.1            | 0.26          | 0.05          | 0.28          | 0.04          |
| indirect_disruption      | 0.19           | 0.22           | 0.23           | 0.1            | 0.33          | 0.02          | 0.36          | 0.0           |
| direct_regain            | 0.18           | 0.25           | 0.22           | 0.11           | 0.17          | 0.25          | 0.21          | 0.14          |
| beaten_mov               | 0.16           | 0.28           | 0.16           | 0.23           | 0.14          | 0.34          | 0.16          | 0.25          |
| dir_def_actions          | 0.16           | 0.28           | 0.19           | 0.16           | 0.08          | 0.61          | 0.12          | 0.34          |
| beaten                   | 0.15           | 0.28           | 0.16           | 0.23           | 0.27          | 0.05          | 0.29          | 0.03          |
| disruptions              | 0.15           | 0.28           | 0.2            | 0.15           | 0.2           | 0.19          | 0.25          | 0.06          |
| recoveries               | 0.15           | 0.28           | 0.21           | 0.13           | 0.13          | 0.36          | 0.19          | 0.18          |
| reduce_possession_danger | 0.11           | 0.41           | 0.13           | 0.31           | 0.11          | 0.45          | 0.15          | 0.27          |
| recoveries_not_obe       | 0.08           | 0.57           | 0.11           | 0.43           | 0.05          | 0.75          | 0.1           | 0.42          |
| interceptions            | 0.0            | 0.99           | 0.06           | 0.66           | -0.03         | 0.79          | 0.02          | 0.93          |
| interceptions_not_obe    | 0.0            | 0.99           | 0.05           | 0.69           | -0.04         | 0.75          | 0.0           | 0.98          |
| direct_disruption        | -0.09          | 0.5            | -0.08          | 0.56           | -0.17         | 0.25          | -0.13         | 0.32          |

We will more clearly define the metrics and procedures later. The key here is that a number of normalized defensive metrics have a moderate correlation with near-ball share and this correlation is significant after FDR adjustment, across both normalizations and both Spearman and Pearson correlation tests. Indirect actions and regains are among these.

Thus if we want to ask, "when a player is faced with a defensive opportunity, how effective are they?", we want to remove this source of bias. One potential solution is to normalize not only by possession, but also by some measure of responsibility. StatsBomb has recently done this. This year, they developed a model-focused approach by computing what they call ["Defensive Responsibility" (DefR)](https://www.hudl.com/blog/defensive-responsibility-defr-statsbomb), which assigns, for each event, defensive accountability to the defending players. Combining these metrics with value stats like On-Ball Value (OBV) can produce a measure of a player's defensive contribution relative to expectation that can be compared across players.

This project proposes a metric in a similar spirit to DefR, but relying on raw counts and tracking-derived quantities rather than models. There are a number of ways to do this, and this project implements a simpler option as a proof of concept. The idea is that for each player, we count the time they spend "near" the ball while the opponent is in possession, e.g. within 10 meters. This can be used like OTIP and p90 to normalize data while hopefully removing near-ball share bias. While it is not as sophisticated and encompassing as a metric like DefR, one benefit is that this metric, which we can call Opponent Time in Possession Near (`otip_near`), is not dependent on models of responsibility, defensive shape, etc. 

To compute this metric, we need every position of every player at every frame, which is provided by SkillCorner's tracking data. Thus we will compute and analyze these stats using the 20 matches in SkillCorner's open data. We will then do similar correlation tests to see how effective it is at removing this bias, and note differences between positions and defensive metrics during this process.

## Computation

The [Jupyter notebook](actions_by_top.ipynb) explains the details of computing this metric, though it is a pretty standard custom metric derived from tracking data. The full code is at [actions_by_top.py](actions_by_top.py). The resulting data gives the full aggregated player data for each player in the SkillCorner open data, their defensive metrics, and their normalized versions (`p90`, `p10otip`, `p10otip_near`).

A few notable decisions went into this metric. First, I chose "nearness" at 10 meters. This number of course could and should be adjusted to a number that best fits a reasonable distance for defensive engagements, but for the sake of testing I felt this was a good starting point. I also put a maximum height of 2.5 meters above the ground to not penalize times when the ball is too high to reach. So we can imagine a 2.5-meter-tall, 10-meter-radius cylinder around each player, and we track each frame that the ball enters this area while the opposing team is in possession. I used SkillCorner's tracking possession flags for this. Note that SkillCorner's tracking data only marks neither team as in possession during stoppages (throw-ins, free kicks, the ball out of play, etc.); contested moments are assigned to one of the two teams. So frames with no team in possession are treated as dead ball and excluded. 

A slight discrepancy came up: a decent share of defensive engagements begin in frames where the tracking data says a player's own team has the ball. Some of this could result from chaotic moments of possession, but there may also be a timing discrepancy or a difference between what "in possession" means in SkillCorner's tracking and event data. In either case, we use a 3-second window (1.5 seconds on either side) around each "opponent in possession" frame from tracking that still counts as OTIP (though never extending into dead-ball frames). Basically the spirit of this metric is to count times when a defender could potentially make a defensive action. This allowed a bigger share of defensive engagements to occur in OTIP moments as desired.

As a note, one might want to normalize by "time out of possession" rather than OTIP, to also include moments when neither team has the ball. However, since SkillCorner's tracking data only has neither team in possession during stoppages, the two are the same once dead-ball frames are removed, so we use SkillCorner's usual OTIP. We still count defensive actions that are not On-Ball Engagements (OBEs), SkillCorner's defensive actions against an opponent in possession (for example, a large majority of interception events are not OBEs, and we want to count these). Still, note that the `otip_near` normalization fits better with OBEs since they're the metrics that depend on having a nearby opposition player in possession.

Finally, let us define the actual defensive metrics. Most come directly from SkillCorner's definitions. For each OBE event that results in a change of possession, there are five distinct `end_type` values: direct/indirect regains/disruptions, and fouls. Each OBE event also has a number of outcome attributes, of which we are interested in `beaten_by_possession`, `beaten_by_movement`, `stop_possession_danger`, `reduce_possession_danger`, and `force_backward`. As mentioned, we also count non-OBE events; the vast majority that don't coincide with what we've mentioned are either recoveries or interceptions. We make sure not to double count interceptions that are also OBEs. We count the sum of all regains, disruptions, and interceptions as defensive actions (`def_actions`) and all `beaten_by` and fouls events as defensive mistakes (`def_mistakes`). Recoveries are generally a lot more passive and often don't occur near when engagements occur, so we don't count these in defensive actions and count them separately. Exact computations can be found in the code/notebook.

Note that we are not necessarily trying to normalize all of these metrics; the ones we are most interested in are regains and disruptions which we hypothesize depend more on time near the ball. But seeing how this normalization affects other metrics could be useful.

## Analysis

Now, the key purpose of this metric is to remove any potential bias towards players with a greater share of time near the ball while the opponent is in possession. Recall in our introduction we ran correlation tests between near share and metrics normalized with OTIP and p90. As a note, those were just midfielders, for a couple of reasons. First, near share already differs a lot between positions, with CBs having the lowest at around 7%, FBs at 10%, and other outfield positions hovering near 13%-14%. Since defenders spend less time near the ball, naturally correlation tests will just reveal positional differences. Thus it was better to stick with one position, and midfielders had a better sample size than defenders. Of course, even within positions there are different archetypes that might influence near share, but for now we treat this as a preliminary test.

Let us see what happens when we run Spearman correlation tests using our `otip_near` normalization:

| metric                   | spearman_otip_near_r | spearman_otip_near_q | spearman_otip_r | spearman_otip_q | spearman_p90_r | spearman_p90_q |
|--------------------------|---------------------|---------------------|----------------|----------------|----------------|----------------|
| ind_def_actions          | 0.14                | 0.68                | 0.41           | 0.0            | 0.48           | 0.0            |
| indirect_regain          | 0.12                | 0.68                | 0.41           | 0.0            | 0.46           | 0.0            |
| regains                  | 0.12                | 0.68                | 0.37           | 0.01           | 0.44           | 0.0            |
| def_actions              | 0.03                | 0.83                | 0.3            | 0.05           | 0.36           | 0.01           |
| stop_possession_danger   | 0.19                | 0.68                | 0.26           | 0.1            | 0.3            | 0.04           |
| force_backward           | 0.09                | 0.68                | 0.25           | 0.11           | 0.29           | 0.04           |
| fouls                    | 0.15                | 0.68                | 0.23           | 0.15           | 0.24           | 0.1            |
| def_mistakes             | 0.09                | 0.68                | 0.22           | 0.15           | 0.24           | 0.1            |
| beaten_poss              | 0.15                | 0.68                | 0.22           | 0.15           | 0.23           | 0.1            |
| indirect_disruption      | 0.04                | 0.83                | 0.19           | 0.22           | 0.23           | 0.1            |
| direct_regain            | 0.05                | 0.83                | 0.18           | 0.25           | 0.22           | 0.11           |
| beaten_mov               | 0.12                | 0.68                | 0.16           | 0.28           | 0.16           | 0.23           |
| dir_def_actions          | -0.04               | 0.83                | 0.16           | 0.28           | 0.19           | 0.16           |
| beaten                   | 0.06                | 0.78                | 0.15           | 0.28           | 0.16           | 0.23           |
| disruptions              | -0.06               | 0.78                | 0.15           | 0.28           | 0.2            | 0.15           |
| recoveries               | -0.09               | 0.68                | 0.15           | 0.28           | 0.21           | 0.13           |
| reduce_possession_danger | -0.03               | 0.83                | 0.11           | 0.41           | 0.13           | 0.31           |
| recoveries_not_obe       | -0.1                | 0.68                | 0.08           | 0.57           | 0.11           | 0.43           |
| interceptions            | -0.17               | 0.68                | 0.0            | 0.99           | 0.06           | 0.66           |
| interceptions_not_obe    | -0.19               | 0.68                | 0.0            | 0.99           | 0.05           | 0.69           |
| direct_disruption        | -0.15               | 0.68                | -0.09          | 0.5            | -0.08          | 0.56           |

We can see that the correlation for most of the metrics with heavy near-share bias goes down when using this normalization, which is exactly what we wanted. Similarly with Pearson tests:

| metric                   | pearson_otip_near_r | pearson_otip_near_q | pearson_otip_r | pearson_otip_q | pearson_p90_r | pearson_p90_q |
|--------------------------|--------------------|--------------------|---------------|---------------|---------------|---------------|
| ind_def_actions          | 0.14               | 0.57               | 0.47          | 0.0           | 0.55          | 0.0           |
| indirect_regain          | 0.1                | 0.71               | 0.41          | 0.0           | 0.5           | 0.0           |
| regains                  | 0.09               | 0.71               | 0.39          | 0.0           | 0.47          | 0.0           |
| force_backward           | 0.16               | 0.53               | 0.36          | 0.01          | 0.38          | 0.0           |
| indirect_disruption      | 0.15               | 0.53               | 0.33          | 0.02          | 0.36          | 0.0           |
| def_actions              | -0.06              | 0.74               | 0.31          | 0.02          | 0.4           | 0.0           |
| def_mistakes             | 0.07               | 0.72               | 0.29          | 0.04          | 0.32          | 0.02          |
| beaten                   | 0.1                | 0.71               | 0.27          | 0.05          | 0.29          | 0.03          |
| beaten_poss              | 0.15               | 0.53               | 0.26          | 0.05          | 0.28          | 0.04          |
| disruptions              | -0.07              | 0.72               | 0.2           | 0.19          | 0.25          | 0.06          |
| direct_regain            | 0.03               | 0.88               | 0.17          | 0.25          | 0.21          | 0.14          |
| fouls                    | 0.01               | 0.97               | 0.17          | 0.25          | 0.21          | 0.14          |
| stop_possession_danger   | -0.06              | 0.74               | 0.14          | 0.33          | 0.18          | 0.18          |
| beaten_mov               | -0.01              | 0.97               | 0.14          | 0.34          | 0.16          | 0.25          |
| recoveries               | -0.16              | 0.53               | 0.13          | 0.36          | 0.19          | 0.18          |
| reduce_possession_danger | -0.08              | 0.71               | 0.11          | 0.45          | 0.15          | 0.27          |
| dir_def_actions          | -0.12              | 0.66               | 0.08          | 0.61          | 0.12          | 0.34          |
| recoveries_not_obe       | -0.24              | 0.2                | 0.05          | 0.75          | 0.1           | 0.42          |
| interceptions            | -0.24              | 0.2                | -0.03         | 0.79          | 0.02          | 0.93          |
| interceptions_not_obe    | -0.25              | 0.2                | -0.04         | 0.75          | 0.0           | 0.98          |
| direct_disruption        | -0.31              | 0.15               | -0.17         | 0.25          | -0.13         | 0.32          |

I don't want to make too many specific observations since these tests are done with a small sample size from 20 matches (so minutes played is very low) within one league (the A-League). But one key aspect to watch out for is that part of this drop is built into the correlation. Each `otip_near` metric is computed by count / OTIP, and near share is computed as OTIP / total minutes. So when near share goes up, oftentimes this is due to OTIP going up, and thus `otip_near` goes down. 


But it seems the normalization is largely successful in reducing bias towards near share, with metrics that have a substantial bias reduced considerably. In particular, indirect defensive actions have the highest Spearman and Pearson r values for both normalizations, and are reduced to r=0.14 for both Spearman/Pearson when normalized by `otip_near`. 

This is all fairly surface-level testing, but it's the best I could do with the given data. With a larger sample size, we can distinguish between various positions and even position types (for example, [Shield vs Spear CBs](https://skillcorner.com/articles/contextual-scouting-the-art-of-complimentary-squad-building-1-2)). But as a first step, I believe this metric has at least shown itself to be potentially interesting in a number of situations.

## Further Improvements

I'd like to mention a couple of potential improvements and modifications that I think could be useful. 

First, one potential weakness of this metric is that it cannot distinguish between different types of "near-ball time". For example, time spent defending zones and pressing without direct engagement is counted the same as time spent engaging in duels or chasing players with the ball. More generally, I mentioned that even within a position, archetypes might affect these correlation tests. For example, in our example of midfielders, a 6, 8, and 10 are all midfielders with different approaches to defending and pressing. So perhaps our observations are a result of this archetypal difference rather than near share. In any case, testing along these lines could be useful.

Of course, the distance for defining "nearness" could also be modified. Furthermore, it might be more apt to try and define a sensible "defensive zone" around a player. For example, a player is more likely to be expected to engage a ball-carrier in front of their line rather than past it, so a chunk of nearby minutes might be credited to, for example, an attacking midfielder right behind the opposing offensive line waiting for a counter, which is time when he is not really expected to engage.

Still, at a certain point, this sort of thinking is better suited for a more model-based approach like DefR. That said, I think a raw-numbers question like "how many engagements does a player make out of possession?" is better normalized by `otip_near` than by OTIP or p90. If anything, looking at individual differences between these normalizations can still provide an additional piece of data for a player's playstyle and offer another perspective when computing a player's defensive ability.

I recommend anyone with access to an extensive amount of SkillCorner data to experiment and play around with these metrics. Let me know if you find anything interesting!
