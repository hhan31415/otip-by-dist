# Stat Normalization by Ball Distance and Time Not in Possession

## Introduction

When working with player stats, it is well known that raw numbers oftentimes do little to help in understanding a player's actual capabilities. Even if normalized by time (e.g. per 90), a player may be unfairly penalized or benefitted by their club's playstyle or share of possession. This is especially the case for defensive stats, where increasing a player's defensive metrics like clearances and tackles often depend on how much the opposition attacks.

A variety of football data providers have found methods of normalization. In 2014 StatsBomb introduced their Possession-Adjusted (PAdj) that normaize by possession share. In particular, they used a sigmoid function to level out cases of extreme possession disparity. SkillCorner uses Time in Possession (tip) or Opponent Time in Possession (otip) for their normalizations.

This year, StatsBomb developed a more model-focused approach by computing what they called "Defensive Responsibility" (DefR) which assigns for each event, defensive accountability towards the defending players. Combining these metrics with value stats like On-Ball Value (OBV) can provide a metric which defines a player's defensive contribution compared to their expectation, and can be compared across players.

While this is a powerful tool, it relies heavily on models of "expectation" and "ball value". Of course, there is no inherent problem with this as long as the models are accurate. But it is not a bad exercise to figure out comparable metrics using raw stats. When looking at raw PAdj or tip metrics, however, there is no way to normalize "responsibility". For example, a team that presses higher and more often will spend more of their out of possession share in the opposition half, reducing the time which allows a defender to make defensive actions. 

We can solidify observation by looking at how various normalized metrics correlate with time spent near the ball. The following table is a list of correlation tests done on a set of 164 midfielders within SkillCorner's open data meeting a minutes threshold, between defensive metrics normalized per90 or per15top (time out of possession), and their out-of-possession share of time near the ball (i.e., their minutes out of possession near the ball divided by minutes out of possession when they were on the pitch). 

We will more clearly define the metrics and procedures later. The key here is that a number of defensive metrics have a moderate to strong correlation and are significant after FDR-adjustment, across both normalizations and both Spearman and Pearson correlation tests. Thus we can see that these normalizations can have a bias towards players who tend to be near the ball more often when out of possession.

But if we want to ask, "when a player is faced with a defensive oppertunity, how effective are they?", we want to remove this source of bias. One potential solution for this is to not only normalize by possession, but also by distance to the ball. There are a number of ways to do this, and this project implements a simpler option as a proof of concept. The idea is that we count for each player the time they spend out of posession "near" the ball, e.g. within 10 meters. 

Currently, SkillCorner has the best tracking data to compute this sort of metric. Thus we will compute and analyze these stats using the 20 matches given by SkillCorner's open data. We will then do similar correlation tests to see how effective it is at removing this bias, and note differences between positions and defensive metrics during this process.

## Analysis

First, it is important to note that each player, even when playing a full 90, often spends less than 15 minutes near the ball. Thus this metric should really be used from a decent stretch of matches

The key purpose of this metric is to remove any potential bias towards players with more share of their team's top. 



## Further Improvements

For example, oftentimes a player is more responsible for defending against 


In a sense, we are crafting a version of DefR without the help of models. 
