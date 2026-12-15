# Deploying

## The release train

The backend ships every Tuesday and Thursday at 15:00 UTC. A change is on the train when its pull
request is merged by 12:00 UTC the same day and its checks are green.

## Canary

A release first goes to the canary pool, 5% of the traffic, for 30 minutes. The deploy bot promotes it
when the error rate and the p95 latency stay within 10% of the previous release. Otherwise it stops and
pages the release captain.

## Rolling back

    deployctl rollback --to previous --service api

Rolling back is always allowed, without asking anyone. Write in #releases what you rolled back and why.

## Feature flags

Anything risky ships dark behind a flag and is turned on later, per customer, from the flags console.
