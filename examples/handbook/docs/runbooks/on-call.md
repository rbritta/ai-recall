# On call

## Rotation

One primary and one secondary per week. The handoff is Monday at 10:00 UTC, in the #on-call channel,
with the open incidents and anything flapping.

## Severity

- SEV1: customers cannot use the robots or the fleet console. Page the incident commander at once.
- SEV2: a major feature is broken or degraded for many customers.
- SEV3: a minor feature is broken, with a workaround.
- SEV4: cosmetic.

## Escalation

If the primary does not acknowledge a page in 10 minutes, it goes to the secondary, and after another
10 minutes to the engineering manager. Nobody is blamed for escalating.

## After an incident

Every SEV1 and SEV2 gets a written review within five working days: timeline, impact, what helped, what
did not, and follow-up actions with owners. We track MTTR per quarter.
