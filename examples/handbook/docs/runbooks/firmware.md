# Firmware updates

Firmware goes out over the air in stages: 5% of the fleet on day one, 25% on day three, everyone on
day seven, if the crash rate of the updated robots stays at or below the old version's.

Every image is signed. The signing keys live in a hardware security module, and two people from
different teams must approve a release before it can be signed.

A robot that fails to boot a new image falls back to the previous one on its own and reports it.
