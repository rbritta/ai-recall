# Database

## Backups

A full backup of the main database runs every night at 02:00 UTC and is kept for 35 days. Write-ahead
logs are shipped continuously, so point-in-time recovery covers the last 14 days.

## Restoring

Restores go to a new instance, never over the live one. Follow the restore checklist in the vault,
compare row counts with the source, and only then switch the application over.

## Replicas

There are two read replicas. An alert fires when replica lag passes 30 seconds for five minutes in a
row. Heavy reports must use a replica, never the primary.

## Migrations

Migrations must be backward compatible with the previous release, because the canary runs old and new
code side by side. Dropping a column takes two releases: stop using it, then drop it.
