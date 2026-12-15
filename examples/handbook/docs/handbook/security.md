# Security policy

## Credentials

Service credentials and API keys are rotated every 90 days. The secrets live in the vault; nobody keeps
them in code, chat or tickets. A key that was pasted somewhere it should not be is revoked the same day,
whatever its age.

Personal passwords are at least 14 characters and unique per site. Use the company password manager.

## Second factor

Every account that supports it has a second factor. A hardware key is required for the identity portal,
the cloud consoles and the release pipeline.

## Laptops

Disk encryption stays on. A lost or stolen laptop is reported to #help-it within one hour, so it can be
wiped remotely.

## Reporting

Suspicious email goes to the "Report phishing" button. A suspected incident goes to the security
on-call through the pager, at any hour. Reporting a mistake early is never punished; hiding it is.
