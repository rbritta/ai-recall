# Incident review: fleet console outage, 28 November 2026

SEV1, 47 minutes. Customers could not open the fleet console; the robots kept working.

## Timeline

- 09:12 UTC: the certificate of the console's public endpoint expired. Browsers refused to connect.
- 09:20: the first customer reports reach support. The uptime check did not alert: it only checked
  that the port answered.
- 09:31: the primary on call finds the expired certificate.
- 09:59: a new certificate is deployed and the console is back.

## What we change

- Certificates renew automatically, 30 days before they expire, and an alert fires at 14 days.
- The uptime check validates the certificate, not only the port.
- Support gets a status page they can update without engineering.
