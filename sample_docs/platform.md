# Platform operations
## Deployments
The standard production deployment window is Tuesday through Thursday from 10:00 to 16:00 IST. Friday deployments require approval from the platform lead. Deployments begin with a canary serving 10 percent of traffic. The canary runs for 15 minutes before full rollout. If the error rate exceeds 2 percent during a rollout, the deployment automatically rolls back. Successful deploys are recorded in the RELEASES channel. The service health endpoint is /health.

## Observability
Prometheus collects metrics and Grafana displays dashboards. Logs are searchable in the centralized log explorer for 30 days. A trace can be found using the request_id. The uptime target for customer-facing services is 99.9 percent monthly. Page on-call when HTTP 5xx exceeds 5 percent for five consecutive minutes.

## Backups and recovery
Production database backups run every night at 02:00 UTC. Backups are retained for 35 days. The recovery point objective (RPO) is 24 hours; the recovery time objective (RTO) is four hours. Recovery drills take place every quarter. Backup restoration is limited to the platform on-call role.
