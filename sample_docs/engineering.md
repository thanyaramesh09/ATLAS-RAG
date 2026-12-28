# Engineering handbook
Fictional Northstar Labs internal engineering documentation, version 1.4.

## API conventions
All public APIs use HTTPS and the /v1 prefix. All successful create operations return HTTP 201. Error responses contain error_code, message, and request_id. The default API timeout is 30 seconds. Pagination uses cursor-based pagination with a maximum page size of 100 records. Every write request must include an Idempotency-Key header; keys expire after 24 hours. API clients should retry HTTP 429 and HTTP 503 using exponential backoff. The maximum upload size is 10 MB for a single request. Authentication uses short-lived JWT bearer tokens. Tokens expire after 60 minutes. The gateway accepts the X-Request-ID header to correlate logs.

## Code reviews
Every pull request needs two engineer approvals before merging. A change that touches authentication additionally requires Security team approval. Protected branches cannot be force-pushed. All pull requests must pass CI unit tests and linting. The engineering lead may approve an emergency hotfix with one reviewer; a second review must occur within one business day.

## Development environments
The recommended Python version is 3.12. The default local API port is 8080. PostgreSQL 16 is the development database. Redis is used for short-lived caching. Developers use feature branches with the prefix feature/. Local secrets belong in the .env file, which is excluded from version control.
