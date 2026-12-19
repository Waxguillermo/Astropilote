# Security Policy

## Local-First Deployment Model

**AstroPilote is designed for single-user, local-first execution** bound to `127.0.0.1:8000`.

- Configuration write endpoints (`POST /api/config/key`, `POST /api/config/llm`) update your local `.env` file (`0o600` permissions) and are restricted to direct loopback clients (`127.0.0.1`, `::1`, `localhost`). Requests carrying `X-Forwarded-For` or `Forwarded` headers are rejected with HTTP `403`.
- **Do not expose AstroPilote directly to the public internet without placing an authenticating reverse proxy in front of it** and disabling or blocking `/api/config/*`.
- Never commit `.env` files or API keys.

## Built-in Protections

- Strict loop/token/cost budgets and tool timeouts in `src/astropilote/agent/harness.py`.
- Prompt-injection guardrails and post-generation deterministic verification in `src/astropilote/agent/validator.py`.
- Formula-injection sanitization for CSV exports (`src/astropilote/export.py`), RFC 5545 escaping for `.ics`, strict base64 validation and upload size caps for Sky Vision, and HTTP security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`).

## Reporting a Vulnerability

If you discover a security vulnerability, please **do not** open a public issue. Instead, report it privately via GitHub Security Advisories on this repository so we can investigate and patch it promptly.
