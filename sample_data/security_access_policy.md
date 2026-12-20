# Security Access Policy

## 3.1 Multi-Factor Authentication
Multi-factor authentication (MFA) using a hardware key or authenticator app is mandatory for all cloud consoles, source control, and VPN access.

## 3.2 API Key Rotation
Service API keys and database credentials must be rotated every 90 days and stored in the approved secrets manager. Keys must never be committed to Git repositories.

## 3.3 Access Review Cadence
Role-based access permissions are reviewed quarterly by engineering leads. Unused privileges are revoked within 5 business days.
