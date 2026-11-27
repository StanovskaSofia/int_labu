# Secrets
Create before `docker compose up`:
    openssl rand -base64 24 > secrets/db_password
    openssl rand -base64 48 > secrets/jwt_secret_key
Files are not committed (see .gitignore). On Windows use the PowerShell script from the project README.