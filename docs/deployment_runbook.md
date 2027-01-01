# Agentic HRMS — Production Deployment & Cutover Runbook

## 1. Deployment Architecture
- **Frontend & Runtime:** Streamlit Community Cloud running [`frontend/app.py`](../frontend/app.py) with **direct in-process services** (no separate FastAPI server required).
- **Database:** Neon PostgreSQL (`production` branch) accessed via SQLAlchemy 2.x + `psycopg` 3.x.
- **Vector Store:** Local ChromaDB index rebuilt automatically from tracked PDFs in `data/hr_policies/` when empty.
- **Recommended Python version:** **Python 3.12** (set in Streamlit Cloud deployment settings).
- **Streamlit error safety:** `.streamlit/config.toml` sets `showErrorDetails = false` and `[logger] level = "error"`.

> **Environment separation:** Always validate migrations and imports on the isolated Neon `deployment-test` branch before running any command against Neon `production`.

---

## 2. Required Environment Variable Names (Secrets — Never Commit Values)

Set these as top-level TOML keys in **Streamlit Cloud → App Settings → Secrets**:

| Variable | Required | Purpose |
|---|---|---|
| `APP_ENV` | Yes | `"production"` (fail-closed DB & auth enforcement) |
| `DATABASE_URL` | Yes | Neon PostgreSQL connection string (`postgresql://...` or `postgresql+psycopg://...`) |
| `AUTH_SECRET_KEY` | Yes | Cryptographically random signing secret (≥ 32 chars) |
| `OPENROUTER_API_KEY` | Yes (for RAG answers) | LLM generation key for `rag_service` |
| `AUTH_TOKEN_TTL_SECONDS` | Optional | Token lifetime in seconds (default `3600`) |
| `DB_POOL_SIZE` | Optional | Pool size (default `5`) |
| `DB_MAX_OVERFLOW` | Optional | Max overflow connections (default `5`) |
| `DB_POOL_TIMEOUT` | Optional | Pool checkout timeout seconds (default `10`) |
| `DB_CONNECT_TIMEOUT` | Optional | PostgreSQL connect timeout seconds (default `10`) |
| `CORS_ALLOWED_ORIGINS` | Optional (FastAPI only) | Trusted origins (wildcards rejected) |

> `AUTH_USERS_JSON` is **disabled in production**. All authentication uses the PostgreSQL `users` table.

---

## 3. Neon Backup Before Cutover
1. In the Neon Console, select project `agentic-hrms` → branch `production`.
2. Create a point-in-time snapshot or dedicated backup branch (e.g., `pre-cutover-backup`) before running migrations.
3. Verify you are targeting **`production`** (and NOT `deployment-test`) only when ready for cutover.

---

## 4. Database Migration & CSV Import (Operator Terminal)
Configure `APP_ENV=production` and `DATABASE_URL` in your local shell session (**never print or commit `DATABASE_URL`**):

```powershell
# 1. Confirm migration head (expected: 0002_user_accounts, 16 tables total)
alembic upgrade head

# 2. Validate CSV import with zero writes
python -m app.db.importer --dry-run

# 3. Execute real transactional import (expect 0 rejected rows)
python -m app.db.importer
```

---

## 5. First HR Admin Bootstrap
Run **exactly once** as a **single serialized operation** (do NOT run concurrently):

```powershell
python -m app.security.bootstrap_admin
```

- Prompts interactively for username, optional email, and password (via `getpass`).
- Validates password strength (≥ 12 chars, upper, lower, digit, special char).
- Never accepts passwords via CLI arguments or prints hashes/credentials.
- Refuses to run if an active `hr_admin` account already exists.

---

## 6. Streamlit Cloud Deployment Steps
1. Ensure the latest approved commit on `main` is pushed to GitHub.
2. Confirm Streamlit Cloud entrypoint is `frontend/app.py` and Python version is `3.12`.
3. Configure the required top-level Secrets keys from Section 2.
4. Reboot / redeploy the app and verify it boots cleanly to **Agentic HRMS — Sign In**.

---

## 7. Post-Deployment Smoke-Test Checklist
- [ ] App opens to **Agentic HRMS — Sign In** without tracebacks.
- [ ] Sign in as the bootstrapped `hr_admin` succeeds; wrong password returns a generic error.
- [ ] **Account** tab → Change Password signs out immediately and invalidates the old session.
- [ ] **User Management** tab (HR Admin only) → Invite an `employee` and a `manager`.
- [ ] Verify one-time invite token disappears after a page reload / rerun.
- [ ] Accept invitation from the Sign In screen and sign in as the new account.
- [ ] Issue a password reset token from **User Management**, complete reset on Sign In, confirm old JWT is rejected.
- [ ] Verify RBAC:
  - `employee`: no org dashboard, no User Management tab, own employee ID only.
  - `manager`: aggregate skill/rec dashboards (no attrition/survey), assigned + own employee IDs only, no User Management tab.
  - `hr_admin`: full dashboard, attrition prediction, User Management, immediate manager assignment scope updates.
- [ ] Run one RAG policy query and confirm PDF `source_file` citations appear.
- [ ] Reboot app and confirm created users and assignments persist in PostgreSQL.

---

## 8. Rollback Procedure
- **Application rollback:** Redeploy the previous known-good commit in Streamlit Cloud.
- **Database rollback (preferred):** Restore Neon `production` from the pre-cutover backup branch / point-in-time snapshot created in Section 3.
- **Schema-only downgrade (destructive to identity data):** `alembic downgrade 0001_initial_schema` drops `users`, `manager_employee_assignments`, and `account_tokens`. Avoid running `alembic downgrade base` on production data.
