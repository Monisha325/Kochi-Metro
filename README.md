# Kochi Metro Induction Planner

An AI-powered decision support system for optimizing nightly trainset induction planning for Kochi Metro.

## Features

- Constraint-based optimization using PuLP — fitness certificates, job cards, branding priorities, mileage balancing, cleaning slot capacity, and stabling geometry
- ML-assisted weight tuning: a RandomForestRegressor (`backend/ml_trainer.py`) learns objective weights from past optimization outcomes (`data/optimization_history.csv`) and feeds them back into the optimizer
- FastAPI backend with RESTful endpoints, all gated behind session-token authentication
- Role-based frontend: a login page issues a session token and routes each of 11 roles (administrator, mechanic, maintenance engineer, operations manager, station staff, cleaning team, telecom engineer, signalling engineer, rolling stock engineer, branding team, shunting team, OCC supervisor) to its own dashboard

## Project structure

```
backend/
  api.py          FastAPI app (port 3009) — the only backend entry point
  auth.py         Password hashing, session tokens, the get_current_user dependency
  optimizer.py    PuLP model (MetroOptimizer)
  ml_trainer.py   Trains/loads the weight-prediction model (OptimizationTrainer)
  models/         Saved model artifacts (optimization_model.joblib)
frontend/
  homepage.html   Public landing page -> "Launch Induction Planner"
  login.html      Authenticates against /login, stores the session token
  dashboard.html  Main induction planning console (administrator role)
  *_dashboard.html  Per-role dashboards (mechanic, maintenance, operations, ...)
data/
  trains.json               Canonical train inventory the optimizer reads
  overrides.json            Persisted manual overrides
  optimization_history.csv  ML training data, appended on each /optimize call
tests/
  test_optimizer.py  Constraint model tests (synthetic fleets)
  test_auth.py        Login/session/logout tests
  test_api.py          End-to-end tests against the live FastAPI app
```

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Run the backend: `python backend/api.py` (listens on http://localhost:3009)
3. Open `frontend/login.html` (or `frontend/homepage.html`, which links to the planner and will redirect to login if you're not signed in) and sign in (see demo accounts below)

## Running tests

```
pip install -r requirements-dev.txt
pytest tests/ -v
```

`tests/test_optimizer.py` exercises the PuLP constraint model directly against synthetic fleets (fitness-certificate and job-card hard constraints, IBL capacity, override force-bypass) so it never depends on or mutates `data/trains.json`. `tests/test_auth.py` covers login/session/logout. `tests/test_api.py` runs the same checks through the live FastAPI app, with `OVERRIDES_PATH`/`HISTORY_PATH` redirected to a temp directory so test runs never touch the real `data/` files.

## API

All routes except `/`, `/health`, and `/login` require `Authorization: Bearer <token>` from a successful `/login` call.

| Route | Method | Purpose |
|---|---|---|
| `/login` | POST | Authenticate, returns a session token + which dashboard to land on |
| `/logout` | POST | Invalidate the current token |
| `/trains` | GET | Current train inventory |
| `/optimize` | POST | Run the PuLP optimizer for `required_trains` |
| `/schedule` | GET | Optimizer output reshaped for the frontend timeline |
| `/override`, `/overrides` | POST/GET/DELETE | Manual per-train overrides |
| `/ml-recommendations`, `/ml-status`, `/retrain-model`, `/load-model` | — | ML weight-tuning controls |

## Demo accounts

All endpoints require a logged-in session. Each role has its own password and lands on its own dashboard after login:

| Username | Password | Role |
|---|---|---|
| admin | Admin123 | Administrator (main Induction Planner) |
| mechanic | Mechanic123 | Train Mechanic |
| maintenance | Maintenance123 | Maintenance Engineer |
| operations | Operations123 | Operations Manager |
| station | Station123 | Station Staff |
| cleaning | Cleaning123 | Cleaning Team |
| telecom | Telecom123 | Telecom Engineer |
| signalling | Signalling123 | Signalling Engineer |
| rolling | Rolling123 | Rolling Stock Engineer |
| branding | Branding123 | Branding Team |
| shunting | Shunting123 | Shunting Team |
| occ | Occ123 | OCC Supervisor |

These are demo credentials for this prototype (see `backend/auth.py`) — replace with a real user store before any non-local deployment.
