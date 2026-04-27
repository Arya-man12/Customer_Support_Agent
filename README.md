# Customer Support Agent

This project contains:

- `backend/`: a Flask API that retrieves policy context with BM25 and generates customer support responses through Sarvam when configured.
- `frontend/`: a Vite + React frontend for submitting support issues, reviewing retrieved policy evidence, and reading the generated response.

## Backend setup

```powershell
cd backend
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `SARVAM_API_KEY` in your environment before starting the server if you want live Sarvam responses. Without it, the API falls back to a local deterministic response.

```powershell
cd backend
python app.py
```

The API runs on `http://localhost:5000` and exposes:

- `GET /health`
- `POST /generate`

## Frontend setup

```powershell
cd frontend
npm install
npm run dev
```

The Vite dev server runs on `http://localhost:5173` and proxies `/api/*` requests to the Flask backend.

## Build

```powershell
cd frontend
npm run build
```
