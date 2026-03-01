@echo off
echo Starting the Instance Selection Dashboard...

:: Start the FastAPI Backend
echo Starting FastAPI Backend...
start cmd /k "cd backend && call venv\Scripts\activate && uvicorn main:app --reload"

:: Start the Vite Frontend
echo Starting Vite Frontend...
start cmd /k "cd frontend && npm run dev"

echo Both services are starting in separate windows.