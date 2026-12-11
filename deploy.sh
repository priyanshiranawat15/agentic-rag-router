#!/usr/bin/env bash
# One-shot deploy to Google Cloud Run. Reads settings from .env (never commits secrets).
#   ./deploy.sh
# Requires: gcloud CLI authenticated, a GCP project with billing, and a populated .env.
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a

: "${GCP_PROJECT_ID:?set GCP_PROJECT_ID in .env}"
REGION="${GCP_REGION:-us-west1}"
SERVICE="${CLOUD_RUN_SERVICE:-multi-agent-rag}"
IMAGE="${REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/cloud-run-source/${SERVICE}"

gcloud config set project "${GCP_PROJECT_ID}"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
gcloud artifacts repositories describe cloud-run-source --location "${REGION}" >/dev/null 2>&1 || \
  gcloud artifacts repositories create cloud-run-source --repository-format=docker --location "${REGION}"

# The RAG index is built inside the image from the arXiv corpus (see Dockerfile), so the build is
# reproducible and architecture-independent. Expect ~10-15 min on e2-highcpu-8.
gcloud builds submit --tag "${IMAGE}" --timeout=3600 --machine-type=e2-highcpu-8 .

# API keys live in Secret Manager, not in the image or source control.
for NAME in GOOGLE_API_KEY NVIDIA_API_KEY TAVILY_API_KEY; do
  VALUE="${!NAME:-}"
  [ -z "${VALUE}" ] && continue
  if gcloud secrets describe "${NAME}" >/dev/null 2>&1; then
    printf '%s' "${VALUE}" | gcloud secrets versions add "${NAME}" --data-file=-
  else
    printf '%s' "${VALUE}" | gcloud secrets create "${NAME}" --data-file=-
  fi
done
PROJECT_NUMBER="$(gcloud projects describe "${GCP_PROJECT_ID}" --format='value(projectNumber)')"
for NAME in GOOGLE_API_KEY NVIDIA_API_KEY TAVILY_API_KEY; do
  gcloud secrets describe "${NAME}" >/dev/null 2>&1 && \
  gcloud secrets add-iam-policy-binding "${NAME}" \
    --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role=roles/secretmanager.secretAccessor >/dev/null
done

SECRETS=""
for NAME in GOOGLE_API_KEY NVIDIA_API_KEY TAVILY_API_KEY; do
  gcloud secrets describe "${NAME}" >/dev/null 2>&1 && SECRETS="${SECRETS}${NAME}=${NAME}:latest,"
done

gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --platform managed \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --cpu-boost \
  --concurrency 4 \
  --timeout 300 \
  --min-instances 1 \
  --max-instances 3 \
  --set-env-vars "GEMINI_MODEL=${GEMINI_MODEL:-gemini-3.8-flash},GEMINI_LITE_MODEL=${GEMINI_LITE_MODEL:-gemini-3.5-flash-lite},NVIDIA_MODEL=${NVIDIA_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b},LLM_ATTEMPT_TIMEOUT_S=${LLM_ATTEMPT_TIMEOUT_S:-20},WORKER_TIMEOUT_S=${WORKER_TIMEOUT_S:-60},FINALIZER_TIMEOUT_S=${FINALIZER_TIMEOUT_S:-45}" \
  --set-secrets "${SECRETS%,}"

URL="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --format='value(status.url)')"
echo "Deployed: ${URL}"
curl -s "${URL}/api/health" || true
