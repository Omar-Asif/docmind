# Deploying DocMind

One container serves the UI and the API. The embedding and reranking models are baked into the image, so it starts without downloading anything.

**What it needs:** about 2 GB of memory in use, so give it 4 GB, and 2 vCPUs (reranking is CPU-bound). That rules out 512 MB free tiers such as Render's. Checked in December 2026:

| Host | Fits? | Cost |
|---|---|---|
| **Google Cloud Run** | Yes, scales to zero | The monthly free allowance (180,000 vCPU-seconds, 360,000 GiB-seconds) is about 25 hours of active time at 2 vCPU / 4 GiB. Needs a billing account. |
| Hugging Face Spaces (Docker) | Yes, 2 vCPU / 16 GB | Creating a Docker Space needs a PRO plan. |
| Render free, other 512 MB tiers | No | Out of memory while loading the models. |

## Google Cloud Run

```bash
gcloud auth login && gcloud config set project YOUR_PROJECT
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com

# Lets Cloud Build build the image; can take a couple of minutes to take effect
SA="$(gcloud projects describe YOUR_PROJECT --format 'value(projectNumber)')-compute@developer.gserviceaccount.com"
gcloud projects add-iam-policy-binding YOUR_PROJECT --member "serviceAccount:$SA" --role roles/run.builder

# The LLM key goes in Secret Manager, never in the repo or a plain environment variable
printf %s "$YOUR_LLM_KEY" | gcloud secrets create docmind-llm-key --data-file=-
gcloud secrets add-iam-policy-binding docmind-llm-key --role roles/secretmanager.secretAccessor \
  --member "serviceAccount:$SA"

gcloud run deploy docmind --source . --region us-central1 --allow-unauthenticated \
  --memory 4Gi --cpu 2 --cpu-boost --concurrency 8 --max-instances 1 --timeout 300 \
  --set-env-vars DOCMIND_PRELOAD_DIR=data/sample,DOCMIND_READ_ONLY=true,DOCMIND_RATE_LIMIT_PER_MINUTE=20,DOCMIND_LLM_PROVIDER=gemini \
  --set-secrets DOCMIND_LLM_API_KEY=docmind-llm-key:latest

python3 scripts/smoke_test.py https://YOUR-URL
```

Without the two LLM settings the demo still works in extractive mode.

## Hugging Face Spaces

Create a Space with the Docker SDK, push this repository to it, and put this at the top of the Space's `README.md`:

```yaml
---
title: DocMind
sdk: docker
app_port: 8000
---
```

Set `DOCMIND_LLM_PROVIDER` and the variables above under Settings, with `DOCMIND_LLM_API_KEY` as a secret.

## Before sharing a public link

- **`DOCMIND_READ_ONLY=true`**: otherwise any visitor can add and delete documents, and everyone sees them. There are no user accounts.
- **`DOCMIND_RATE_LIMIT_PER_MINUTE`**: protects the LLM quota. It counts per client address; behind a proxy all visitors share the proxy's address, so there it acts as one limit for the whole site.
- **Set a spending limit** with the LLM provider as well. The rate limit is a courtesy, not a budget.
- **One instance only** (`--max-instances 1`). Conversations and the numpy index live in the process. To scale out, move documents to Qdrant (`DOCMIND_VECTOR_BACKEND=qdrant`) and sessions to a shared store first.

## Local, with Qdrant

```bash
docker compose up --build        # http://localhost:8000
```

Documents are kept in the `qdrant_data` volume and survive restarts.
