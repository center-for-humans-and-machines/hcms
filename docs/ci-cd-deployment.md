# CI/CD Deployment (GitHub Actions + Helm)

This repository deploys the monitoring `watcher` service through GitHub Actions by building a Docker image and deploying it to Kubernetes with Helm.

## Workflow Architecture

- Workflow: [`../.github/workflows/deployment.yml`](../.github/workflows/deployment.yml)
- Composite action (vars): [`../.github/actions/resolve-service-vars/action.yml`](../.github/actions/resolve-service-vars/action.yml)
- Composite action (deploy): shared [`deploy-helm`](https://github.com/center-for-humans-and-machines/github-actions/tree/main/deploy-helm)
- Helm chart: [`../kubernetes/worker-service`](../kubernetes/worker-service)

The workflow builds the `watcher` image, deploys it only if the build succeeds,
and then writes a deployment summary.

## Branches and Triggers

Supported deployment branches:

- `dev`
- `main`
- `elderbot-msw-2026`

Workflow triggers:

- push to `dev` or `main`
- manual dispatch (`workflow_dispatch`)

## Runner and Environment Model

- The deployment jobs run on GitHub-hosted `ubuntu-latest` runners, or on our
  self-hosted runners when the repository variable `RUNNER` is `self-hosted`.
- Workflows with a `pull_request` trigger (tests and linting) set
  `ubuntu-latest` directly and ignore `RUNNER`. Do the same in new ones, and
  check `runs-on` when you review a workflow change.
- Global workflow environment:
  - `REGISTRY`: `${{ vars.GITLAB_REGISTRY }}`
  - `DOCKER_REGISTRY_PREFIX`: `${{ vars.DOCKER_REGISTRY_PREFIX || 'mpib/chm/common/base-images' }}`
  - `NAMESPACE`: `${{ vars.K8S_NAMESPACE || 'elderbot' }}`
- GitHub Actions deployment environment:
  - `dev` branch deploys to the `dev` GitHub environment
  - `main` branch deploys to the `main` GitHub environment
  - `elderbot-msw-2026` branch deploys to the `elderbot-msw-2026` GitHub environment

## Build and Deploy Logic

The `watcher` service follows this flow:

1. Resolve deterministic app/image naming (`hpms-watcher-<APP_NAME>-<branch>`).
1. Build and push Docker image from `Dockerfile`.
1. Generate `$RUNNER_TEMP/deployment_vars.yml` for runtime environment values.
1. Deploy with the shared `deploy-helm` composite action only when the build job succeeds.

Naming note:

- For `dev` and `main`, the name is `hpms-watcher-<APP_NAME>-<branch>`.
- For `elderbot-msw-2026`, the name is `hpms-watcher-<APP_NAME_MSW>-msw`.

### Runtime deployment variables

The workflow writes this contract into `$RUNNER_TEMP/deployment_vars.yml`:

Required values:

- `MONGODB_URI` (branch-specific: `MONGODB_URI_DEV`/`MONGODB_URI_MAIN`)
- `MONGODB_DATABASE` (branch-specific: `MONGODB_DATABASE_DEV`/`MONGODB_DATABASE_MAIN`)
- `MODEL_API_KEY`
- `MODEL_ENDPOINT`
- `BATCH_MODEL_NAME`
- `CHAT_COMPLETIONS_MODEL_NAME`
- `LANGFUSE_HOST`
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `OPENAI_MODERATION_API_KEY`

Fixed value:

- `HCMS_MODERATION_PROVIDERS` (`openai_moderation`): the deployed watcher only
  writes OpenAI moderation ratings. Llama Guard and the LLM judge each run in a
  separate watcher on the GPU host, which the cluster can't reach (see the
  [Llama Guard watcher ADR](./adr/2026-10-28-llama-guard-watcher-on-gpu-host.md)
  and the [LLM judge ADR](./adr/2026-11-02-llm-judge-ktb-provider.md)).

Provider-specific requirement:

- `MODEL_API_VERSION` when `MODEL_ENDPOINT` is an Azure OpenAI endpoint

Optional values with defaults:

- `MONGODB_COLLECTION` (`Conversations`)
- `MONGODB_CHANGE_STREAM_MAX_AWAIT_MS` (`1000`)
- `MONGODB_BACKFILL_BATCH_SIZE` (`200`)
- `MONGODB_BACKFILL_MAX_RETRIES` (`10`)
- `MONGODB_BACKFILL_RETRY_SLEEP_SECONDS` (`2`)
- `MONGODB_RECONNECT_BACKOFF_BASE_SECONDS` (`1`)
- `MONGODB_RECONNECT_BACKOFF_MAX_SECONDS` (`30`)
- `MONGODB_RECONNECT_BACKOFF_JITTER_SECONDS` (`0.25`)
- `HCMS_LOG_LEVEL` (`INFO`)

Read by the watcher with built-in defaults (the workflow does not set them yet):

- `HCMS_WORKER_THREADS` (`4`)
- `HCMS_PROVIDER_TIMEOUT_SECONDS` (`30`)
- `HCMS_PROVIDER_MAX_RETRIES` (`2`)
- `HCMS_RATING_LAG_WARN_SECONDS` (`120`)

## Required GitHub Variables

| Variable                      | Purpose                                                               |
| ----------------------------- | --------------------------------------------------------------------- |
| `GITLAB_REGISTRY`             | Docker registry host                                                  |
| `APP_NAME`                    | Application slug used in image/release naming (no `hpms-` prefix)     |
| `APP_NAME_MSW`                | Application slug for MSW environment (elderbot-msw-2026 branch)       |
| `LANGFUSE_HOST`               | Langfuse base URL used for telemetry export                           |
| `MODEL_ENDPOINT`              | Chat/completions provider endpoint used by watcher                    |
| `BATCH_MODEL_NAME`            | Batch model name required by the monitoring configuration import path |
| `CHAT_COMPLETIONS_MODEL_NAME` | Chat model name used by watcher conversation processing               |
| `MONGODB_DATABASE_DEV`        | MongoDB database name for `dev` deployments                           |
| `MONGODB_DATABASE_MAIN`       | MongoDB database name for `main` deployments                          |
| `MONGODB_DATABASE_MSW`        | MongoDB database name for `elderbot-msw-2026` deployments             |

Optional variables:

- `DOCKER_REGISTRY_PREFIX` (default `mpib/chm/common/base-images`)
- `K8S_NAMESPACE` (default `elderbot`)
- `MODEL_API_VERSION` (required only for Azure OpenAI endpoints)
- `WATCHER_REPLICA_COUNT` (default `1`)
- watcher tuning variables listed above

## Required GitHub Secrets

| Secret                      | Purpose                                                    |
| --------------------------- | ---------------------------------------------------------- |
| `GITLAB_REGISTRY_USERNAME`  | Registry authentication                                    |
| `GITLAB_REGISTRY_PASSWORD`  | Registry authentication                                    |
| `KUBECONFIG`                | Base64-encoded kubeconfig used for Helm deployment         |
| `DOCKERCFG`                 | Base64 Docker config JSON for Kubernetes image pull secret |
| `MONGODB_URI_DEV`           | Watcher MongoDB URI for `dev` deployments                  |
| `MONGODB_URI_MAIN`          | Watcher MongoDB URI for `main` deployments                 |
| `MONGODB_URI_MSW`           | Watcher MongoDB URI for `elderbot-msw-2026` deployments    |
| `MODEL_API_KEY`             | Provider API key used by watcher conversation processing   |
| `LANGFUSE_PUBLIC_KEY`       | Langfuse public API key used by watcher telemetry          |
| `LANGFUSE_SECRET_KEY`       | Langfuse secret API key used by watcher telemetry          |
| `OPENAI_MODERATION_API_KEY` | OpenAI moderation key used by watcher                      |

## Rename / migration note (Helm release name)

The resolved app name is used as the **Helm release name**. If you change the naming scheme (or change `APP_NAME`), Helm will treat it as a different release and will **create a new release** on the next deployment, leaving the old release behind until you remove it.

## Kubernetes Chart Contract

The chart in `kubernetes/worker-service` defines a worker deployment contract with:

- image pull `Secret` (`kubernetes.io/dockerconfigjson`)
- `Deployment`

The worker chart intentionally does not create `Service` or `Ingress` resources because the watcher is a background consumer and not an HTTP service.

Required chart values provided by workflow/action:

- `app_name`
- `app_image`
- `dockersecret`
- `replica_count`

Runtime env values are passed through `deployment_vars` from `$RUNNER_TEMP/deployment_vars.yml`.

## Deployment Summary

The final `deployment-summary` job always runs and writes one watcher row with:

- build status
- deploy status
- branch
- image tag and full image reference

If the build fails, the deploy job is skipped and the summary still reports the
failed build alongside a skipped deployment.

## Troubleshooting

- Missing chart files: check `kubernetes/worker-service` exists in the repository.
- Registry auth failures: verify `GITLAB_REGISTRY_USERNAME` and `GITLAB_REGISTRY_PASSWORD`.
- Kubernetes auth failures: verify `KUBECONFIG` is valid base64 kubeconfig content.
- Missing watcher env values: verify required variables and secrets are configured in GitHub repository settings.
- `MODEL_API_KEY` / `MODEL_ENDPOINT` / `CHAT_COMPLETIONS_MODEL_NAME` startup failures: these are required by the monitoring import path even for the watcher deployment. If `MODEL_ENDPOINT` points to Azure OpenAI, also define `MODEL_API_VERSION`.
