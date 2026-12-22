# OpenAI and Azure OpenAI setup

The default `LLM_PROVIDER=mock` runs locally without a model API key.
To use a hosted model, copy `.env.example` to `.env` and replace the
placeholders for your chosen provider. Keep `.env` out of version control.

## OpenAI

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini
```

Use a model available to your OpenAI project. The current LangChain call
uses temperature 0.

## Azure OpenAI

```dotenv
LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-azure-openai-key
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-06-01
```

Use the deployment name configured in your Azure resource and an API
version supported by that resource. The version above matches the
project default.

## Optional LangSmith tracing

Tracing can send prompts and model responses to LangSmith. Review your
organization's data policy and use synthetic data while testing. To opt
in, add these values to `.env`

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=enterprise-rag-eval-pipeline
```

Start the API from the repository root after installing the requirements
as described in the [README](../README.md).

```bash
uvicorn src.api:app --reload --env-file .env
```

`--env-file` also loads tracing settings into the process environment
for LangSmith. The application's settings loader reads `.env` for
provider configuration. With tracing disabled, remove any existing
`LANGSMITH_TRACING` environment override or set it to `false`.
Restart the API after changing settings. Hosted calls require valid
credentials and may incur provider charges.

To return to offline mode, set `LLM_PROVIDER=mock` and disable tracing.
