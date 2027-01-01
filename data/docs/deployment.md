# Deployment

The service ships as a Docker container built from a slim Python image and
runs with Uvicorn on port 8000. Docker Compose starts it with one command.
Configuration is environment based: set OPENAI_API_KEY to use an
OpenAI-compatible LLM endpoint, or leave it unset to use the deterministic
extractive mock model for offline demos and tests.

Health checks are exposed at the /health endpoint, which reports the number
of indexed chunks and the active model. Traces for each agent run are
available from the /traces endpoint, with span timings for planning,
retrieval, generation and validation nodes.

Continuous integration runs the pytest suite and the offline eval harness on
every push, so regressions in retrieval quality or grounding behaviour are
caught before deployment.
