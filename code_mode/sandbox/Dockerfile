# Code Mode sandbox: the only place LLM-written code runs.
# Stdlib only: no pip packages, nothing to fetch, nothing to update.
# Pinned by digest (same base as Medic): a tag can move, a digest cannot.
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

RUN useradd --create-home --uid 10001 sandbox
COPY runner.py /opt/codemode/runner.py

USER sandbox
WORKDIR /tmp
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# -I: isolated mode (ignores PYTHON* env vars and the cwd on sys.path).
ENTRYPOINT ["python", "-I", "/opt/codemode/runner.py"]
