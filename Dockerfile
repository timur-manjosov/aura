FROM python:3.12-slim

RUN groupadd --gid 1000 lyvure \
    && useradd --uid 1000 --gid lyvure --create-home --shell /usr/sbin/nologin lyvure

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Chowned here, before switching users, so both the model bake below and
# the later source copy can run as the actual runtime user without
# bouncing back to root.
RUN chown -R lyvure:lyvure /app

USER lyvure

# Bake the default embedding model's weights into the image right after the
# dependency layer and before COPY src/, so editing source code during
# development never invalidates this layer's cache and re-triggers a
# ~0.2GB download -- only a requirements.txt (or base image) change does.
# Runs as the same non-root user the container actually runs as, so it
# resolves to the same on-disk cache directory main.py's setup_hook will
# look in at startup and finds these weights already there. If a
# deployment overrides EMBEDDING_MODEL to something else, that model just
# downloads lazily on its own first use instead of being pre-cached here --
# a performance nicety, not a hard dependency.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

COPY --chown=lyvure:lyvure src/ ./src/

# LITELLM_MODE=PRODUCTION stops `import litellm` from running its own
# load_dotenv(), which copies any .env it finds into os.environ (it searches
# upward from litellm's install directory). The container's configuration
# comes from compose's env_file and lyvure.config alone; a second, implicit
# loader in a dependency is not something the bot should rely on or be
# surprised by. It changes nothing else in litellm, and nothing today (no .env
# is in the image or above site-packages), so the image still reads its
# environment exactly as before.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    LITELLM_MODE=PRODUCTION

ENTRYPOINT ["python", "-m", "lyvure.main"]
