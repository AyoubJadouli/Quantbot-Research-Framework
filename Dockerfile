FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md setup.py ./
COPY src ./src
COPY config ./config
COPY docs ./docs
COPY scripts ./scripts
RUN python -m pip install --no-cache-dir -e . --no-build-isolation
EXPOSE 8000
CMD ["quantbot", "system", "health"]
