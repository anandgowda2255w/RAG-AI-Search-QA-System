FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-cache-dir -r requirements.txt
# LOCAL_MODELS=1 adds two small open models (about 270 MB) for answers by meaning. They run inside the container.
ARG LOCAL_MODELS=0
COPY requirements-local.txt .
RUN if [ "$LOCAL_MODELS" = "1" ]; then pip install --no-cache-dir -r requirements-local.txt; fi
COPY . .
RUN if [ "$LOCAL_MODELS" = "1" ]; then python -m rag.models.local; fi
# Files keep the permissions they had when copied, which may exclude the rag user
RUN chmod -R a+rX . && useradd -m rag && mkdir -p data && chown rag data
USER rag
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
