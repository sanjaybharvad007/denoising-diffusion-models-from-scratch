# Reproduces every number in the README from scratch on CPU.
#   docker build -t diffusion .
#   docker run --rm -v "$PWD/results:/work/results" diffusion
FROM python:3.12-slim
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt
COPY diffusion diffusion
COPY tests tests
COPY pytest.ini .
CMD ["python", "-m", "diffusion", "all"]
