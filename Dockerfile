FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip "setuptools>=68.0" && \
    pip install -r requirements.txt

COPY factory ./factory
COPY prismeval ./prismeval
COPY dashboard ./dashboard
COPY tests ./tests

RUN pip install --no-deps --no-build-isolation -e . && \
    python -c "import pathlib; fonts = list(pathlib.Path('factory/assets/fonts').glob('*.ttf')); assert len(fonts) == 3, fonts"

ENTRYPOINT ["python", "-m", "prismeval"]
CMD ["--help"]
