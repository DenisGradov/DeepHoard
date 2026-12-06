# DeepHoard in a container: the same program for any computer with Docker (a Mac with an Intel chip, a server, a NAS).
#
#   docker build -t deephoard https://github.com/DenisGradov/DeepHoard.git
#   docker run --rm -it -p 127.0.0.1:8770:8770 -v deephoard:/deephoard deephoard
#
# The image holds only the code. The first start installs Python, torch and the models (about 8 GB) into the volume
# /deephoard, where the results are kept too, so the next starts are fast and an update keeps everything.
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl file libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY . /opt/deephoard
ENV DEEPHOARD_DOCKER=1 DEEPHOARD_BIND=0.0.0.0 HOME=/deephoard/home PYTHONUNBUFFERED=1
VOLUME /deephoard
EXPOSE 8770
ENTRYPOINT ["sh", "/opt/deephoard/docker-entrypoint.sh"]
