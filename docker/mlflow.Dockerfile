# The MLflow tracking server and registry. The client side uses mlflow-skinny 3.17.0; the server
# matches it and adds the Postgres driver (psycopg 3, which its SQLAlchemy URL now expects).
#
# Every package, direct and transitive, is pinned with hashes in docker/mlflow.lock.txt, compiled from
# the two lines in docker/mlflow.in (the command is in the lock's header). Rebuilding the image
# therefore installs the same bytes; to move to a newer release, edit the .in file and recompile.
FROM python:3.12-slim-bookworm
COPY docker/mlflow.lock.txt /tmp/mlflow.lock.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/mlflow.lock.txt && rm /tmp/mlflow.lock.txt
# Not root. A fresh named volume mounted at /mlartifacts takes this directory's owner.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin mlflow \
 && mkdir /mlartifacts && chown mlflow /mlartifacts
USER mlflow
