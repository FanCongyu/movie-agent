FROM node:22-alpine AS frontend-build
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM eclipse-temurin:17-jdk-jammy AS hadoop-base
ARG HADOOP_VERSION=3.5.0
ENV HADOOP_HOME=/opt/hadoop \
    HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop \
    JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/hadoop/bin:/opt/hadoop/sbin:/opt/java/openjdk/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates python3 python3-pip procps \
    && curl -fL --retry 4 --retry-delay 3 "https://downloads.apache.org/hadoop/common/hadoop-${HADOOP_VERSION}/hadoop-${HADOOP_VERSION}.tar.gz" -o /tmp/hadoop.tgz \
    && tar -xzf /tmp/hadoop.tgz -C /opt \
    && mv "/opt/hadoop-${HADOOP_VERSION}" /opt/hadoop \
    && rm -rf /var/lib/apt/lists/* /tmp/hadoop.tgz
COPY docker/hadoop/conf/ /opt/hadoop/etc/hadoop/
RUN printf '\nexport JAVA_HOME=/opt/java/openjdk\n' >> /opt/hadoop/etc/hadoop/hadoop-env.sh \
    && printf '\nexport JAVA_HOME=/opt/java/openjdk\n' >> /opt/hadoop/etc/hadoop/yarn-env.sh

FROM hadoop-base AS hadoop
COPY docker/hadoop/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && mkdir -p /data/hdfs/name /data/hdfs/data /data/yarn/local /data/yarn/log
EXPOSE 9000 9870 8088 19888
ENTRYPOINT ["/entrypoint.sh"]

FROM hadoop-base AS app
WORKDIR /app
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt
COPY backend/app/ /app/app/
COPY hadoop/hadoop_worker.py /app/hadoop_worker.py
COPY --from=frontend-build /src/dist/ /app/static/
RUN mkdir -p /app/artifacts /app/state
ENV WORKER_PATH=/app/hadoop_worker.py
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
