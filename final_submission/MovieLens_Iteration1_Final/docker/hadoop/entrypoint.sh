#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data/hdfs/name /data/hdfs/data /data/yarn/local /data/yarn/log /opt/hadoop/logs

if [[ ! -f /data/hdfs/name/current/VERSION ]]; then
  hdfs namenode -format -force -nonInteractive
fi

hdfs --daemon start namenode
hdfs --daemon start datanode
yarn --daemon start resourcemanager
yarn --daemon start nodemanager
mapred --daemon start historyserver

for _ in $(seq 1 30); do
  if hdfs dfsadmin -report >/dev/null 2>&1; then
    hdfs dfs -mkdir -p /tmp /user/root
    hdfs dfs -chmod 1777 /tmp
    break
  fi
  sleep 2
done

trap 'mapred --daemon stop historyserver; yarn --daemon stop nodemanager; yarn --daemon stop resourcemanager; hdfs --daemon stop datanode; hdfs --daemon stop namenode' TERM INT
tail -F /opt/hadoop/logs/*.log &
wait $!

