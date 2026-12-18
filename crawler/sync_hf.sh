#!/usr/bin/env bash
# 临时同步脚本：每隔 INTERVAL 秒把 hachimi 目录 hf upload 到数据集仓库根目录
# (远程结构与本地一致: <语种>/<来源>/<专辑>/<音频>)
# 用法: nohup bash sync_hf.sh &   (可用 INTERVAL / LOCAL_DIR 环境变量覆盖)
LOCAL_DIR="${LOCAL_DIR:-/data/zry/hachimi}"
REPO="${REPO:-PoTaTo721/hachimi}"
INTERVAL="${INTERVAL:-1800}"

while true; do
  echo "[$(date '+%F %T')] 开始上传 $LOCAL_DIR -> $REPO"
  hf upload "$REPO" "$LOCAL_DIR" . --repo-type=dataset \
    --exclude "*.part" --exclude "*.log" --exclude ".cache/*" \
    --commit-message "sync $(date '+%F %T')" \
    || echo "[$(date '+%F %T')] 上传失败，下一轮重试"
  echo "[$(date '+%F %T')] 休眠 ${INTERVAL}s"
  sleep "$INTERVAL"
done
