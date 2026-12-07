#!/bin/bash
# 内存采样器：每 5 秒记录目标进程树的 RSS 总量（KB）与时间戳。
# 用法：mem_probe_sample.sh <输出csv> <主pid>
set -u
OUT=$1; PID=$2
echo "time_s,rss_mb,processes" > "$OUT"
START=$(date +%s)
while kill -0 "$PID" 2>/dev/null; do
    NOW=$(( $(date +%s) - START ))
    TOTAL=0
    N=0
    for p in $(pstree -p "$PID" 2>/dev/null | grep -oE '[0-9]+' | sort -u); do
        R=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null)
        [ -n "$R" ] && { TOTAL=$((TOTAL + R)); N=$((N + 1)); }
    done
    echo "$NOW,$((TOTAL / 1024)),$N" >> "$OUT"
    sleep 5
done
