#!/bin/bash
# FunASR WebSocket 服务重启脚本

set -e

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
STOP_SCRIPT="$PROJECT_DIR/stop_server.sh"
START_SCRIPT="$PROJECT_DIR/start_server.sh"

echo "=================================================="
echo "FunASR WebSocket 服务重启脚本"
echo "=================================================="

# 先停止服务
if [ -f "$STOP_SCRIPT" ]; then
    bash "$STOP_SCRIPT"
else
    echo "⚠️  停止脚本不存在，手动停止..."
    pkill -f "python.*run_server.py" || true
    sleep 2
fi

echo ""
echo "等待 2 秒..."
sleep 2

# 再启动服务
if [ -f "$START_SCRIPT" ]; then
    bash "$START_SCRIPT"
else
    echo "❌ 启动脚本不存在: $START_SCRIPT"
    exit 1
fi
