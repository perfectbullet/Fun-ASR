#!/bin/bash
# FunASR WebSocket 服务停止脚本

set -e

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$PROJECT_DIR/logs/server.pid"

echo "=================================================="
echo "FunASR WebSocket 服务停止脚本"
echo "=================================================="

if [ ! -f "$PID_FILE" ]; then
    echo "⚠️  PID 文件不存在: $PID_FILE"
    echo ""
    echo "尝试查找运行中的服务进程..."
    PIDS=$(pgrep -f "python.*run_server.py" || true)

    if [ -z "$PIDS" ]; then
        echo "❌ 未找到运行中的服务"
        exit 0
    else
        echo "找到运行中的服务进程:"
        echo "$PIDS"
        echo ""
        read -p "是否停止这些进程? (y/N) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            echo "$PIDS" | xargs kill
            echo "✅ 服务已停止"
        else
            echo "❌ 取消停止"
            exit 0
        fi
    fi
    exit 0
fi

PID=$(cat "$PID_FILE")

if [ -z "$PID" ]; then
    echo "❌ PID 文件为空: $PID_FILE"
    exit 1
fi

echo "进程 ID: $PID"

if ps -p $PID > /dev/null; then
    echo "停止服务..."
    kill $PID
    sleep 2

    if ps -p $PID > /dev/null; then
        echo "⚠️  进程未响应，强制停止..."
        kill -9 $PID
        sleep 1
    fi

    if ps -p $PID > /dev/null; then
        echo "❌ 无法停止进程"
        exit 1
    else
        echo "✅ 服务已停止"
        rm -f "$PID_FILE"
    fi
else
    echo "⚠️  进程不存在 (PID: $PID)"
    echo "清理 PID 文件..."
    rm -f "$PID_FILE"
    echo "✅ 已清理"
fi
