#!/bin/bash
# FunASR WebSocket 服务启动脚本

set -e

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PROJECT_DIR/venv/bin/python"
SERVER_SCRIPT="$PROJECT_DIR/run_server.py"

# 日志配置
LOG_DIR="$PROJECT_DIR/logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/server_$TIMESTAMP.log"
LOG_DIR="$PROJECT_DIR/logs"

# 创建日志目录
mkdir -p "$LOG_DIR"

echo "=================================================="
echo "FunASR WebSocket 服务启动脚本"
echo "=================================================="
echo "项目目录: $PROJECT_DIR"
echo "Python: $PYTHON"
echo "日志文件: $LOG_FILE"
echo "=================================================="

# 检查 Python 是否存在
if [ ! -f "$PYTHON" ]; then
    echo "❌ 错误: Python 不存在于 $PYTHON"
    echo "请先创建虚拟环境: python3 -m venv venv"
    exit 1
fi

# 检查 run_server.py 是否存在
if [ ! -f "$SERVER_SCRIPT" ]; then
    echo "❌ 错误: run_server.py 不存在于 $PROJECT_DIR"
    exit 1
fi

# 启动服务
echo ""
echo "🚀 启动服务..."
echo ""

# 使用 nohup 在后台运行，日志输出到文件
# 如果需要前台运行，注释掉 nohup 部分
nohup "$PYTHON" "$SERVER_SCRIPT" >> "$LOG_FILE" 2>&1 &
SERVER_PID=$!

echo "✅ 服务已启动！"
echo ""
echo "📝 进程 ID: $SERVER_PID"
echo "📋 日志文件: $LOG_FILE"
echo ""
echo "📊 查看实时日志:"
echo "   tail -f $LOG_FILE"
echo ""
echo "🛑 停止服务:"
echo "   kill $SERVER_PID"
echo ""
echo "或使用以下命令:"
echo "   # 查看日志"
echo "   tail -f $LOG_FILE"
echo ""
echo "   # 停止服务"
echo "   kill $SERVER_PID"
echo ""
echo "   # 重启服务"
echo "   bash $0"
echo ""

# 保存 PID 到文件，方便后续停止
echo $SERVER_PID > "$LOG_DIR/server.pid"
echo "PID 已保存到: $LOG_DIR/server.pid"

# 等待几秒钟，检查服务是否成功启动
sleep 3

if ps -p $SERVER_PID > /dev/null; then
    echo "✅ 服务运行中 (PID: $SERVER_PID)"
    echo ""
    echo "🌐 服务地址: ws://0.0.0.0:10095"
    echo ""
    echo "📖 查看最新日志:"
    echo "   tail -20 $LOG_FILE"
else
    echo "❌ 服务启动失败，请查看日志:"
    echo "   cat $LOG_FILE"
    exit 1
fi
