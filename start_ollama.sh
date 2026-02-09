#!/bin/bash

# 设置颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🔄 Ollama 重启脚本${NC}"
echo "========================================"

# 1. 检查brew services状态
echo -e "\n${YELLOW}[1/4] 检查当前状态...${NC}"
echo "Brew服务状态:"
brew services list | grep ollama

# 2. 停止服务
echo -e "\n${YELLOW}[2/4] 停止服务...${NC}"
if brew services stop ollama; then
    echo -e "${GREEN}✅ 服务已停止${NC}"
else
    echo -e "${RED}❌ 停止服务失败${NC}"
fi

# 等待2秒确保完全停止
sleep 2

# 3. 检查并杀死残留进程
echo -e "\n${YELLOW}[3/4] 清理残留进程...${NC}"
pids=$(pgrep -f "ollama")
if [ -n "$pids" ]; then
    echo "发现残留进程: $pids"
    kill -9 $pids 2>/dev/null
    echo -e "${GREEN}✅ 已清理${NC}"
else
    echo -e "${GREEN}✅ 无残留进程${NC}"
fi

# 4. 启动服务
echo -e "\n${YELLOW}[4/4] 启动服务...${NC}"
if brew services start ollama; then
    echo -e "${GREEN}✅ 服务启动命令已发送${NC}"
else
    echo -e "${RED}❌ 启动失败${NC}"
    exit 1
fi

# 等待服务完全启动
echo -e "\n${YELLOW}等待服务初始化...${NC}"
for i in {1..10}; do
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo -e "${GREEN}✅ Ollama 服务已就绪！${NC}"
        
        # 显示模型列表
        echo -e "\n${BLUE}📦 已安装模型:${NC}"
        ollama list
        
        # 测试API
        echo -e "\n${BLUE}🧪 快速测试:${NC}"
        echo -e "${YELLOW}运行测试查询...${NC}"
        curl -s -X POST http://localhost:11434/api/generate \
          -H "Content-Type: application/json" \
          -d '{
            "model": "llama3.2",
            "prompt": "用5个字介绍你自己",
            "stream": false
          }' | python3 -c "
import json, sys
data = json.load(sys.stdin)
print('🤖 模型回复:', data.get('response', '无回复'))
"
        break
    else
        echo -n "."
        sleep 2
    fi
done

echo -e "\n${GREEN}✨ 重启完成！${NC}"
echo "服务运行在: http://localhost:11434"
echo "使用命令: ollama run llama3.2"
echo "========================================"