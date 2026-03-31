#!/bin/bash

# 检查参数数量
if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <directory> <search_string> <replace_string>"
  exit 1
fi

DIRECTORY=$1
SEARCH_STRING=$2
REPLACE_STRING=$3

# 检查是否存在指定目录
if [ ! -d "$DIRECTORY" ]; then
  echo "Error: Directory does not exist: $DIRECTORY"
  exit 1
fi

# 使用 find 和 sed 进行查找和替换操作
find "$DIRECTORY" -type f \( -name "*.cpp" -or -name "*.hpp" -or -name "CMakeLists.txt" \) -exec sed -i "s|$SEARCH_STRING|$REPLACE_STRING|g" {} +

echo "Replacement complete."
