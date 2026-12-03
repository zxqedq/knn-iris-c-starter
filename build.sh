#!/usr/bin/env bash
# 一键编译脚本 (macOS / Linux, 使用 gcc 或 clang)
set -e
cc -std=c11 -Wall -Wextra -O2 main.c knn.c -o knn_iris -lm
echo "编译成功: ./knn_iris"
