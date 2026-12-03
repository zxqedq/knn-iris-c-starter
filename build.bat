@echo off
REM 一键编译脚本 (Windows, 使用 MinGW gcc)
REM 用法: 双击或在命令行执行 build.bat
gcc -std=c11 -Wall -Wextra -O2 main.c knn.c -o knn_iris.exe -lm
if %ERRORLEVEL% EQU 0 (
    echo 编译成功: knn_iris.exe
) else (
    echo 编译失败, 请检查是否已安装 gcc (MinGW)
)
