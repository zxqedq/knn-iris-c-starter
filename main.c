/*
    KNN 鸢尾花分类器 - 程序入口 (完善 + 拓展版)

    ───────────────────────── 出处来源 ─────────────────────────
    上游仓库 : gragi-1/ML_in_C
    地址     : https://github.com/gragi-1/ML_in_C
    原始文件 : KNN_ML/knn_algorithm_main.c
    原始作者 : gragi-1
    获取日期 : 2026-12-03
    许可说明 : 上游仓库未附带 LICENSE 文件; 仅用于学习与教学。

    ───────────────────────── 改动说明 ─────────────────────────
    [保留]  主流程: 读数据 -> 打乱 -> 划分训练/测试集 -> 标准化 -> KNN 评估。
    [新增]  命令行参数:
              -k <近邻数>        默认 3
              -r <测试集比例>    默认 0.2
              -s <随机种子>      默认 0 (使用固定种子, 结果可复现)
              -f <数据集路径>    默认 iris.data
    [新增]  打印训练/测试样本数、K 值、准确率与 3x3 混淆矩阵。
    [修复]  原始依赖 gnuplot 出图, 本版本去掉该外部依赖, 改为终端文本输出。
*/

#include "knn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 打印使用说明 */
static void print_usage(const char *prog) {
    printf("用法: %s [-k 近邻数] [-r 测试集比例] [-s 随机种子] [-f 数据集路径]\n", prog);
    printf("示例: %s -k 5 -r 0.2 -s 42\n", prog);
}

int main(int argc, char **argv) {
    int k = 3;
    double test_ratio = 0.2;
    unsigned int seed = 0;
    const char *filename = "iris.data";

    /* 解析命令行参数 */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) {
            k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            test_ratio = atof(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            seed = (unsigned int)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            filename = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "未知参数: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (k < 1) {
        fprintf(stderr, "K 值必须大于等于 1\n");
        return 1;
    }
    if (test_ratio <= 0.0 || test_ratio >= 1.0) {
        fprintf(stderr, "测试集比例必须在 0~1 之间\n");
        return 1;
    }

    /* 1. 读取数据集 */
    int count = 0;
    Sample *data = read_dataset(filename, &count);
    if (data == NULL || count == 0) {
        fprintf(stderr, "数据集为空或读取失败: %s\n", filename);
        return 1;
    }
    printf("已读取样本数: %d\n", count);

    /* 2. 打乱数据 (固定种子便于复现) */
    shuffle(data, count, seed);

    /* 3. 划分训练 / 测试集 */
    Sample *train = NULL, *test = NULL;
    int train_count = 0, test_count = 0;
    split_dataset(data, count, &train, &train_count,
                  &test, &test_count, test_ratio);
    printf("训练集: %d 条 | 测试集: %d 条 | K = %d\n",
           train_count, test_count, k);

    /* 4. 标准化 (使用训练集统计量) */
    standardize(train, train_count, test, test_count);

    /* 5. 评估并统计混淆矩阵 */
    int confusion[MAX_CLASSES][MAX_CLASSES] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    double accuracy = evaluate(train, train_count, test, test_count,
                               k, confusion);

    printf("\nKNN 分类准确率: %.2f%%\n", accuracy * 100.0);

    /* 6. 打印混淆矩阵 (行=真实, 列=预测) */
    printf("\n混淆矩阵 (行=真实类别, 列=预测类别):\n");
    printf("%-18s", "");
    for (int c = 0; c < MAX_CLASSES; c++) {
        printf("%-16s", label_to_name(c));
    }
    printf("\n");
    for (int r = 0; r < MAX_CLASSES; r++) {
        printf("%-18s", label_to_name(r));
        for (int c = 0; c < MAX_CLASSES; c++) {
            printf("%-16d", confusion[r][c]);
        }
        printf("\n");
    }

    /* 7. 释放内存 */
    free(data);
    free(train);
    free(test);
    return 0;
}
