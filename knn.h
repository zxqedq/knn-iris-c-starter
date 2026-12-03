/*
    KNN 鸢尾花分类器 - 公共声明 (完善 + 拓展版)

    ───────────────────────── 出处来源 ─────────────────────────
    上游仓库 : gragi-1/ML_in_C
    地址     : https://github.com/gragi-1/ML_in_C
    原始文件 : KNN_ML/knn_algorithm_main.c
    原始作者 : gragi-1
    获取日期 : 2026-12-03
    许可说明 : 上游仓库未附带 LICENSE 文件; 本项目仅用于个人学习与教学,
              版权归原作者所有, 如需公开发布请先取得原作者授权。
    数据集   : Fisher's Iris Data, 源自 UCI 机器学习仓库。

    ───────────────────────── 相对原始实现的改动 ─────────────────────────
    [保留]  C 语言从零实现 K 近邻: 读取 iris.data -> 打乱 -> 划分训练/测试集
            -> 标准化 -> 欧氏距离 -> 多数投票 -> 输出准确率。
    [拆分]  原始所有函数与 main 混在一个 .c 文件; 本版本把声明抽到 knn.h,
            实现放到 knn.c, 入口留在 main.c, 结构更清晰。
    [新增]  类别映射为固定下标 (0/1/2), 便于输出 3x3 混淆矩阵。
    [新增]  命令行可配置 K 值与测试集比例, 并支持随机种子复现。
*/

#ifndef KNN_H
#define KNN_H

#define FEATURE_COUNT 4
#define MAX_CLASSES   3
#define MAX_LINE_LEN   256

/* 单个鸢尾花样本: 4 项特征 + 类别下标 */
typedef struct {
    double features[FEATURE_COUNT];
    int    label;
} Sample;

/* 把类别字符串映射为下标: setosa=0, versicolor=1, virginica=2; 无法识别返回 -1 */
int  label_from_name(const char *name);

/* 把下标还原为类别字符串 (与上面互逆) */
const char *label_to_name(int label);

/* 读取数据集文件, 返回样本数组, *count 写出样本数量; 失败返回 NULL */
Sample *read_dataset(const char *filename, int *count);

/* Fisher-Yates 打乱; seed 为随机种子, 便于复现 */
void   shuffle(Sample *data, int count, unsigned int seed);

/* 按 test_ratio 划分训练/测试集; 调用方负责释放 *train / *test */
void   split_dataset(const Sample *data, int count,
                     Sample **train, int *train_count,
                     Sample **test,  int *test_count,
                     double test_ratio);

/* 用训练集均值/标准差对训练集与测试集做 z-score 标准化 */
void   standardize(const Sample *train, int train_count,
                   Sample *test, int test_count);

/* 计算两个样本的欧氏距离 */
double euclidean_distance(const Sample *a, const Sample *b);

/* 对单个查询样本做 KNN 预测, 返回预测类别下标 */
int    knn_predict(const Sample *train, int train_count,
                   const Sample *query, int k);

/* 在测试集上评估, 返回准确率 (0~1); 若混淆矩阵矩阵传入则填充 3x3 */
double evaluate(const Sample *train, int train_count,
                const Sample *test,  int test_count,
                int k, int confusion[MAX_CLASSES][MAX_CLASSES]);

#endif /* KNN_H */
