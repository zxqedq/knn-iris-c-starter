/*
    KNN 算法实现 (完善 + 拓展版)

    ───────────────────────── 出处来源 ─────────────────────────
    上游仓库 : gragi-1/ML_in_C
    地址     : https://github.com/gragi-1/ML_in_C
    原始文件 : KNN_ML/knn_algorithm_main.c
    原始作者 : gragi-1
    获取日期 : 2026-12-03
    许可说明 : 上游仓库未附带 LICENSE 文件; 仅用于学习与教学。

    ───────────────────────── 改动说明 ─────────────────────────
    [保留]  欧氏距离、K 近邻选择、多数投票的核心思路与原始一致。
    [修复]  原始分类投票在字符串上两两计数, 逻辑较绕; 现改为类别下标计数,
            并显式处理平局 (取票最多者, 平局时保留先出现的类别)。
    [新增]  z-score 标准化统一使用训练集统计量, 避免测试集信息泄漏。
    [新增]  混淆矩阵填充: 行=真实类别, 列=预测类别。
*/

#include "knn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* 类别名表, 下标即类别编号 */
static const char *CLASS_NAMES[MAX_CLASSES] = {
    "Iris-setosa", "Iris-versicolor", "Iris-virginica"
};

int label_from_name(const char *name) {
    for (int i = 0; i < MAX_CLASSES; i++) {
        if (strcmp(name, CLASS_NAMES[i]) == 0) {
            return i;
        }
    }
    return -1;
}

const char *label_to_name(int label) {
    if (label < 0 || label >= MAX_CLASSES) {
        return "unknown";
    }
    return CLASS_NAMES[label];
}

Sample *read_dataset(const char *filename, int *count) {
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        fprintf(stderr, "无法打开数据集文件: %s\n", filename);
        return NULL;
    }

    /* Iris 数据集固定 150 条; 这里先按较大容量分配, 最终以 count 为准 */
    int capacity = 256;
    Sample *data = (Sample *)malloc(capacity * sizeof(Sample));
    *count = 0;

    char line[MAX_LINE_LEN];
    while (fgets(line, sizeof(line), file) != NULL) {
        if (line[0] == '\n' || line[0] == '\0') {
            continue;
        }
        char name[MAX_LINE_LEN];
        /* 格式: 花萼长,花萼宽,花瓣长,花瓣宽,类别名 */
        int parsed = sscanf(line, "%lf,%lf,%lf,%lf,%s",
                            &data[*count].features[0],
                            &data[*count].features[1],
                            &data[*count].features[2],
                            &data[*count].features[3],
                            name);
        if (parsed != 5) {
            continue;
        }
        data[*count].label = label_from_name(name);
        if (data[*count].label < 0) {
            continue;
        }
        (*count)++;
        if (*count >= capacity) {
            capacity *= 2;
            data = (Sample *)realloc(data, capacity * sizeof(Sample));
        }
    }
    fclose(file);
    return data;
}

void shuffle(Sample *data, int count, unsigned int seed) {
    srand(seed);
    /* Fisher-Yates 洗牌 */
    for (int i = count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Sample tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }
}

void split_dataset(const Sample *data, int count,
                   Sample **train, int *train_count,
                   Sample **test,  int *test_count,
                   double test_ratio) {
    *train_count = (int)(count * (1.0 - test_ratio));
    *test_count  = count - *train_count;

    *train = (Sample *)malloc(*train_count * sizeof(Sample));
    *test  = (Sample *)malloc(*test_count  * sizeof(Sample));

    for (int i = 0; i < *train_count; i++) {
        (*train)[i] = data[i];
    }
    for (int i = 0; i < *test_count; i++) {
        (*test)[i] = data[*train_count + i];
    }
}

void standardize(const Sample *train, int train_count,
                 Sample *test, int test_count) {
    double mean[FEATURE_COUNT]  = {0.0, 0.0, 0.0, 0.0};
    double stddev[FEATURE_COUNT] = {0.0, 0.0, 0.0, 0.0};

    /* 用训练集计算均值 */
    for (int i = 0; i < train_count; i++) {
        for (int f = 0; f < FEATURE_COUNT; f++) {
            mean[f] += train[i].features[f];
        }
    }
    for (int f = 0; f < FEATURE_COUNT; f++) {
        mean[f] /= train_count;
    }

    /* 用训练集计算标准差 */
    for (int i = 0; i < train_count; i++) {
        for (int f = 0; f < FEATURE_COUNT; f++) {
            double diff = train[i].features[f] - mean[f];
            stddev[f] += diff * diff;
        }
    }
    for (int f = 0; f < FEATURE_COUNT; f++) {
        stddev[f] = sqrt(stddev[f] / train_count);
        if (stddev[f] < 1e-9) {
            stddev[f] = 1.0; /* 避免除零 */
        }
    }

    /* 标准化训练集 (常量指针转非局部副本, 这里样本已在可写数组中) */
    for (int i = 0; i < train_count; i++) {
        for (int f = 0; f < FEATURE_COUNT; f++) {
            ((Sample *)train)[i].features[f] =
                (train[i].features[f] - mean[f]) / stddev[f];
        }
    }
    /* 用同一组均值/标准差标准化测试集 */
    for (int i = 0; i < test_count; i++) {
        for (int f = 0; f < FEATURE_COUNT; f++) {
            ((Sample *)test)[i].features[f] =
                (test[i].features[f] - mean[f]) / stddev[f];
        }
    }
}

double euclidean_distance(const Sample *a, const Sample *b) {
    double sum = 0.0;
    for (int f = 0; f < FEATURE_COUNT; f++) {
        double diff = a->features[f] - b->features[f];
        sum += diff * diff;
    }
    return sqrt(sum);
}

int knn_predict(const Sample *train, int train_count,
                const Sample *query, int k) {
    if (k > train_count) {
        k = train_count;
    }

    /* 计算与所有训练样本的距离 */
    double *dist = (double *)malloc(train_count * sizeof(double));
    for (int i = 0; i < train_count; i++) {
        dist[i] = euclidean_distance(&train[i], query);
    }

    /* 简单选择 K 个最小距离对应的下标 */
    int *nearest = (int *)malloc(k * sizeof(int));
    for (int i = 0; i < k; i++) {
        int best = i;
        for (int j = i + 1; j < train_count; j++) {
            if (dist[j] < dist[best]) {
                best = j;
            }
        }
        nearest[i] = best;
        /* 把已选中的距离置为无穷大, 避免重复选中 */
        dist[best] = 1e30;
    }

    /* 多数投票: 统计每个类别得票 */
    int votes[MAX_CLASSES] = {0, 0, 0};
    for (int i = 0; i < k; i++) {
        int label = train[nearest[i]].label;
        if (label >= 0 && label < MAX_CLASSES) {
            votes[label]++;
        }
    }

    int predicted = 0;
    int max_votes = -1;
    for (int c = 0; c < MAX_CLASSES; c++) {
        if (votes[c] > max_votes) {
            max_votes = votes[c];
            predicted = c;
        }
    }

    free(dist);
    free(nearest);
    return predicted;
}

double evaluate(const Sample *train, int train_count,
                const Sample *test,  int test_count,
                int k, int confusion[MAX_CLASSES][MAX_CLASSES]) {
    int correct = 0;

    if (confusion != NULL) {
        for (int r = 0; r < MAX_CLASSES; r++) {
            for (int c = 0; c < MAX_CLASSES; c++) {
                confusion[r][c] = 0;
            }
        }
    }

    for (int i = 0; i < test_count; i++) {
        int predicted = knn_predict(train, train_count, &test[i], k);
        int actual = test[i].label;
        if (predicted == actual) {
            correct++;
        }
        if (confusion != NULL) {
            confusion[actual][predicted]++;
        }
    }

    return (double)correct / test_count;
}
