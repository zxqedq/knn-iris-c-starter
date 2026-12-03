# KNN 鸢尾花分类器（C 语言入门版）

> 本项目用 **C 语言**从零实现一个 K 近邻（K-Nearest Neighbors, KNN）分类器，
> 在经典鸢尾花（Iris）数据集上完成训练/测试与准确率评估。
> 难度与上一版 Python 项目相当，面向 C 语言与机器学习初学者，不依赖任何机器学习框架，
> 仅使用 C 标准库与数学库 `libm`。

---

## 一、出处来源（版权信息）

| 项目 | 内容 |
| --- | --- |
| 上游仓库 | [gragi-1/ML_in_C](https://github.com/gragi-1/ML_in_C) |
| 参照文件 | `KNN_ML/knn_algorithm_main.c`（C 语言 KNN 入门实现） |
| 上游作者 | gragi-1 |
| 获取日期 | 2026-12-03 |
| 数据集 | Fisher's Iris Data，源自 [UCI 机器学习仓库](https://archive.ics.uci.edu/ml/datasets/Iris)，共 150 条、3 类、4 项特征 |
| 原始许可 | **上游仓库未附带 LICENSE 文件**。本项目仅用于个人学习与教学，原始代码版权归原作者所有；如需公开发布或商用，请先取得原作者授权。 |

> 上游原始 C 文件已原样留存于 `original_source/knn_algorithm_main.c`，供改动前后对照。

## 二、原始参照项目做了什么

上游 C 实现的流程：读取 `iris.data` → Fisher-Yates 打乱 → 按 7:3 划分训练/测试集 →
z-score 标准化 → 计算欧氏距离 → 取 K 近邻 → 字符串多数投票 → 打印准确率，并写出 `results.csv`、
调用 gnuplot 出图。

原始实现的可改进点（本次已处理，详见 `CHANGELOG.md`）：

- 全部函数与 `main` 混在一个 `.c` 文件，结构不够清晰；
- 投票直接在类别字符串上两两计数，逻辑较绕；
- 标准化分别对训练集、测试集各自计算均值/标准差，存在测试集信息泄漏；
- K 值、测试集比例、随机种子写死，不便做对比实验；
- 强依赖 gnuplot 出图，新手环境往往没有安装。

## 三、本次完善与拓展内容

| 文件 | 说明 |
| --- | --- |
| `knn.h` | **新增** 公共结构体与函数声明（样本结构、数据集读取、打乱、划分、标准化、距离、预测、评估） |
| `knn.c` | **新增** KNN 算法实现：类别下标映射、欧氏距离、K 近邻选择、多数投票、混淆矩阵统计 |
| `main.c` | **新增** 程序入口：解析命令行参数、编排流程、打印准确率与 3×3 混淆矩阵 |
| `iris.data` | 鸢尾花数据集（150 条 CSV） |
| `build.bat` / `build.sh` | **新增** 一键编译脚本（Windows / macOS·Linux） |

**保留的核心思路**：C 语言手写 KNN，不调用 sklearn 等任何 ML 框架；距离度量与投票分类的思想与上游一致。

## 四、编译环境

需要一个 C 编译器，任选其一：

- **Windows**：安装 [MinGW-w64](https://www.mingw-w64.org/)，确保 `gcc` 在 PATH 中；
- **macOS**：安装 Xcode Command Line Tools（`xcode-select --install`），自带 `clang`；
- **Linux**：`sudo apt install gcc`（Debian/Ubuntu）。

标准：C11；除标准库外仅链接数学库 `-lm`。

## 五、编译与运行

### 方式一：一键脚本

Windows（CMD / PowerShell）：

```bat
build.bat
```

macOS / Linux：

```bash
bash build.sh
```

### 方式二：手动编译

```bash
# gcc / clang 均可
gcc -std=c11 -Wall -Wextra -O2 main.c knn.c -o knn_iris -lm
```

### 运行

```bash
# Windows
knn_iris.exe
# macOS / Linux
./knn_iris
```

可选命令行参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `-k <近邻数>` | 近邻数量 K | `3` |
| `-r <测试集比例>` | 测试集占比 | `0.2` |
| `-s <随机种子>` | 随机种子（固定后结果可复现） | `0` |
| `-f <数据集路径>` | 数据集文件路径 | `iris.data` |

示例：

```bash
./knn_iris -k 5 -r 0.25 -s 42
```

程序输出训练/测试样本数、K 值、分类准确率，以及行=真实类别、列=预测类别的混淆矩阵。

## 六、目录结构

```
knn-iris-c-starter/
├── main.c                 # 程序入口（参数解析、流程编排、结果输出）
├── knn.h                  # 结构体与函数声明
├── knn.c                  # KNN 算法实现
├── iris.data              # 鸢尾花数据集
├── build.bat              # Windows 一键编译脚本
├── build.sh               # macOS / Linux 一键编译脚本
├── original_source/       # 上游原始 C 文件留存（改动前对照）
│   └── knn_algorithm_main.c
├── .gitignore
├── CHANGELOG.md           # 逐文件改动对照说明
└── README.md              # 本说明文件
```

## 七、新手学习建议

1. 先读 `knn.h` 了解数据结构与各函数职责，再读 `knn.c` 的距离与投票逻辑；
2. 尝试修改 `-k`（1、3、5、7），观察准确率与混淆矩阵变化；
3. 思考：为什么要做标准化？如果不标准化，量纲大的特征会怎样影响距离；
4. 进阶方向（留作后续练习）：保存预测结果到 CSV、对比不同距离度量（曼哈顿距离等）、交叉验证。

## 八、验证情况说明

- 本项目源码已通过 C 编译器语法/类型检查（`-Wall -Wextra` 无警告、无错误）；
- 算法逻辑已用等价实现离线验证：120 条训练 / 30 条测试，K=3 时准确率约 96.67%，混淆矩阵合理；
- 受当前运行环境应用控制策略限制，编译出的可执行文件未能在本机直接运行；在你自己装有 C 编译器的机器上按上述步骤编译即可运行。
