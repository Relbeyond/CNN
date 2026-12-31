# 数据集下载与准备

[返回项目首页](../README.md) · 所有命令从项目根目录运行。只学习前五个网络时，准备 FashionMNIST 即可。

[忽略规则](../.gitignore) 排除了 `dataset/` 和 `data/`。克隆后看不到这两个目录是正常的。猫狗和水稻部分提供的是类别结构兼容的公开数据源，不保证与原实验的样本、划分或指标一致。下载前请查看各自的许可和引用要求。

## 1. FashionMNIST：服饰十分类

运行 `python LeNet/LeNet_predict.py` 或任一服饰训练脚本即可自动下载。原图是 28×28 灰度图，各网络在加载时自行调整尺寸。

如果训练机器无法联网，在可联网的机器上从 [Zalando 官方数据目录](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) 下载以下四个 gzip 文件，分别解压并复制到训练机器。最终应看到以下**不带 .gz 后缀**的文件：

```text
dataset/FashionMNIST/raw/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images-idx3-ubyte
└── t10k-labels-idx1-ubyte
```

如果仍触发下载，检查目录大小写、文件名和解压层级。不要把图片转换成 JPG。

## 2. 猫狗二分类

从 [Microsoft 下载中心：Kaggle Cats and Dogs Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765) 下载并解压压缩包。将 `PetImages/Cat` 和 `PetImages/Dog` 中的图片分别放入下面两个文件夹。不要把整个 `PetImages` 目录放到类别层。

```text
data/data_cat_dog/
├── cat/
│   ├── 0.jpg
│   └── …
└── dog/
    ├── 0.jpg
    └── …
```

按下文的「划分前检查」整理图片，再运行：

```bash
python GoogleNet1/data_partitioning.py
python GoogleNet1/mean_std.py
```

输出目录为 `data/data_cd_train/train/` 和 `data/data_cd_train/test/`。将统计结果中的 **Mean 和 Std** 按 RGB 顺序填入[猫狗训练脚本](../GoogleNet1/dogcat_train.py)的 `transforms.Normalize`，不要把 Variance 当作 Std。保存后训练：

```bash
python GoogleNet1/dogcat_train.py
```

## 3. 水稻品种五分类

打开 [Kaggle：Rice Image Dataset（Murat Koklu）](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)，点击 Download，按页面提示登录并解压。将包含图片的五个类别文件夹直接放到 `data/Rice/` 下，保留原有拼写。

```text
data/Rice/
├── Arborio/
├── Basmati/
├── Ipsala/
├── Jasmine/
└── Karacadag/
```

完成下方检查后运行：

```bash
python RiceNet/data_partitioning.py
python RiceNet/mean_std.py
```

输出目录为 `data/Rice_train/train/` 和 `data/Rice_train/test/`。把 Mean 和 Std 同步填入[训练](../RiceNet/Rice_train.py)、[测试](../RiceNet/Rice_test.py)和[预测](../RiceNet/Rice_predict.py)中的 `transforms.Normalize`。统计脚本只打印结果，不会修改源码。使用已有权重时，应沿用训练该权重时的标准化参数。

```bash
python RiceNet/Rice_train.py
python RiceNet/Rice_test.py
python RiceNet/Rice_predict.py
```

## 划分前检查

- **类别层级：** 每个一级子目录会被当成一个类别。图片须直接放在类别目录内，支持 JPG、JPEG 和 PNG，不递归搜索。不要混入额外目录。
- **图片质量：** 先备份原始数据，把空文件、无法解码的图片移出工作副本。脚本按后缀筛选，不能保证每张图都能读取。
- **避免数据泄漏：** 划分脚本按文件抽样，不会按内容去重。同一图片即使文件名不同，也可能同时出现在训练集和测试集。建议先按内容去重；若同一图片有不同标签，先核对标注。
- **重新划分：** 如果换过数据或做过去重，先把旧输出目录移到别处备份，再重新运行。脚本不会清空旧结果；若另一分区已有同名图片，会报 `FileExistsError`。

## 为什么划分两次？

[猫狗划分脚本](../GoogleNet1/data_partitioning.py)和[水稻划分脚本](../RiceNet/data_partitioning.py)先按类别抽出约 10% 的图片作为测试集，其余复制到训练目录，原始图片保留。训练脚本再把训练目录按 8:2 分成训练和验证子集，不会在磁盘上生成 `val/`。

以每类 1,000 张图片为例，最终约 720 张用于更新参数，180 张用于选择最佳模型，100 张留作最终测试。统计脚本按与训练脚本相同的随机种子（42）选取训练子集，缩放到 224×224 后计算 RGB 均值和标准差。统计后不要再增删或重命名图片，否则划分可能改变。
