# AutoGraphCluster - 图像自动聚类算法

## 项目简介
本项目基于 **CLIP-ViT-B-32** (语义向量) 和 **图论连通分量** (Graph Connected Components) 实现非结构化图片的无监督自动分类。
核心功能：无需标注与预设组数，自动根据图像语义相似度将图片归类。支持 **工具/肢体/人脸** 的高精度区分，提供 **Web 可视化交互** 与 **批量离线处理** 双模式。

## 目录结构
* `run.py`: 纯算法批量运行脚本，自动读取 `input_images` 并输出结果至 `output_results`。
* `app.py`: Web 可视化界面入口 (Gradio)，支持参数调试与交互式分析。
* `src/`: 核心代码库（包含模型加载、向量计算、图论分组逻辑）。
* `models/`: 存放本地 CLIP 模型权重文件，支持离线运行。
* `input_images/`: 存放待分类的测试图片。
* `output_results/`: 存放分类后的文件夹、相似度矩阵表格及关系图谱。

## 环境依赖
Python 3.10+
请运行以下命令安装依赖：
```bash
pip install -r requirements.txt