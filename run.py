import os
import sys
import shutil
import time
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import re
from tqdm import tqdm  # 进度条库，如果没有就在 requirements.txt 加一下

# ---------------------------------------------------------
# 1. 路径与环境配置 (全自动相对路径)
# ---------------------------------------------------------
# 获取当前脚本所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 定义关键目录
INPUT_DIR = os.path.join(BASE_DIR, "input_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_results")
MODEL_DIR = os.path.join(BASE_DIR, "models", "clip-ViT-B-32-vision")

# 解决中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入 src 模块
sys.path.append(BASE_DIR)
from src.model_loader import LocalImageProcessor

# ---------------------------------------------------------
# 2. 参数设置
# ---------------------------------------------------------
# 相似度阈值 (根据之前的经验设置)
SIMILARITY_THRESHOLD = 0.85


# ---------------------------------------------------------
# 3. 辅助函数
# ---------------------------------------------------------
def cosine_similarity(vec_a, vec_b):
    import numpy as np
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0: return 0.0
    return np.dot(vec_a, vec_b) / (norm_a * norm_b)


def extract_category_prefix(filename):
    """提取文件名前缀作为真值类别 (用于绘图上色)"""
    match = re.match(r"^([^\d]+)", os.path.splitext(filename)[0])
    return match.group(1) if match else "Unknown"


# ---------------------------------------------------------
# 4. 主程序逻辑
# ---------------------------------------------------------
def main():
    print("=" * 60)
    print(f"🚀 图像自动聚类算法启动")
    print(f"📂 输入目录: {INPUT_DIR}")
    print(f"📂 输出目录: {OUTPUT_DIR}")
    print(f"🎚️  聚类阈值: {SIMILARITY_THRESHOLD}")
    print("=" * 60)

    # --- A. 初始化 ---
    if os.path.exists(OUTPUT_DIR):
        print(">>> 清理旧结果...")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 检查输入
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"❌ 错误: 输入目录不存在！已自动创建 {INPUT_DIR}，请放入图片后重试。")
        return

    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
    if not image_files:
        print("❌ 错误: 输入目录是空的，请放入图片。")
        return

    # --- B. 加载模型 ---
    print("\n>>> [1/4] 正在加载本地模型...")
    try:
        processor = LocalImageProcessor(MODEL_DIR)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}\n请确保 'models' 文件夹完整。")
        return

    # --- C. 计算向量 ---
    print(f"\n>>> [2/4] 正在计算 {len(image_files)} 张图片的向量...")
    pool = []
    file_paths = [os.path.join(INPUT_DIR, f) for f in image_files]

    start_time = time.time()

    # 批量计算
    try:
        vectors = processor.embed(file_paths)
    except Exception as e:
        print(f"❌ 向量计算出错: {e}")
        return

    for i, fname in enumerate(image_files):
        pool.append({
            "name": fname,
            "vec": vectors[i],
            "path": file_paths[i]
        })

    print(f"    ✅ 计算完成，耗时 {time.time() - start_time:.2f} 秒")

    # --- D. 建图与分组 ---
    print(f"\n>>> [3/4] 构建图谱并分组...")
    G = nx.Graph()
    G.add_nodes_from(image_files)

    n = len(pool)
    sim_data = []  # 用于保存矩阵

    # 使用 tqdm 显示进度条
    for i in tqdm(range(n), desc="矩阵计算中"):
        row_data = {"Image": pool[i]['name']}
        for j in range(n):
            if i == j:
                sim = 1.0
            else:
                sim = cosine_similarity(pool[i]['vec'], pool[j]['vec'])

            row_data[pool[j]['name']] = round(sim, 4)

            # 连线逻辑
            if j > i and sim >= SIMILARITY_THRESHOLD:
                G.add_edge(pool[i]['name'], pool[j]['name'], weight=sim)

        sim_data.append(row_data)

    # 保存矩阵 Excel
    df = pd.DataFrame(sim_data)
    df.to_csv(os.path.join(OUTPUT_DIR, "similarity_matrix.csv"), index=False, encoding="utf-8-sig")

    # 获取分组
    components = list(nx.connected_components(G))
    components.sort(key=len, reverse=True)
    print(f"    ✅ 识别出 {len(components)} 个分组")

    # --- E. 结果输出与绘图 ---
    print(f"\n>>> [4/4] 整理文件与绘图...")

    # 1. 物理移动文件
    for idx, group in enumerate(components):
        group_list = list(group)
        leader = group_list[0].split('.')[0][:15]
        folder_name = f"Group_{idx + 1}_{leader}"
        target_path = os.path.join(OUTPUT_DIR, folder_name)

        os.makedirs(target_path, exist_ok=True)

        for fname in group_list:
            src = os.path.join(INPUT_DIR, fname)
            dst = os.path.join(target_path, fname)
            shutil.copy2(src, dst)

    # 2. 绘制可视化图
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.5, seed=42)

    # 颜色映射 (基于文件名真值)
    node_cats = {n: extract_category_prefix(n) for n in G.nodes()}
    unique_cats = sorted(list(set(node_cats.values())))
    cat_id_map = {cat: i for i, cat in enumerate(unique_cats)}
    node_colors = [cat_id_map[node_cats[n]] for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, node_size=800, node_color=node_colors, cmap=plt.cm.tab20, alpha=0.9)
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=8, font_family='SimHei')

    plt.title(f"聚类结果 (阈值={SIMILARITY_THRESHOLD}, 组数={len(components)})")
    plt.axis('off')
    plt.savefig(os.path.join(OUTPUT_DIR, "graph_result.png"), bbox_inches='tight', dpi=150)

    print("\n" + "=" * 60)
    print(f"🎉 全部完成！")
    print(f"📂 结果已保存在: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()