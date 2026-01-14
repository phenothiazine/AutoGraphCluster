import os
import shutil
import tempfile
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from .utils import cosine_similarity, extract_category_prefix

# 配置 Matplotlib 中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def run_clustering_pipeline(processor, uploaded_files, threshold, progress_callback=None):
    # 1. 准备数据
    if progress_callback: progress_callback(0.1, desc="批量计算向量...")

    pool = []
    image_paths = [f.name for f in uploaded_files]
    original_names = [getattr(f, 'orig_name', os.path.basename(f.name)) for f in uploaded_files]

    # 2. 调用模型计算
    vectors = processor.embed(image_paths)

    for i, vec in enumerate(vectors):
        pool.append({
            "name": original_names[i],
            "vec": vec,
            "temp_path": image_paths[i]
        })

    # 3. 建图
    if progress_callback: progress_callback(0.5, desc="构建图谱...")
    G = nx.Graph()
    G.add_nodes_from([p['name'] for p in pool])

    n = len(pool)
    sim_data = []

    for i in range(n):
        row = {"Image": pool[i]['name']}
        for j in range(n):
            if i == j:
                sim = 1.0
            else:
                sim = cosine_similarity(pool[i]['vec'], pool[j]['vec'])

            row[pool[j]['name']] = round(sim, 4)

            if j > i and sim >= threshold:
                G.add_edge(pool[i]['name'], pool[j]['name'], weight=sim)
        sim_data.append(row)

    # 4. 分组
    components = list(nx.connected_components(G))
    components.sort(key=len, reverse=True)

    # 5. 整理文件
    if progress_callback: progress_callback(0.8, desc="整理文件...")
    temp_dir = tempfile.mkdtemp()
    output_dir = os.path.join(temp_dir, "grouped_result")
    os.makedirs(output_dir, exist_ok=True)

    for idx, group in enumerate(components):
        group_list = list(group)
        leader = group_list[0].split('.')[0][:15]
        folder = os.path.join(output_dir, f"Group_{idx + 1}_{leader}")
        os.makedirs(folder, exist_ok=True)
        for fname in group_list:
            # 查找对应临时文件并复制
            for p in pool:
                if p['name'] == fname:
                    shutil.copy2(p['temp_path'], os.path.join(folder, fname))
                    break

    # 6. 绘图
    fig = plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.5, seed=42)

    # 上色逻辑
    node_categories = {node: extract_category_prefix(node) for node in G.nodes()}
    unique_cats = sorted(list(set(node_categories.values())))
    cat_to_id = {cat: i for i, cat in enumerate(unique_cats)}
    node_colors = [cat_to_id[node_categories[n]] for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, node_size=800, node_color=node_colors, cmap=plt.cm.tab20, alpha=0.9)
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=8, font_family='SimHei')
    plt.title(f"聚类图谱 (阈值={threshold}, 组数={len(components)})")
    plt.axis('off')

    plot_path = os.path.join(temp_dir, "graph.png")
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

    return plot_path, pd.DataFrame(sim_data), output_dir