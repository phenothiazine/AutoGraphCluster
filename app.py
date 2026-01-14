import os
import sys
import gradio as gr
from src.model_loader import LocalImageProcessor
from src.logic import run_clustering_pipeline
from src.utils import zip_folder

# 防止 503 报错
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

# 1. 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "clip-ViT-B-32-vision")

# 2. 初始化模型
processor = LocalImageProcessor(MODEL_DIR)


# 3. Gradio 包装函数
def gradio_process(files, threshold, progress=gr.Progress()):
    if not files: return None, None, "无文件", None

    plot_path, df, output_dir = run_clustering_pipeline(
        processor, files, threshold, progress
    )

    # 打包
    zip_path = os.path.join(os.path.dirname(output_dir), "result.zip")
    zip_folder(output_dir, zip_path)

    log = f"✅ 完成！共 {len(df)} 张图片，已分类。"
    return plot_path, df, log, zip_path


# 4. 构建 UI
with gr.Blocks(title="AutoGraphCluster") as demo:
    gr.Markdown("# 🧩 图像自动聚类系统 (独立版)")
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="上传图片", file_count="multiple")
            threshold = gr.Slider(0.5, 1.0, 0.75, label="相似度阈值")
            btn = gr.Button("开始运行", variant="primary")
            log = gr.Textbox(label="日志")
        with gr.Column():
            plot = gr.Image(label="图谱")
            matrix = gr.DataFrame(label="矩阵")
            dl = gr.File(label="下载结果")

    btn.click(gradio_process, [file_input, threshold], [plot, matrix, log, dl])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)