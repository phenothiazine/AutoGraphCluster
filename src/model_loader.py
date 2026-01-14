import os
from fastembed import ImageEmbedding

class LocalImageProcessor:
    def __init__(self, model_dir):
        """
        model_dir: 指向 models/clip-ViT-B-32-vision 的路径
        """
        print(f">>> 正在加载本地模型: {model_dir}")
        self.model = ImageEmbedding(
            model_name="Qdrant/clip-ViT-B-32-vision",
            specific_model_path=model_dir,
            # 如果需要 GPU，解开下面注释
            # providers=["CUDAExecutionProvider"],
            # device_ids=[0]
        )
        print(">>> 模型加载完成！")

    def embed(self, image_paths):
        """批量计算向量"""
        # fastembed 原生支持 list 输入，自动 batch 处理
        return list(self.model.embed(image_paths))