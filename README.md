# Techpack OCR

这是一个基于 Python 和 Docker 构建的 OCR（光学字符识别）项目，集成了 PaddleOCR、OpenCV 等常用图像处理和深度学习库。

## 🛠️ 环境要求

在运行本项目之前，请确保您的机器上已安装以下软件：
- [Docker](https://docs.docker.com/get-docker/)
- [Git](https://git-scm.com/)

## 🚀 快速开始

### 1. 克隆仓库
首先，将本项目克隆到本地：
```bash
git clone https://github.com/liuchenyi1013/techpack-ocr.git
cd techpack-ocr


### 2. 构建 Docker 镜像
在项目根目录下运行以下命令来构建 Docker 镜像（这可能需要几分钟时间，具体取决于您的网络情况）：
sudo docker build -t techpack-ocr .


###3. 运行容器
镜像构建完成后，使用以下命令启动容器：

sudo docker run --rm   -v "$(pwd)/output:/app/output"   techpack-ocr   python -m app.main   --image "examples/techpack_img1.png"   --translator deepl   --deepl_api_key "fb268619-73aa-4a3d-83b7-8ccbe11f22fe:fx"   --glossary assets/glossary_fashion_v2.json   --font assets/fonts/SourceHanSansSC-Regular.otf   --bold_font assets/fonts/SourceHanSansSC-Bold.otf


📂 项目结构
Dockerfile : Docker 镜像构建配置
requirements.txt : Python 依赖包列表
main.py : 项目主程序入口 (请根据实际情况修改)

📝 依赖说明
本项目主要依赖以下核心库：

paddleocr & paddlepaddle
opencv-python-headless
Flask (如适用)
PyMuPDF, pdf2docx 等文档处理库


