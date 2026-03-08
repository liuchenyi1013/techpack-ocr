# Techpack OCR

Techpack OCR
This project is an OCR (Optical Character Recognition) system built with Python and Docker, integrating PaddleOCR, OpenCV, and other common image‑processing and deep‑learning libraries.
![Techpack Example](assets/demo.png)

## 🛠️ Requirements

Before running the project, make sure the following software is installed:
- [Docker](https://docs.docker.com/get-docker/)
- [Git](https://git-scm.com/)

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/liuchenyi1013/techpack-ocr.git
cd techpack-ocr
```

### 2. Build the Docker image
Run the following command in the project root directory.
(The build process may take several minutes depending on your network speed.)
```
sudo docker build -t techpack-ocr .
```

###3. Run the container
After the image is built, start the container with:
```
sudo docker run --rm \
  -v "$(pwd)/output:/app/output" \
  techpack-ocr \
  python -m app.main \
  --image "examples/techpack_img1.png" \
  --translator deepl \
  --deepl_api_key "fb268619-73aa-4a3d-83b7-8ccbe11f22fe:fx" \
  --glossary assets/glossary_fashion_v2.json \
  --font assets/fonts/SourceHanSansSC-Regular.otf \
  --bold_font assets/fonts/SourceHanSansSC-Bold.otf

```

Debug Mode：
```
sudo docker run --rm \
  -v "$(pwd)/output:/app/output" \
  techpack-ocr \
  python -m app.main \
  --image "examples/techpack_img1.png" \
  --translator deepl \
  --deepl_api_key "fb268619-73aa-4a3d-83b7-8ccbe11f22fe:fx" \
  --glossary assets/glossary_fashion_v2.json \
  --font assets/fonts/SourceHanSansSC-Regular.otf \
  --bold_font assets/fonts/SourceHanSansSC-Bold.otf \
  --debug

```

📂 Project Structure
```
Dockerfile                 # Docker build configuration
requirements.txt           # Python dependencies
app/main.py                # Main program entry point


```

📝 Dependencies
The project relies on the following major libraries:

PaddleOCR & PaddlePaddle

opencv-python-headless

Flask (if applicable)

PyMuPDF, pdf2docx, and other document‑processing libraries


