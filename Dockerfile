FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

# 安装系统级依赖
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 复制清理后的 requirements.txt 并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

CMD ["python", "app/main.py"]
