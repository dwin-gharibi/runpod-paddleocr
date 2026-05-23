FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
       python3-pip python3-dev build-essential \
       libgl1 libglib2.0-0 libgomp1 \
       poppler-utils \
       ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN ldconfig /usr/local/cuda-12.1/compat/ || true

RUN python3 -m pip install --no-cache-dir --upgrade pip

RUN python3 -m pip install --no-cache-dir \
        paddlepaddle-gpu==2.6.1.post120 \
        -i https://www.paddlepaddle.org.cn/packages/stable/cu120/ \
 || python3 -m pip install --no-cache-dir \
        paddlepaddle-gpu \
        -i https://www.paddlepaddle.org.cn/packages/stable/cu120/

COPY requirements.txt /app/requirements.txt
RUN grep -v '^paddlepaddle-gpu' /app/requirements.txt > /app/requirements.runtime.txt \
    && python3 -m pip install --no-cache-dir -r /app/requirements.runtime.txt

COPY . /app/

ENV PYTHONUNBUFFERED=1 \
    PADDLE_LANGS=en \
    PADDLE_USE_GPU=true \
    HUB_HOME=/app/.paddlehub \
    PADDLEOCR_HOME=/app/.paddleocr

CMD ["python3", "-u", "handler.py"]
