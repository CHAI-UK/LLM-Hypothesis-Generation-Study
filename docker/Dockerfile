FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ENV PYTHONUNBUFFERED=1
WORKDIR /workspace
