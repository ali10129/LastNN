FROM mcr.microsoft.com/vscode/devcontainers/base:ubuntu-24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt -y update && apt -y upgrade && apt -y install \
    python3 \
    python3-pip 

RUN pip install --no-cache-dir --break-system-packages \
    numpy \
    torch \
    torchvision \
    cupy-cuda12x \
    scikit-learn \
    ipykernel \
    jupyterlab \
    matplotlib \
    pandas \
    plotext
