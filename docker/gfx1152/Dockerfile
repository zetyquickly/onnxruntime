FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates gnupg wget && \
    rm -rf /var/lib/apt/lists/*

COPY rocm.gpg /etc/apt/keyrings/rocm.gpg
COPY amdgpu.list rocm.list /etc/apt/sources.list.d/

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        amdrocm amdrocm-runtime amdrocm-runtime-dev \
        amdrocm-dnn-dev amdrocm-developer-tools \
        amdrocm-blas-dev amdrocm-ccl-dev amdrocm-fft-dev \
        amdrocm-hipblas-common-dev amdrocm-hipfile-dev amdrocm-llvm-dev \
        amdrocm-opencl-dev amdrocm-rand-dev amdrocm-rccl-dev \
        amdrocm-rocshmem-dev amdrocm-solver-dev amdrocm-sparse-dev && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential git cmake ninja-build pkg-config \
        libdrm-dev libnuma-dev \
        python3 python3-venv python3-pip python3-dev && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/build-venv && \
    /opt/build-venv/bin/pip install --no-cache-dir \
        coloredlogs flatbuffers packaging protobuf wheel psutil numpy setuptools

ENV PATH="/opt/build-venv/bin:/opt/rocm/bin:${PATH}"

WORKDIR /work
