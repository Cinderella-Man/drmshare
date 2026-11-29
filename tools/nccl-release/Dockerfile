# The build environment of the NCCL fork's prebuilt libraries (build.sh passes BASE).
# NVIDIA's CUDA devel image on Ubuntu 22.04: glibc 2.35 and GCC 11, so the library loads on Ubuntu 22.04 and newer,
# Debian 12 and newer, and other distributions with glibc 2.35 or newer.
ARG BASE
FROM ${BASE}
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libvulkan-dev python3 xz-utils \
 && rm -rf /var/lib/apt/lists/*
