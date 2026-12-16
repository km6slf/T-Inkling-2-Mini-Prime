# T-Inkling 2 Mini Prime runner: TernaryNet's llama.cpp fork (CUDA) + llama-server.
# Build:  docker build -t t-inkling-2-mini-prime -f docker/Dockerfile .
ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ARG FORK_REF=inkling-v1.1-93375f4
# GPU architectures to build for: Turing, Ampere, Ada, Hopper, Blackwell (RTX 50)
ARG CUDA_ARCHS="75;80;86;89;90;120"
RUN apt-get update && apt-get install -y --no-install-recommends git cmake ninja-build build-essential ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --branch ${FORK_REF} --depth 1 https://github.com/TernaryNet/llama.cpp /src
WORKDIR /src
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && ninja -C build llama-server \
    && mkdir -p /out && cp build/bin/llama-server /out/ && find build -name "*.so*" -exec cp -P {} /out/ \;

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libcurl4 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /opt/tinkling/
COPY docker/entrypoint.sh /opt/tinkling/entrypoint.sh
ENV LD_LIBRARY_PATH=/opt/tinkling PATH=/opt/tinkling:$PATH
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD curl -sf http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/opt/tinkling/entrypoint.sh"]
