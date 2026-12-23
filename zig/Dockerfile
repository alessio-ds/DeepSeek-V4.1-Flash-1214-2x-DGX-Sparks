# syntax=docker/dockerfile:1
# scripts/prepare.sh supplies this file and patches-upstream/ as the build context.
# Both ranks use the same image. Keep PyTorch and Triton for asset generation.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS base
RUN <<'EOF'
    set -eu
    apt-get update
    apt-get install -y --no-install-recommends \
      cmake make libibverbs1 ibverbs-providers rdma-core ffmpeg
    rm -rf /var/lib/apt/lists/*
EOF

# Native JPEG and WebP decoders for vision inputs.
FROM base AS codecs
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
WORKDIR /codecs
RUN <<'EOF'
    set -eu
    mkdir -p /opt/tensorfold/lib
    curl -fsSL -o jpeg.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz"
    echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c -
    tar -xzf jpeg.tar.gz
    cmake -S "libjpeg-turbo-${JPEG_TURBO_VERSION}" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF
    cmake --build jpeg-build -j4 --target install

    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz"
    echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c -
    tar -xzf webp.tar.gz
    cmake -S "libwebp-${WEBP_VERSION}" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
      -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
      -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF
    cmake --build webp-build -j4 --target install
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/
EOF

FROM base AS builder
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_MIRRORS="https://zig.linus.dev/zig"
RUN <<'EOF'
    set -eu
    ok=0
    for base in ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do
        url="${base%/}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"
        echo "zig: trying ${url}"
        if curl --connect-timeout 20 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" \
            && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; then
            ok=1
            break
        fi
        rm -f /tmp/zig.tar.xz
    done
    [ "$ok" = 1 ] || {
        echo "zig ${ZIG_VERSION}: no source served the pinned sha256" >&2
        exit 1
    }
    mkdir -p /opt/zig
    tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1
    rm /tmp/zig.tar.xz
    /opt/zig/zig version
EOF

# Fetch the pinned grammar sources independently of TensorFold patch changes.
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
RUN <<'EOF'
    set -eu
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /deps/xgrammar
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}"
EOF

ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF
WORKDIR /tensorfold
RUN <<'EOF'
    set -eu
    git init -q
    git remote add origin "${TF_REPO}"
    git fetch -q --depth 1 origin "${TF_REF}"
    git checkout -q --detach FETCH_HEAD
    test "$(git rev-parse HEAD)" = "${TF_REF}"
EOF

COPY patches-upstream /opt/tf-patches-upstream
RUN <<'EOF'
    set -eu
    for patch in /opt/tf-patches-upstream/*.patch; do
        [ -e "$patch" ] || continue
        echo "applying $patch"
        git apply --check "$patch"
        git apply "$patch"
    done
EOF

# Keep both Zig caches outside the image and serialize writers on a shared builder.
ARG SM=121
RUN --mount=type=cache,id=dsv41-global-${ZIG_VERSION}-sm${SM},target=/root/.cache/zig,sharing=locked \
    --mount=type=cache,id=dsv41-local-${ZIG_VERSION}-sm${SM},target=/tensorfold/.zig-cache,sharing=locked <<'EOF'
    set -eu
    mkdir -p /opt/tensorfold/share/doc/tensorfold /opt/tensorfold/lib
    /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 "-gencode=arch=compute_${SM},code=sm_${SM}" \
        -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu
    /opt/zig/zig build dsv41-serve \
        -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
        -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin "-Dsm=${SM}" \
        -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4
    /opt/zig/zig build dsv41-assets dsv41-engram-pack \
        -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4
    for tool in tensorfold-dsv41 tf-dsv41 tf-dsv41-token-map tf-dsv41-assets tf-dsv41-engram-pack; do
        test -x "/opt/tensorfold/bin/$tool"
    done
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast --prefix /grammar -j4
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do
        if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/; fi
    done
EOF

FROM base AS runtime
RUN pip install --no-cache-dir av
COPY --from=codecs /opt/tensorfold/lib/ /opt/tensorfold/lib/
COPY --from=builder /opt/tensorfold/ /opt/tensorfold/

ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF
ARG IMAGE_HASH
LABEL tf.hash=${IMAGE_HASH} tf.engine=zig-dsv41 tf.repo=${TF_REPO} tf.ref=${TF_REF}
ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH}
WORKDIR /workspace
