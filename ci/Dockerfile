# One pinned build for both platforms.
#   docker build -f ci/Dockerfile --output out .
# leaves out/native/{uncrashed_agent.dll,inject.exe} and out/dist/{uncrashed-mcp-<version>.zip,SHA256SUMS}.
# The DLL/injector are Windows PE files on every host (the game runs natively or under
# Proton), and the Python package is pure Python, so this one Linux build serves Windows and Linux.

# Debian 12.12 (bookworm) slim, pinned by digest so the base never moves under us.
# Bookworm ships Python 3.11, the version the project is developed on; 3.13 dedents
# docstrings and breaks the tool-description baseline tests.
FROM debian:12.12-slim@sha256:d5d3f9c23164ea16f31852f95bd5959aad1c5e854332fe00f7b3a20fcc9f635c AS build

ARG ZIG_VERSION=0.14.1
ARG ZIG_SHA256=24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c

# gcc is for the tests only: some compile the native headers with the host compiler.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates curl xz-utils \
      gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz \
 && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz
ENV PATH=/opt/zig:$PATH

# Unprivileged, so permission tests (read-only folders) run instead of being skipped as root.
RUN useradd --create-home builder && install -d -o builder /src
USER builder
WORKDIR /src
COPY --chown=builder . .
RUN bash scripts/ci.sh

# Only the outputs end up in --output.
FROM scratch
COPY --from=build /src/out/native/uncrashed_agent.dll /src/out/native/inject.exe /native/
COPY --from=build /src/out/dist/ /dist/
