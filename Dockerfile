# Zero-UMD Direct-xe OCI container for XeDeek (glibc 2.36 >= Ubuntu 22.04 glibc 2.35 release binary).
# Digest tracks gcr.io/distroless/cc-debian12:latest (linux/amd64: sha256:6dc8478fd8e790ae427aeff51e588573dec83b13adb7e5d10505a717927009b5).
FROM gcr.io/distroless/cc-debian12:latest@sha256:e5d81ddde149641e2a9ba55be4545bc125c67de07508b03ba4c22e6eb0ded5aa

ARG XEDEEK_BIN=xedeek

LABEL org.opencontainers.image.source="https://github.com/fdkevin0/XeDeek" \
      org.opencontainers.image.description="Zero-SYCL, zero-UMD Direct-xe Intel Arc LLM inference engine" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

ENV HOME=/root \
    XDG_CONFIG_HOME=/root/.config \
    XDG_DATA_HOME=/root/.local/share \
    XDG_CACHE_HOME=/root/.cache \
    XDG_STATE_HOME=/root/.local/state

COPY ${XEDEEK_BIN} /usr/local/bin/xedeek
COPY docker/daemon.json /root/.config/xedeek/daemon.json

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/xedeek"]
CMD ["daemon", "run"]
