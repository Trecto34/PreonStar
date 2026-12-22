# PreonStar `systemd` and Podman Quadlet Deployment

Templates for running `p36-server` as a supervised service with automatic recovery on Vulkan `VK_ERROR_DEVICE_LOST` and host OOM protection (`--mem-guard-mib 256`).

## Files

- [preonstar.service](preonstar.service) — Native `systemd` unit for `/usr/local/bin/p36-server`.
- [../quadlet/preonstar.container](../quadlet/preonstar.container) — Podman Quadlet unit with `/dev/dri` passthrough.

## Prerequisites

Install PreonStar system-wide (binaries + companion `vulkan/` and `vulkan_w32/` SPIR-V shaders go to `/usr/local/lib/preonstar`, with `/usr/local/bin/p36-server` symlinked):

```sh
sudo make install PREFIX=/usr/local
```

Create a dedicated service account with GPU access (`render` and `video` groups) and model/KV directories:

```sh
sudo useradd --system --user-group --home-dir /var/lib/preonstar \
  --create-home --groups render,video preonstar
sudo install -d -o preonstar -g preonstar /var/lib/preonstar/models /var/lib/preonstar/kv
```

## 1. Native `systemd` Service

1. Copy the unit file and create `/etc/preonstar.env`:

```sh
sudo install -m 0644 tools/packaging/systemd/preonstar.service /etc/systemd/system/preonstar.service
```

2. Create `/etc/preonstar.env` (mode `0600` or `0640` root:preonstar; never commit secrets):

```ini
# Model path (GGUF file or BCQ directory)
P36_MODEL=/var/lib/preonstar/models/Qwen4-35B-A3B-BCQ

# Bind address, port, and context window
P36_HOST=127.0.0.1
P36_PORT=8000
P36_CTX=65536

# Disk KV checkpoint cache
P36_KV_DIR=/var/lib/preonstar/kv
P36_KV_SPACE_MB=8192

# Optional extra flags (e.g. --vision, --mtp-draft 5 --mtp-margin 1.0, --batched-session 4,
# --api-key-file /etc/preonstar.key, --metrics)
P36_EXTRA_ARGS=--kv-system-checkpoint
```

3. Enable and start the service:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now preonstar.service
sudo systemctl status preonstar.service
journalctl -u preonstar.service -f
```

## 2. Podman Quadlet (`systemd` Container)

1. Build or tag an image containing `/usr/local/bin/p36-server` and `/usr/local/lib/preonstar/vulkan/*.spv` as `localhost/preonstar:latest` (or edit `Image=` in `preonstar.container`).
2. Install the Quadlet unit:

```sh
# System-wide Quadlet:
sudo install -D -m 0644 tools/packaging/quadlet/preonstar.container \
  /etc/containers/systemd/preonstar.container
sudo systemctl daemon-reload
sudo systemctl start preonstar.service
```

For rootless Podman, copy `preonstar.container` to `~/.config/containers/systemd/preonstar.container`, update the `Volume=` paths to user-writable directories, remove `EnvironmentFile=-/etc/preonstar.env` (or point it to `~/.config/preonstar.env`), and use `systemctl --user daemon-reload && systemctl --user start preonstar.service`.

## 3. Docker Compose Example

If you prefer Docker Compose over Quadlet:

```yaml
services:
  preonstar:
    image: localhost/preonstar:latest
    restart: on-failure
    devices:
      - /dev/dri:/dev/dri
    group_add:
      - video
      - render
    ports:
      - "127.0.0.1:8000:8000"
    volumes:
      - /var/lib/preonstar/models:/models:ro
      - /var/lib/preonstar/kv:/var/lib/preonstar/kv
    command:
      - /usr/local/bin/p36-server
      - --vulkan
      - -m
      - /models/model.gguf
      - --host
      - 0.0.0.0
      - --port
      - "8000"
      - --ctx
      - "32768"
      - --kv-disk-dir
      - /var/lib/preonstar/kv
      - --kv-disk-space-mb
      - "8192"
      - --mem-guard-mib
      - "256"
      - --exit-on-device-loss
```

## Notes on BC-250 and Recovery Behavior

- **BC-250 SMU governor ordering**: Both units specify `After=cyan-skillfish-governor-smu.service` and `Wants=cyan-skillfish-governor-smu.service`. Using `Wants=` ensures `preonstar.service` waits for the governor on BC-250 boards (avoiding the ~20–28% slowdown when the governor is inactive) without failing on non-BC-250 hosts where that unit does not exist.
- **Vulkan device-lost recovery (`--exit-on-device-loss`)**: When an amdgpu ring timeout triggers `VK_ERROR_DEVICE_LOST`, `p36-server` latches the fault. With `--exit-on-device-loss`, it stops accepting new connections, skips shutdown KV saves that would touch the dead GPU, and exits with status `75` (`EX_TEMPFAIL`) so `Restart=on-failure` brings up a fresh process after `RestartSec=5s`.
- **Health probes**: `GET /health` and `GET /v1/health` return HTTP `200` (`{"status":"ok"}`) while healthy and HTTP `503` (`{"status":"error","error":"vulkan device lost"}`) once `VK_ERROR_DEVICE_LOST` has latched.
