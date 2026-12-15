# Docker (optional)

**Docker is not required.** The normal installation in the main README works
without it. Use this only if you prefer an isolated environment.

## CPU

```bash
# From the repository root. Point IMAGES_DIR at your photo folder.
IMAGES_DIR=/home/you/photos docker compose up --build
```

Then open <http://127.0.0.1:8000>.

Inside the application, import images from `/images` — that is where your host
folder is mounted (read-only).

### What is mounted

| Host | Container | Mode |
|---|---|---|
| `./data` | `/app/data` | read-write — database, datasets, models |
| `$IMAGES_DIR` | `/images` | **read-only** — your private photographs |

Your images are mounted read-only, so the container cannot modify or delete
them. `ALLOWED_IMPORT_ROOTS=/images` additionally prevents the application from
reading anywhere else in the container.

### Privacy note

The container publishes its port on `127.0.0.1` only and makes no outbound
connections, except the one-time pretrained-weights download on the first
training run. To avoid even that, pre-download the weights into `./data/weights`
before starting (see `docs/PRIVACY.md`).

---

## GPU

GPU support needs three changes.

### 1. Install the NVIDIA Container Toolkit on the host

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

### 2. Use a CUDA base image

In `docker/Dockerfile`, replace the runtime stage base and the PyTorch install:

```dockerfile
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3-pip libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# CUDA build instead of the CPU one:
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cu124
```

### 3. Uncomment the `deploy.resources` block

It is already present, commented, at the bottom of `docker-compose.yml`.

### Verify

```bash
docker compose exec app python -c "import torch; print(torch.cuda.is_available())"
curl -s http://127.0.0.1:8000/api/system/devices
```

The application detects the GPU automatically and falls back to CPU if it is
unavailable, so a misconfiguration degrades rather than crashes.

---

## Troubleshooting

**Permission denied on `./data`** — the container runs as UID 1000:

```bash
sudo chown -R 1000:1000 ./data
```

**Import cannot find my folder** — use the *container* path (`/images/...`), not
the host path. Check the mount with `docker compose exec app ls /images`.

**Training is killed** — the container ran out of memory. Raise Docker's memory
limit, or lower the batch size and image size.
