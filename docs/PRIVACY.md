# Privacy architecture

This project exists because the images involved are private. This document
states exactly what the application does with them, and how you can verify it
yourself rather than taking it on trust.

---

## 1. The guarantees

- **Images remain on the local filesystem.** They are read from wherever you
  put them and are never copied into the application, except when *you* ask for
  a dataset to be generated — which writes into `data/` on the same machine.
- **The application does not send images to external APIs.**
- **The application does not upload images to Roboflow**, or to any other
  annotation or dataset service.
- **Annotations are stored locally**, in a SQLite file and in YOLO `.txt` files
  on your disk.
- **Training runs locally**, on your CPU or your GPU.
- **Inference runs locally.**
- **Models are stored locally**, under `data/models/`.
- **There is no analytics, telemetry, tracking, crash reporting, or external
  logging** of any kind.

---

## 2. The one network access, and how to avoid it

The **only** time this application needs the internet after installation is the
**first training run**, when Ultralytics downloads the pretrained checkpoint
(e.g. `yolo11n.pt`, about 5 MB) from its release server.

This download contains **no data from you** — it is an outbound fetch of a
public file, identical for every user.

After that file is cached in `data/weights/`, **the application works fully
offline.** You can verify this by disconnecting the network and training again.

Smart Select's segmentation checkpoint is fetched the same way the first time
the tool is used. Pre-download it with `make smart-select-model`, and set
`SMART_SELECT_ALLOW_DOWNLOAD=false` to rule out any later attempt.

### Pre-downloading for a fully air-gapped machine

```bash
# On a machine with internet:
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
find . ~/.cache -name 'yolo11n.pt' 2>/dev/null

# Copy that file to the offline machine:
cp yolo11n.pt /path/to/project/data/weights/
```

Ultralytics' own sync/analytics setting is explicitly disabled by the training
worker (`settings.update({"sync": False})` plus the `YOLO_OFFLINE` and
`ULTRALYTICS_OFFLINE` environment variables).

---

## 3. Where your data lives

| Data | Location | Notes |
|---|---|---|
| Your source images | **Wherever you put them** | Read in place, never moved or copied for annotation |
| Image metadata | `data/app.db` (SQLite) | Paths, dimensions, hash — **no pixel data** |
| Annotations | `data/app.db` | Box coordinates only |
| Generated datasets | `data/datasets/<project>/<version>/` | Copies of images + YOLO labels, for training |
| Trained models | `data/models/<project>/<run_id>/` | `best.pt`, `last.pt`, metrics, logs |
| Predictions | `data/predictions/<project>/<run_id>/` | Annotated images + `results.json` |
| Logs | `data/logs/` | Application, training and CLI logs |
| Thumbnails | `data/projects/<project>/thumbnails/` | Cached, regenerable |

Everything is under one directory, `DATA_ROOT`. To remove all application data,
delete that directory — your original images are untouched.

**Deleting a project never deletes your source image files.** Even
`DELETE /api/projects/{id}?delete_files=true` only removes the application's own
generated artefacts.

---

## 4. Network behaviour by component

| Component | Binds to | Talks to |
|---|---|---|
| FastAPI backend | `127.0.0.1:8000` | Nothing outbound |
| Vite dev server | `127.0.0.1:5173` | Proxies `/api` to the local backend |
| Training worker | — | Ultralytics release server, **first run only**, for weights |
| Smart Select (API process) | — | Ultralytics release server, **first use only**, for the segmentation checkpoint (never with `SMART_SELECT_ALLOW_DOWNLOAD=false`). Images are read from local disk and never sent anywhere |
| Browser frontend | — | Only your local backend (same origin) |

CORS is restricted to localhost origins. The server binds to the loopback
interface, so it is not reachable from your network unless you deliberately
change `HOST`.

---

## 5. How to verify it yourself

### a) Run the automated privacy guard

The test suite contains a check that fails if any banned service hostname
appears in the backend source:

```bash
cd backend && python -m pytest tests/test_security.py -v
```

### b) Grep the source yourself

```bash
grep -rniE 'roboflow|amazonaws|cloudinary|firebase|googleapis|openai|azure' \
  backend/app frontend/src
```

The only matches are in comments and documentation stating these are *not* used.

### c) Check what the frontend fetches

The frontend builds exactly one base URL (`/api`, in
`frontend/src/services/api.ts`). `index.html` loads no external fonts, scripts
or CDNs — the UI uses system fonts so it renders identically offline.

### d) Watch the network live

```bash
sudo tcpdump -i any -n 'not host 127.0.0.1 and not port 22'
```

Then annotate, generate a dataset, and run inference. You should see no traffic.
(Training's first run will fetch the weights file; subsequent runs will not.)

### e) Ask the application

```bash
curl -s http://127.0.0.1:8000/api/system/info | python -m json.tool
```

```json
"privacy": {
  "external_services": [],
  "telemetry": false,
  "images_leave_machine": false
}
```

### f) Pull the plug

Disconnect from the network entirely and use the whole workflow — import,
annotate, generate, train (after the first weights download), evaluate, predict.
Everything works.

---

## 6. Hardening beyond the defaults

The defaults suit a single-user personal machine. To tighten further:

- **Restrict which folders can be read.** Set `ALLOWED_IMPORT_ROOTS` in `.env`:
  ```
  ALLOWED_IMPORT_ROOTS=/home/you/private_photos,/mnt/dataset
  ```
  Any attempt to import from elsewhere is rejected with HTTP 403.

- **Block the app at the firewall**, to be certain about the weights download:
  ```bash
  sudo ufw deny out from any to any app "python3"
  ```
  Pre-download the weights first (section 2).

- **Encrypt the data directory**, e.g. on a LUKS volume or in a gocryptfs mount,
  and point `DATA_ROOT` at it.

- **Keep the defaults**: do not change `HOST` away from `127.0.0.1` unless you
  understand that it exposes the annotation UI — and your images — to your
  local network.

---

## 7. What is logged

Logs contain filenames, image dimensions, counts and error messages. They do
**not** contain image contents, and no log handler transmits anything off the
machine. Logs are plain files under `data/logs/` that you can read or delete at
any time.

If even filenames are sensitive in your context, set `LOG_LEVEL=WARNING` in
`.env` to reduce what is recorded.
