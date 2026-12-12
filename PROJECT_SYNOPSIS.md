# Project Synopsis & Proposal: StyleSense AI

**Original Project Title:** AI Fashion Stylist & Dress Classifier  
**Current System Title:** StyleSense AI — Neural Dress Classifier, Real-Time Multi-Person Outfit Analyzer & Virtual Fashion Stylist  
**Domain:** Computer Vision, Deep Learning (Transfer Learning & Object Tracking), Generative AI, Full-Stack Web Engineering  
**Document Purpose:** Comprehensive project synopsis and architectural proposal capturing the original project concept, problem statement, core and extended objectives, dataset and training design, system evolution, and future roadmap.

---

## 1. Executive Summary & Original Project Idea

**StyleSense AI** began with a focused, practical question: *Can an accessible AI application look at an outfit photo, determine whether it matches a target social or professional dress code, and act as an interactive personal stylist?*

In its initial conception (established in the baseline repository commit `491f28f` and documented in `backend_detailed_doc.txt`), the project combined two complementary branches of AI:

1. **Discriminative Computer Vision (Custom Outfit Classification):** A PyTorch deep-learning classifier built around a pretrained **EfficientNet-B0** backbone and fine-tuned via a two-stage transfer learning pipeline on curated fashion imagery across three foundational attire categories—**Formal**, **Casual**, and **Traditional**.
2. **Generative AI Styling Intelligence (Conversational Stylist):** Integration with **Google Gemini (`gemini-2.5-flash`)** to transform raw classification outputs into encouraging, context-aware styling advice and to power a structured chatbot capable of generating end-to-end outfit recommendations covering garments, footwear, grooming, and accessories.

Around this AI core, the project originally proposed a dark-mode luxury editorial web interface (**StyleSense**) built with **Flask** and **HTML5/CSS3/Vanilla JS**, offering:
- Category-targeted dress-code verification pages (`/upload/Formal`, `/upload/Casual`, `/upload/Traditional`) displaying an **ACCEPTED / REJECTED** verdict with per-class probability score bars.
- An AI Stylist Chat interface (`/chatbot`) returning structured 3-option outfit cards.
- Command-line utilities (`main.py`, `SingleImageInference.py`) and web-crawling scripts (`download_images.py`, `a/main.py`) for dataset creation, training, confusion-matrix evaluation, and single-image prediction.

Over subsequent development cycles, this original single-image prototype evolved into a real-time, multi-person, hardware-aware computer vision platform—adding lightweight **ONNX Runtime** inference (`dress_classifier.onnx`), **USB/Wi-Fi smartphone camera streaming** (`DroidCam`, `IP Webcam`, `WebRTC`), **multi-person detection & persistent live tracking** (`YOLOv8n` + IoU/EMA `PersonTracker`), **intent-aware multi-turn chat**, and automated `unittest` test suites.

---

## 2. Problem Statement & Motivation

### 2.1 Everyday Dress-Code Uncertainty & Occasion Styling
Choosing appropriate attire for professional interviews, corporate environments, cultural ceremonies, or casual gatherings frequently involves guesswork. Existing consumer solutions are fragmented:
- **E-commerce taggers** focus on product SKU metadata (e.g., color, fabric, sleeve length) rather than holistic social dress-code appropriateness (*Formal* vs. *Casual* vs. *Traditional*).
- **Generic AI chatbots** lack grounded visual perception of what a user is currently wearing unless paired with a specialized vision pipeline, and often return unstructured walls of text instead of scannable, complete look breakdowns.

### 2.2 Technical Challenges Addressed
1. **Small-Dataset Generalization:** Curating millions of labeled fashion images is impractical for an independent/academic engineering project. The system needed a transfer-learning and data-augmentation strategy capable of high accuracy on ~1,300 training images without severe overfitting or class-imbalance bias.
2. **Multi-Person Real-World Scenes:** Real photographs and live camera feeds frequently contain multiple individuals wearing different styles simultaneously. Evaluating an entire frame with a single global label fails when two people wear contrasting outfits (e.g., *Formal* beside *Casual*).
3. **Real-Time Latency vs. Deployment Portability:** Running heavy PyTorch models in serverless environments or at interactive camera framerates introduces memory, package-size, and latency bottlenecks.
4. **Hardware Camera Fragmentation:** Connecting external USB or smartphone cameras (e.g., DroidCam, IP Webcam over ADB) reliably alongside built-in laptop webcams requires strict device selection, diagnostics, and graceful reconnection.

---

## 3. Project Objectives

### 3.1 Original Core Objectives (Phase 1 Proposal)

| ID | Objective | Original Design Realization |
|---|---|---|
| **O1** | **Curate a Multi-Category Fashion Dataset** | Acquire and organize labeled attire images into `train/` and `val/` splits (`Formal`, `Casual`, `Traditional`) using automated Bing (`download_images.py`) and Pinterest (`a/main.py`) scraping workflows. |
| **O2** | **Train a High-Accuracy Outfit Classifier with Limited Data** | Implement `EfficientNet-B0` transfer learning (`initialisation.py`) with heavy geometric/photometric augmentations (`Transforms.py`) and a two-stage training protocol (`two_stage_training.py`) using class-balanced sampling, label smoothing, cosine annealing, and early stopping. |
| **O3** | **Provide Occasion Dress-Code Verification via Web UI** | Build a Flask web portal (`app.py`, `templates/home.html`, `templates/upload.html`) where users select a target dress code, upload an outfit photo, view probability breakdowns, and receive a clear **ACCEPTED / REJECTED** verdict. |
| **O4** | **Deliver Personalized Generative AI Styling Advice** | Connect Google Gemini (`gemini-2.5-flash`) to generate encouraging outfit feedback on uploaded photos and provide an interactive stylist chatbot (`/chatbot`) emitting structured looks (`outfit`, `footwear`, `grooming`, `accessories`). |
| **O5** | **Offer Reproducible CLI Workflows** | Expose `main.py` (`train`, `eval`, `predict`) and `SingleImageInference.py` for offline model training, validation confusion-matrix reporting, and single-image CLI testing. |

### 3.2 Extended System Objectives (Phases 2–4 Evolution)

| ID | Objective | Implemented Enhancement |
|---|---|---|
| **O6** | **Enable Portable, Fast CPU/Serverless Inference** | Export the trained checkpoint to ONNX (`dress_classifier.onnx`) with pure NumPy/PIL preprocessing (`preprocess_image_numpy`) while retaining PyTorch fallback (`app.py`). |
| **O7** | **Support Live Webcam & Smartphone Camera Streams** | Implement `CameraManager` (`camera_manager.py`) for DirectShow/HTTP/RTSP/mock capture with bounded reconnection, a desktop OpenCV HUD (`live_camera.py`), and a WebRTC Live Camera Modal (`home.html`) with DroidCam auto-prioritization, hardware diagnostics HUD, and TensorFlow.js `COCO-SSD` auto-capture. |
| **O8** | **Perform Multi-Person Localization, Tracking & Per-Person Classification** | Build `person_detector.py` using a `YOLOv8n` → `SSDLite320 MobileNetV3` → `OpenCV HOG` fallback cascade, NMS, 4% box padding, category color-coding, `<45%` low-match flagging, zero-person fallback, and stateful IoU + EMA `PersonTracker` controlled by two independent live toggles (**Person Detection** and **Attire Matching Level**). |
| **O9** | **Upgrade Chatbot Intent Routing & Verification Coverage** | Refactor Gemini access into `gemini_helper.py` (`google-genai` SDK) with 8-turn context history, 4-way intent routing (greetings, fashion Q&A, follow-ups, 3-look cards), quota-resilient fallbacks, and automated `unittest` suites (`test_*.py`). |

---

## 4. Project Scope & Evolution

### 4.1 What Is In Scope
- **Three Active Classification Categories:**
  - **Formal** (`👔`, `#2b7fff` Blue) — Suits, blazers, dress shirts, trousers, formal office/evening attire.
  - **Casual** (`👕`, `#2ecc71` Green) — Everyday t-shirts, jeans, hoodies, relaxed streetwear.
  - **Traditional** (`🥻`, `#ff8c00` Orange) — Cultural ethnic wear including sarees, kurtas, salwar kameez, sherwanis, lehenga choli, and dhoti angavastram.
- **Multi-Modal Input Channels:** Drag-and-drop image upload (`.jpg`, `.jpeg`, `.png`, `.webp`), browser WebRTC camera streams (webcam / DroidCam virtual camera), server-side DirectShow / MJPEG / RTSP / synthetic mock feeds, OpenCV desktop CLI, and natural-language stylist chat.
- **Multi-Person Scene Analysis:** Independent detection, cropping, classification, bounding-box annotation, summary comparison table, per-person breakdown cards, and group-aware Gemini styling advice.

### 4.2 Historical Scope Notes & Architectural Boundaries
- **Exploratory `Sportswear` Class:** `download_images.py` includes Bing search queries for a fourth class (`Sportswear`), and `dataset.py`'s docstring references it, but the active model configuration (`initialisation.py`, `dataset.py`, `app.py`, `person_detector.py`) intentionally scopes classification to the **3 core classes** (`['Formal', 'Casual', 'Traditional']`).
- **Raw Scrape Archive (`a/`):** Directory `a/` preserves early Selenium Pinterest scraping scripts (`a/main.py`, `a/main1.py`) and `1,262` unsplit raw images (`casual`: 435, `formal`: 364, `tredtional`: 463), separate from the curated train/val split in `dataset/`.
- **Stateless Persistence:** Predictions, camera frames, and chat histories operate transiently in memory/client state; no relational database, user authentication, or cloud image storage is included.
- **Serverless vs. Full Local Runtime:** `vercel.json` is configured for lightweight ONNX serverless deployment of `app.py`, whereas the active `requirements.txt` includes full local vision dependencies (`torch`, `torchvision`, `ultralytics`, `opencv-python`, `lap>=0.5.12`) exceeding standard serverless bundle limits unless trimmed to ONNX-only packages.

---

## 5. Proposed & Implemented System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Data & Training Pipeline"]
        Scraper["Data Acquisition\n(download_images.py / a/main.py)"] --> Dataset["Curated Dataset\ndataset/train (1,316) & val (334)"]
        Dataset --> Aug["Data Augmentation & Sampler\n(Transforms.py + WeightedRandomSampler)"]
        Aug --> Train["Two-Stage EfficientNet-B0 Training\n(two_stage_training.py)"]
        Train --> Weights["Model Artifacts\ndress_classifier.pth -> dress_classifier.onnx"]
    end

    subgraph Runtime["Real-Time Inference & Web Platform"]
        Inputs["Inputs: Image Upload (/upload/<cat>)\nWebRTC Camera / Mobile USB / OpenCV CLI"] --> Server["Flask Backend (app.py) / CLI (live_camera.py)"]
        Server --> Detector["person_detector.py\nYOLOv8n -> SSDLite320 -> OpenCV HOG\n+ NMS & PersonTracker (IoU + EMA)"]
        Detector -->|Padded Person Crops| Classifier["Dual Classifier Engine\nONNX Runtime (Primary) / PyTorch (Fallback)"]
        Weights -.-> Classifier
        Classifier -->|Classes, Confidence, Boxes| Annotator["Visual Annotator & UI\nColor-Coded Boxes + Verdict + Cards"]
        Classifier -->|Detected Outfits| Gemini["gemini_helper.py\n(google-genai / gemini-2.5-flash)"]
        ChatIn["User Query (/chatbot)"] --> Gemini
        Gemini -->|Advice / 4-Intent JSON| ClientUI["Editorial Dark-Mode UI\n(home.html, upload.html, chatbot.html)"]
        Annotator --> ClientUI
    end
```

### 5.1 Deep Learning Classification Pipeline
- **Backbone Selection (`initialisation.py`):** Pretrained `efficientnet_b0` (`IMAGENET1K_V1` weights). EfficientNet-B0 was chosen over MobileNetV3 for stronger accuracy-per-parameter scaling on small datasets and clean head replacement (`classifier[1]: Linear(1280 → 3)`).
- **Augmentation Strategy (`Transforms.py`):** Training uses `Resize(256×256)`, `RandomCrop(224)`, `RandomHorizontalFlip(0.5)`, `ColorJitter(0.3, 0.3, 0.3, 0.1)`, `RandomRotation(20°)`, `RandomGrayscale(0.05)`, `RandomPerspective(0.2, p=0.3)`, ImageNet normalization, and `RandomErasing(p=0.2)`. Validation and inference apply deterministic `Resize(224×224)` and ImageNet normalization.
- **Two-Stage Training (`two_stage_training.py`):**
  - **Stage 1 (5 epochs):** Backbone frozen (`freeze_backbone=True`); trains only the `1280 → 3` classification head with `Adam(lr=1e-3)`.
  - **Stage 2 (up to 25 epochs):** Full network unfrozen; fine-tuned with `Adam(lr=5e-5)`, `CosineAnnealingLR(T_max=25)`, `CrossEntropyLoss(label_smoothing=0.1)`, `WeightedRandomSampler`, `BATCH_SIZE=16`, and early stopping (`PATIENCE=7`).
- **Dual Runtime Execution (`app.py`):** Prioritizes **ONNX Runtime** (`dress_classifier.onnx` via `preprocess_image_numpy`) for minimal overhead and falls back cleanly to **PyTorch** (`dress_classifier.pth`) when ONNX is unavailable.

### 5.2 Multi-Person Detection & Real-Time Tracking (`person_detector.py`)
- **Detection Cascade:** Loads **YOLOv8 Nano** (`yolov8n.pt`, COCO class `0` person, `min_conf=0.35`) as primary detector, with automatic fallbacks to **Torchvision `ssdlite320_mobilenet_v3_large`** (COCO label `1`) and **OpenCV HOG** (`getDefaultPeopleDetector()`).
- **Filtering & Cropping:** Discards tiny slivers (`< 20px` width or `< 40px` height), applies Non-Maximum Suppression (`iou_thresh=0.45`), sorts detections left-to-right, and applies `4%` adaptive bounding-box padding (`expand_box_with_padding`) before classification so collars, hemlines, and footwear cues remain intact.
- **Edge-Case Handling:**
  - *Zero-Person Fallback:* When no person box is detected (e.g., flat-lay clothing photo or mannequin close-up), evaluates the full frame as `Person 1`.
  - *Low-Confidence Flagging:* Predictions below `45.0%` confidence are flagged with `is_low_match` and a `[Low Match]` visual warning.
- **Stateful Live Tracker (`PersonTracker`):** Matches tracks across frames via greedy IoU matching (`iou_threshold=0.3`), smooths bounding-box jitter using an Exponential Moving Average (`ema_alpha=0.70`), cleans up exited subjects after `max_disappeared=10` frames, and caches per-ID attire predictions for `1.0 s` to preserve smooth live framerates.

### 5.3 Live Camera Architecture & Dual Toggle Design
- **Two Independent Live Controls (Both Default OFF):**
  1. **Person Detection (`OFF/ON`):** Streams neutral gold (`#c9a96e`) bounding boxes labeled `Person {id}` without attire inference.
  2. **Attire Matching Level (`OFF/ON`):** Upgrades overlays to category-colored boxes (`Formal=#2b7fff`, `Casual=#2ecc71`, `Traditional=#ff8c00`) with `Person {id}: {Category} ({Confidence}%)`. Turning Attire Matching ON auto-enables Person Detection; turning Person Detection OFF disables both; turning Attire Matching OFF retains Person Detection.
- **Multi-Source Camera Ingestion (`camera_manager.py` & `home.html`):**
  - Browser WebRTC modal enumerates video inputs, auto-prioritizes **DroidCam Virtual Camera**, enforces `{ deviceId: { exact } }` constraints (never silently substituting a laptop camera), displays a live **Hardware & Stream Diagnostics HUD**, and supports client-side **TensorFlow.js `COCO-SSD`** auto-capture (`score > 0.45`).
  - Backend `CameraManager` supports DirectShow indices (`0–3`), local DroidCam/IP Webcam ADB streams (`127.0.0.1:4747`, `127.0.0.1:8080`), RTSP URLs, and a synthetic `mock` camera source, with thread-safe capture (`1280×720 @ 30fps`) and bounded reconnection (`15` attempts × `2.0s` = `30s`).

### 5.4 Generative AI Virtual Stylist (`gemini_helper.py`)
- Uses the official **`google-genai`** SDK (`genai.Client`) targeting **`gemini-2.5-flash`**, resolving API keys safely in priority order (`api_key.txt` → `GEMINI_API_KEY` → `GOOGLE_API_KEY`) while stripping accidental quotes/whitespace.
- **Contextual Outfit Feedback:** Generates concise 2-sentence fashion feedback tailored for either an individual wearer or a multi-person group detected in-frame.
- **4-Way Intent-Aware Chatbot (`/chat_api`):** Retains the last `8` conversation turns (`history[-8:]`) and routes responses cleanly across:
  1. *Greetings & Casual Chat* → Warm conversational text (`type: "text"`), with offline fallback replies for greetings during API rate limits (`HTTP 429`).
  2. *General Fashion Questions* → Concise direct styling guidance (`type: "text"`).
  3. *Outfit Follow-Ups* → Specific adjustments referencing prior options without regenerating 3 new cards (`type: "text"`).
  4. *Outfit Recommendation Requests* → Structured JSON array of **3 complete looks** (`type: "suggestions"`), each detailing `outfit`, `footwear`, `grooming`, and `accessories`.

---

## 6. Dataset Specification & Observed Model Performance

### 6.1 Dataset Composition

| Split | Formal | Casual | Traditional | Total |
|---|---:|---:|---:|---:|
| **`dataset/train/`** | 402 | 441 | 473 | **1,316** |
| **`dataset/val/`** | 97 | 108 | 129 | **334** |
| **Total Curated Dataset** | **499** | **549** | **602** | **1,650** |
| *Archived Raw Scrapes (`a/dataset/`)* | *364* | *435* | *463* | *1,262* |

### 6.2 Verified Validation Metrics (`dress_classifier.pth` & `dress_classifier.onnx`)
Inspecting the saved PyTorch checkpoint (`dress_classifier.pth`) confirms the best model was saved at **Stage 2, Epoch 12** with a validation accuracy of **`86.53%`** (`0.865269`). Evaluating the exported **`dress_classifier.onnx`** model across all `334` images in `dataset/val/` yields the exact matching confusion matrix:

| True \ Predicted | Formal | Casual | Traditional | Class Total | Per-Class Accuracy |
|---|---:|---:|---:|---:|---:|
| **Formal** | **76** | 17 | 4 | 97 | **78.35%** |
| **Casual** | 11 | **94** | 3 | 108 | **87.04%** |
| **Traditional** | 3 | 7 | **119** | 129 | **92.25%** |
| **Overall** | — | — | — | **334** | **289 / 334 (86.53%)** |

**Key Diagnostic Insight:** `Traditional` outfits achieve the highest separability (**92.25%**) due to distinctive silhouettes, drapes, and textures. The dominant error mode is **Formal ↔ Casual** boundary ambiguity (`17` Formal misclassified as Casual and `11` Casual misclassified as Formal), reflecting visually overlapping smart-casual styles such as unstructured blazers, collared shirts, and chinos.

---

## 7. Functional Interfaces & Security Safeguards

### 7.1 Web Routes & REST API Endpoints (`app.py`)

| Route / Endpoint | Method | Function |
|---|---|---|
| `/` | `GET` | Main StyleSense landing page & WebRTC Live Camera Modal (`home.html`). |
| `/upload/<category>` | `GET` | Category-targeted upload & ACCEPTED/REJECTED evaluator (`upload.html`). |
| `/chatbot` | `GET` | AI Fashion Stylist chat interface (`chatbot.html`). |
| `/health` | `GET` | Returns system health, active PyTorch/CPU device, camera status, and Gemini key availability. |
| `/predict` | `POST` | Multipart image upload → multi-person detection, per-person crops & classification, Base64 annotated JPEG, and Gemini styling advice. |
| `/chat_api` | `POST` | Intent-routed styling chat endpoint accepting `{message, history?}`. |
| `/api/camera/devices` | `GET` | Scans DirectShow camera indices (`0–3`), local DroidCam/IP Webcam ports (`4747`, `8080`), and `mock` source. |
| `/api/camera/status` | `GET` | Returns live `CameraManager` status, FPS, frame count, resolution, and reconnection attempts. |
| `/api/camera/select` | `POST` | Switches active camera source (protected by localhost-only guard & source allowlist validation). |
| `/video_feed` | `GET` | Streams `multipart/x-mixed-replace` MJPEG frames from `CameraManager`. |
| `/api/camera/capture_and_predict` | `POST` | Captures current `CameraManager` frame and executes full multi-person pipeline + Gemini advice. |
| `/api/camera/detect_live` | `POST` | Low-latency live tracking endpoint accepting Base64/multipart/camera frames and `classify_attire` flag. |

### 7.2 CLI Utilities & Non-Functional Safeguards
- **CLI Entry Points:** `python main.py [train | eval | predict <img>]`, `python SingleImageInference.py [<img>]`, and `python live_camera.py [--source ... --detect-person --match-attire --headless-frames N]` with keyboard hotkeys `[D]`, `[A]`, `[S]`, `[C]`, `[SPACE]`, `[Q]/[ESC]`.
- **Security & Reliability Controls:**
  - `/api/camera/select` restricts access to `127.0.0.1`, `localhost`, `::1`, or `testclient` (`HTTP 403` otherwise) and validates source values (`0–10`, `'mock'`, or `http`/`https`/`rtsp` URLs) to mitigate SSRF.
  - Camera hardware cleanup is bound via `atexit` and stream track teardown on modal close.
  - Image uploads validate formats via `PIL.UnidentifiedImageError`, returning structured `HTTP 400` JSON errors.

---

## 8. Technology Stack

| Layer | Technologies & Libraries |
|---|---|
| **Backend & Web Framework** | Python `3.10+` (verified on `3.12.6`), Flask |
| **Deep Learning Classification** | PyTorch, Torchvision (`EfficientNet-B0`), ONNX Runtime, NumPy, Pillow |
| **Multi-Person Detection & Tracking** | Ultralytics `YOLOv8n` (`yolov8n.pt`), `lap>=0.5.12`, OpenCV (`cv2`), custom IoU + EMA `PersonTracker` |
| **Generative AI** | Google Gen AI SDK (`google-genai`), `gemini-2.5-flash` |
| **Frontend UI** | HTML5, Jinja2, Vanilla ES6+ JavaScript, Custom Dark-Mode CSS (glassmorphism, 3D card tilt, Cormorant Garamond & DM Mono) |
| **Browser Computer Vision** | WebRTC `navigator.mediaDevices.getUserMedia`, HTML5 `<canvas>`, TensorFlow.js (`@tensorflow/tfjs` + `@tensorflow-models/coco-ssd`) |
| **Hardware Capture & Scraping** | OpenCV DirectShow (`CAP_DSHOW`), MJPEG/RTSP streaming, `icrawler` (`BingImageCrawler`), `selenium` + `webdriver-manager` (archive) |

---

## 9. Development Timeline & Milestones (Observed Git History)

| Date | Commit(s) | Milestone |
|---|---|---|
| **2026-05-20** | `491f28f` | **Original MVP Launch:** Two-stage EfficientNet-B0 training pipeline, dataset loaders, CLI tools, Flask server, 3-category verification UI (`upload.html`), and initial Gemini stylist chatbot (`chatbot.html`). |
| **2026-05-20** | `a02bcac` – `59e6a49` | **Portable ONNX & Deployment Readiness:** Added `dress_classifier.onnx` (`16.6 MB`), NumPy preprocessing for ONNX Runtime, Vercel config (`vercel.json`), and documentation updates. |
| **2026-09-27** | `6ac92a1` | **Real-Time Mobile & Webcam Vision:** Added `camera_manager.py`, `live_camera.py`, `USB_MOBILE_CAMERA_SETUP.md`, WebRTC modal with DroidCam priority/diagnostics, and TF.js COCO-SSD auto-scan. |
| **2026-11-25** | `560d0b9` | **Multi-Person Tracking & Intent-Aware GenAI:** Added `person_detector.py` (YOLOv8n/SSDLite/HOG + IoU/EMA `PersonTracker`), live independent detection/attire toggles, centralized `gemini_helper.py` (`google-genai`, 4-way intent routing), and three `unittest` suites. |

---

## 10. Verification & Testing Coverage

The repository defines three `unittest` suites alongside headless CLI verification:
- **`test_camera_pipeline.py` (19 test methods):** Covers `CameraManager` mock frame generation, status reporting, source switching, inference on camera frames, device scanning, category color hex constants (`#2b7fff`, `#2ecc71`, `#ff8c00`), zero-person fallback, dataset image multi-person inference, Gemini key loading/chat format, and Flask API endpoints including the localhost security guard.
- **`test_live_camera_toggles.py` (9 test methods):** Verifies default tracker state, neutral vs. category-colored rendering across toggle states, IoU ID persistence, EMA coordinate smoothing, multi-person entry/exit, 1-second classification caching, and `/api/camera/detect_live`.
- **`test_chatbot_intent_suite.py` (7 test methods):** Uses mocked `gemini_helper.get_gemini_client` responses to validate intent routing across greetings, casual chat, general fashion Q&A, explicit 3-outfit requests, multi-turn follow-ups, and missing-message `HTTP 400` handling.
- **Headless / Synthetic Verification:** `python live_camera.py --source mock --headless-frames 5 --detect-person --match-attire` enables CI/offline execution without physical cameras or a display server.

---

## 11. Identified Limitations & Future Proposal Roadmap

Based on empirical codebase analysis and validation evaluation, the following enhancements are proposed for future iterations:

1. **Fine-Grained Outfit Taxonomy & `Sportswear` Activation:**
   - Retrain the classifier head (`NUM_CLASSES = 4`) to activate the `Sportswear` category already scaffolded in `download_images.py` and consider introducing a **Smart Casual** class or multi-label attributes (e.g., *blazer*, *denim*, *ethnic*) to resolve the `17` Formal → Casual and `11` Casual → Formal validation confusions.
2. **Garment-Focused Region Extraction:**
   - Currently, `person_detector.py` feeds the full-body person crop (with 4% padding) to EfficientNet-B0, which includes background surroundings, faces, and floors. Integrating pose-guided torso/lower-body cropping or human-parsing segmentation could improve attire signal-to-noise ratio.
3. **Serverless vs. Full-Edge Deployment Separation:**
   - Split `requirements.txt` into a lightweight `requirements-vercel.txt` (`flask`, `pillow`, `google-genai`, `numpy`, `onnxruntime`) with guarded optional imports for `cv2`/`ultralytics` so Vercel deployment succeeds cleanly without exceeding serverless bundle limits, while keeping full GPU/YOLO support for Docker/VM deployments.
4. **Multimodal Gemini Vision & Personalized Wardrobe Profiles:**
   - Pass cropped garment descriptions, dominant color palettes, and weather/occasion metadata to `gemini-2.5-flash` (or multimodal vision input) for hyper-specific pairing advice, backed by optional user wardrobe persistence.
5. **ONNX Export Automation Script:**
   - Add an explicit `export_onnx.py` step into `main.py` so retraining `dress_classifier.pth` automatically regenerates `dress_classifier.onnx` with parity validation checks.
