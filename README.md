# Face Swapper Android

Android face-swap, portrait animation, live camera, and local HTTP API application built with Kotlin, Jetpack Compose (Material 3), CameraX, Android `MediaCodec`, ONNX Runtime, and Google ML Kit.

This project was built and updated using **Google AI Studio**.

## Key Features

- **Photo & Video Face Swap**: Zoomable source and target previews (pinch, double-tap, and on-screen zoom controls), aspect-preserving high-resolution thumbnails, multi-source face selection, Saved Faces library, per-person face assignment, trim range, output FPS and resolution scaling, mask blur/padding, face blending, face editor sliders, and batch video queue with foreground progress notifications.
- **Portrait Animation & Lip Sync**: Animate still portraits from a driver video and/or drive mouth modulation from imported or microphone-recorded audio clips with trim controls.
- **Live Camera**: Real-time CameraX front/back camera face swapping with zoomable source preview, mirror toggle, per-person tap assignment, fullscreen mode, and H.264/AAC MP4 recording to `Movies/Face Swapper Android`.
- **Play-with-Live-Swap Player**: Real-time video preview playback synchronized with the clip audio clock.
- **Remote HTTP API**: Optional on-device HTTP server and browser Web UI over USB or LAN.
- **ONNX-Only Model Management**:
  - **Settings > Models** supports `.onnx` model files only (HyperSwap, ArcFace, CodeFormer, GFPGAN, GPEN, BiSeNet, InSwapper). Non-`.onnx` files are rejected.
  - Upload `.onnx` files individually or in bulk via the Android Storage Access Framework (`OpenDocument` / `OpenMultipleDocuments`) — no broad storage permissions required.
  - **Non-blocking operation**: If no external `.onnx` files are installed, Swap, Live Camera, Portrait Video, Batch Queue, Live Player, and the Remote API continue running offline using the built-in ML Kit 3D face mesh and segmentation pipeline.

## Building

Open the root project in Android Studio or build with Gradle (`compileSdk = 35`, `minSdk = 31`, `targetSdk = 35`, Kotlin & Jetpack Compose).
