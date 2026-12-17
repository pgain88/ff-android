# ff-android

Android face-swap, portrait animation, live camera, and local HTTP API application built with Kotlin, Jetpack Compose (Material 3), CameraX, Android `MediaCodec`, and Google ML Kit (`com.google.mlkit:face-detection`).

## Key Features

- **Photo & Video Face Swap**: Multi-source face selection, Saved Faces library, per-person face assignment, trim range, output FPS and resolution scaling, mask blur/padding, face blending, face editor sliders, and batch video queue with foreground progress notifications.
- **Portrait Animation & Lip Sync**: Animate still portraits from a driver video and/or drive mouth modulation from imported or microphone-recorded audio clips with trim controls.
- **Live Camera**: Real-time CameraX front/back camera face swapping with mirror toggle, per-person tap assignment, fullscreen mode, and H.264/AAC MP4 recording to `Movies/ff-android`.
- **Play-with-Live-Swap Player**: Real-time video preview playback synchronized with the clip audio clock.
- **Remote HTTP API**: Optional on-device HTTP server and browser Web UI over USB or LAN.
- **Self-Fetch Guidance & Direct `.bin` / `.ncnn.*` Uploads**:
  - **Settings > Models** lets you select your hardware tier (`v81s97`, `v81`, `v79`, `v73`, `v68`, or `ncnn`) to inspect the exact filenames to fetch yourself and see whether each slot is on disk.
  - Upload files individually to a specific slot or in bulk via the Android Storage Access Framework (`OpenDocument` / `OpenMultipleDocuments`) — no broad storage permissions required.
  - **Zero hash or byte-size verification**: Any readable non-empty file is accepted as-is.
  - **Non-blocking operation**: If any or all external `.bin` files are missing, Swap, Live Camera, Portrait Video, Batch Queue, Live Player, and the Remote API continue running seamlessly using the built-in on-device ML Kit pipeline.

## Building

Open the root project in Android Studio or build with Gradle (`compileSdk = 35`, `minSdk = 31`, `targetSdk = 35`, Kotlin & Jetpack Compose).
