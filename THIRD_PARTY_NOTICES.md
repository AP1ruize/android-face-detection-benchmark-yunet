# Third-party notices

Original project code is distributed under Apache-2.0. Third-party models and dependencies retain their own terms.

## YuNet

The pretrained 2023mar detector is from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), based on [libfacedetection.train](https://github.com/ShiqiYu/libfacedetection.train). This project converts and benchmarks existing weights. Training and fine-tuning are outside its scope.

The downloader uses the OpenCV mirror and checks the [upstream LFS digest](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx). Weights are not bundled. Keep the following notice with any redistributed copies or substantial portions.
MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Evaluation data and local artifacts

See the [dataset guide](datasets/README.md) for WIDER FACE and Open Images sources, attribution and usage conditions. The project license grants no additional rights to images, annotations or third-party weights. Keep converted models, raw predictions and any test APK containing local assets out of public releases.

## Build and runtime dependencies

- [OpenCV](https://github.com/opencv/opencv/blob/4.12.0/LICENSE) and [Gradle](https://github.com/gradle/gradle/blob/v8.9.0/LICENSE) use Apache-2.0. The Gradle wrapper is included for reproducible builds.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/v1.23.2/LICENSE) uses MIT. See the [third-party notices](https://github.com/microsoft/onnxruntime/blob/v1.23.2/ThirdPartyNotices.txt) for bundled dependencies.
- The Python environment resolves additional packages from requirements.txt. Refer to the installed distributions for their individual license files.

Before distributing an APK, review and include the applicable notices for its resolved native and Java dependencies.
