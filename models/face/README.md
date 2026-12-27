# 本地人脸分组模型

本目录包含 OpenCV Zoo 发布的两个模型。下载器内置了官方 Git LFS 指针的 SHA-256 值，运行时不需要联网。

| 模型 | 上游与用途 | 文件大小 | 许可 |
|---|---|---:|---|
| [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 检测人脸和五个面部关键点 | 232,589 B | [MIT](LICENSE-YuNet.txt) |
| [SFace 2021dec INT8](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | 对齐人脸并提取 128 维向量 | 9,896,933 B | [Apache 2.0](LICENSE-SFace.txt) |

在 ReCut 根目录运行离线校验。检查失败时去掉 `--check` 重试，可下载缺少或损坏的文件。

```powershell
.\runtime\python\python.exe -B models\face\fetch_models.py --check
```

| 文件名 | SHA-256 |
|---|---|
| face_detection_yunet_2023mar.onnx | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| face_recognition_sface_2021dec_int8.onnx | `2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a` |

## 处理边界

每个项目单独建立分组。模型只对采样画面中检测到的人脸计算特征，采用余弦相似度与已有分组匹配。相同画面的两个检测框不能分到同一组。默认检测置信度阈值为 0.8，匹配相似度阈值为 0.43。这些是初始配置，尚未针对拍摄场景校准。

特征向量仅随本次分析保存在内存中，项目目录会保留人物缩略图。分组可能拆分同一人或合并不同人。快速闪现、侧面、遮挡、模糊、背影、倒影、语音或字幕均可能导致遗漏，请人工复核片段，尤其是对外分享前。
