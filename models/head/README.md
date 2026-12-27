# 可选的头部检测模型

本目录原样存放 [tinylens/head-detector-small](https://huggingface.co/tinylens/head-detector-small) 的 [FP32 ONNX 权重](https://huggingface.co/tinylens/head-detector-small/resolve/c9ec90d7414daf7e2453577437ccd18dd392ae4d/onnx/model.onnx)，使用 [Apache 2.0 许可](LICENSE-Apache-2.0.txt)。模型可定位正面、侧面和背面头部。头部位置只能辅助跟踪，无法单独判断人物身份。

- 上游版本为 `c9ec90d7414daf7e2453577437ccd18dd392ae4d`，文件为 `onnx/model.onnx`。
- 本地文件 `model.onnx` 共 17,973,091 字节。
- SHA-256 为 `8dffb3ac35dbad63bb6eabb574baab29b46ab2af7c526d4583d15975fe39cee7`。

在 ReCut 根目录运行第一条命令可离线检查文件大小和 SHA-256。第二条命令仅在文件缺失或校验失败时下载，校验通过后才替换本地文件。

```powershell
.\runtime\python\python.exe -B -X utf8 models\head\fetch.py --check
.\runtime\python\python.exe -B -X utf8 models\head\fetch.py
```

`setup.bat -CheckOnly` 只做本地检查，`setup.bat` 可尝试修复。若此模型不可用，安装程序会提示并继续，ReCut 仍可使用原有检测功能。
