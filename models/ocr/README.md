# PP-OCRv4 中英文检测与识别

使用 [RapidOCR 的 rapidocr-onnxruntime 1.4.4](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/) 中的两份 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 模型。模型仅提取一次，运行时由工程已有的 OpenVINO 在本机 CPU 推理。无需安装 RapidOCR 及 ONNX Runtime。

| 文件 | 字节 | 来源 |
| --- | ---: | --- |
| ch_PP-OCRv4_det_infer.onnx | 4,745,517 | wheel 中的 rapidocr_onnxruntime/models 目录，未修改 |
| ch_PP-OCRv4_rec_infer.onnx | 10,857,958 | 同一目录，未修改 |
| characters.txt | 26,249 | 从识别模型的 character 元数据原样提取的 6,623 项 UTF-8 字典 |

发行包标明 Apache-2.0。保留 [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR/blob/main/LICENSE) 的[许可](LICENSE-RapidOCR.txt)和 [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/v2.7.3/LICENSE) 的[许可](LICENSE-PaddleOCR.txt)。原作者与版权声明见许可文件。

工程根目录下运行以下命令可离线核验 SHA-256。

```powershell
.\runtime\python\python.exe -B -X utf8 models\ocr\fetch.py --check
```

去掉 `--check` 可以下载或补齐缺失的文件。[fetch.py](fetch.py) 固定了 [PyPI wheel](https://files.pythonhosted.org/packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/rapidocr_onnxruntime-1.4.4-py3-none-any.whl)、模型、字典及许可的校验值。只从校验通过的 wheel 读取两个指定条目。脚本在本目录内写临时文件，安装时只请求模型包和必要的公开许可。

[文字复检方法与已知局限](../../docs/文字模型.md)
