# 本地行人检测与外观特征模型

ReCut 使用 Intel Open Model Zoo 2023.0 发布的两个 FP16 IR 模型。两者均使用仓库中的 [Apache 2.0 许可](LICENSE-OMZ.txt)。权重和模型结构共 2,995,598 字节。模型和许可文件原样保留。

| 模型与上游文档 | 输入 | 输出 | 上游清单 |
| --- | --- | --- | --- |
| [person-detection-retail-0013](https://docs.openvino.ai/2023.3/omz_models_model_person_detection_retail_0013.html) | 544 × 320 BGR | 人体框、类别和检测分数 | [2023.0.0 / model.yml](https://github.com/openvinotoolkit/open_model_zoo/blob/2023.0.0/models/intel/person-detection-retail-0013/model.yml) |
| [person-reidentification-retail-0288](https://docs.openvino.ai/2023.3/omz_models_model_person_reidentification_retail_0288.html) | 128 × 256 BGR 人体区域 | 256 维外观特征 | [2023.0.0 / model.yml](https://github.com/openvinotoolkit/open_model_zoo/blob/2023.0.0/models/intel/person-reidentification-retail-0288/model.yml) |

## 复现和校验

在 ReCut 根目录用便携版 Python 运行以下命令。第一条完全离线，第二条仅在文件缺失或校验失败时才下载。权重来自 OpenVINO 官方存储，下载器内置上游清单的 SHA-384。许可文件的 SHA-384 固定至相同发布标签。第三条直接运行两套模型并验证坐标变换、异常输入等。

```powershell
.\runtime\python\python.exe -B -X utf8 models\body\fetch_models.py --check
.\runtime\python\python.exe -B -X utf8 models\body\fetch_models.py
.\runtime\python\python.exe -B -X utf8 -m unittest tests.test_body_models -v
```

## 推理与局限

[BodyModels](../../algorithms/detection/body_models.py) 在 CPU 上使用一个推理流、两个计算线程。检测时等比缩放并填边，输出坐标还原至预览画面。检测阈值默认为 0.5。小于 12 × 32 像素或几乎无纹理的区域缺乏可用外观信息，因此仍可返回检测框，但跳过该框的外观编码。编码结果做 L2 归一化，可用向量内积比较余弦相似度。该封装只返回内存中的向量，不保存人物库。

全身外观有助于在脸部不可见时延续人物轨迹。两人穿着相近、换衣、奔跑、蹲坐、大幅遮挡、远景和夜间照明都可能造成误匹配。相似度不能证明人物身份。发布前请逐段核对。
