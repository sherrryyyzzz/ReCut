# 镜外 ReCut · 演示与试验素材说明

下表记录本项目曾使用的素材及加工方式，路径均相对于 `data/output/`，内置样例另列。表中也包含仅供复现实验的本地素材，公开范围见下方清单。许可与署名依据项目留存的制作记录和链接到的原始资料整理。

演示中的“限制出镜”是算法测试设定。录像可能保留人脸、声音、字幕和现场背景，演示中的错认和漏拍也可能保留。请勿将试验成片当作已经完全匿名的素材。资料提供者、参与者及相关机构均未对本项目作出背书。

## 公开版放映清单

点击下表的 MP4 可进入文件页下载。需要同步回放、逐段评分或切换版本时，克隆仓库后在浏览器打开相应的 `index.html`，保留所在目录的文件结构。录像中可能有清晰的旁人面孔和原声。部分对比保留了旧版漏码画面，包括近身柔术和街头活动片段。

| 实验 | 建议先看 | 随仓库提供的内容 |
| --- | --- | --- |
| 少发言者短接话和听众反应 | [一分钟三栏复盘](data/output/cues-stress/review.mp4) · [放映页](data/output/cues-stress/index.html) | 两场共四份 96 秒单片、两份同屏、重点片段、参考机位复盘、时机与评分。[试验说明](docs/少发言者短接话与反应双片复测.md) |
| 暗部口型与声音归属 | [60 秒双场对照](data/output/voice-stress/review.mp4) · [新会议原机位复盘](data/output/voice-stress/blind/review.mp4) | [两场放映页](data/output/voice-stress/index.html)、四份 96 秒成片、同屏、重点片段及评分。新会议两版选镜相同 |
| 其他会议重剪 | [独立四机位](data/output/independent-stress/review.mp4) · [连续接话](data/output/turn-stress/highlights.mp4) · [线上圆桌](data/output/dialogue-stress/highlights.mp4) · [冻结参数盲测](data/output/blind-stress/online/detail/review.mp4) | 四组前后版本、对照及评分。德语圆桌仅提供实验记录和页面 |
| 96 秒会议逐人避开 | [对比片段](data/output/avoid-stress/highlights.mp4) · [离线切换四人](data/output/avoid-stress/index.html) | 四人各一份旧版和新版，另附对比片段 |
| 96 秒会议逐人打码 | [深色上衣](data/output/four-stress/after/p1.mp4) · [绿背心](data/output/four-stress/after/p4.mp4) · [米色衬衫](data/output/four-stress/after/p6.mp4) · [蓝衬衫](data/output/four-stress/after/p22.mp4) | 新版及评分。旧版和 35 秒对照片仅供本机复核 |
| 运动跟踪 | [交叉遮挡](data/output/motion-stress/highlights.mp4) · [离场重返](data/output/return-stress/highlights.mp4) | 两组完整前后版本、对比片段和评分 |
| 多场景打码 | [跨场景](data/output/scene-stress/highlights.mp4) · [低清与贴身遮挡](data/output/grapple-stress/highlights.mp4) | 两份 100 秒合辑、九张署名对比图及评分。逐段原片、单独导出和整段连播留在本地 |

`four-stress`、`scene-stress`、`grapple-stress` 和 `turn-stress/studio` 的对照页保留原实验的操作和署名记录，需要本机素材才能完整播放。上表直接链接的 MP4 可以单独下载。另有早期组会、贴图、手动校正、跨机位打码和内置样例的导出，位于 [data/output](data/output/) 根目录。

## 内置样例

| 文件 | 制作说明 |
| --- | --- |
| `data/samples/main.mp4`、`alt.mp4`、`multicam.mp4`、`edge.mp4`、球员缩略图和场景标注 | 项目原创的无声球场动画。生成脚本为 [make_demo.py](scripts/make_demo.py)、[make_multicam.py](scripts/make_multicam.py) 和 [make_edge.py](scripts/make_edge.py)。三类对应导出文件以 `Recut-demo-`、`Recut-sync-`、`Recut-edge-` 开头。 |
| `data/samples/privacy-text.mp4`、`privacy-covered.mp4` | 文字识别与遮挡对照，使用虚构文字。详见[使用说明](README.md)。 |

## 会议录像及标注

### AMI Meeting Corpus

来源为 [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)。[语料许可说明](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)及[资料下载](https://groups.inf.ed.ac.uk/ami/download/)提供各场录像、混音和标注信息。以下记录对应原作者公布的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 资料。所列时间均为原片秒数。若使用语料库的其他标注、模型或工具，请另查相应条目的许可。

| 会议及原始资料 | 对应试验 | 改动与记录 |
| --- | --- | --- |
| [ES2002a](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/)，56–121 秒 | `Recut-d09c0db1b88e4293-*.mp4`、`Recut-6e027e2ea10a4d3b-*.mp4` | 多机位节选、重构图、调色、重剪、声音处理及中文字幕。[组会演示](docs/真人组会演示.md)和[重剪实测](docs/自动重剪实测.md) |
| [IN1002](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/IN1002/)，4–100 秒及其中的短片 | `Recut-a5df1be33a90497c-*.mp4`、`Recut-2973817be04144b3-*.mp4`、`four-stress/`、`avoid-stress/` | 节选、裁切、亮度与声音调整、多机位重剪，以及部分样片的打码、贴图、静音、并排对照。部分失败样例只用于本机复核。[会议说明](docs/四人实拍压力测试.md)、[打码](docs/自动打码.md)、[四人打码](docs/四人自动打码复测.md)和[四人重剪](docs/四人会议自动重剪复测.md) |
| [ES2003a](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2003a/)，0–80 秒 | `turn-stress/` 的主片、`blind-stress/rare/` | 四路近景节选、缩放、原混音重剪及对照。讲话和头动依据人工标注计分。[独立机位测试](docs/独立机位会议自动重剪复测.md) |
| [IS1008d](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/IS1008d/)，48–144 秒 | `independent-stress/` 的主片、`voice-stress/development/` | 四路近景节选、缩放、原混音重剪及带标注的同步对照。[独立四机位测试](docs/独立四机位接话盲测.md) |
| [IS1001d](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/IS1001d/)，24–120 秒 | `voice-stress/blind/`、`cues-stress/development/` | 四路近景节选、缩放、原混音重剪和带标注的同步对照。`voice-stress/review.mp4` 合并了 IS1008d 与 IS1001d 两场的片段。[双片复测](docs/暗部口型与声音误判双片复测.md) |
| [IS1003b](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/IS1003b/)，32–128 秒 | `cues-stress/blind/` | 独立机位 Closeup4、3、1、2 节选、缩放和带原始混音的同步重剪，另有并排版本与事件文字标记。[新会议盲测](docs/少发言者短接话与反应双片复测.md) |

`cues-stress/review.mp4` 的前半段节选自 IS1001d，后半段节选自 IS1003b。两场的三栏复盘各 30 秒，并排展示可出镜的参考机位和两版成片。事件起止使用 AMI 手工标注 1.6.2。显示的被避开座位仅用字母标识，其声音仍在混音中。

### FOSDEM 2022

两场原片均出自 [FOSDEM 2022 录像目录](https://video.fosdem.org/2022/D.research/)，采用 [CC BY 2.0 BE](https://creativecommons.org/licenses/by/2.0/be/deed.en)。项目从合成会议录像中节选和裁切摄像头区域，按原声重剪，另制对比与复盘。

| 活动、参与者及原片位置 | 对应试验 |
| --- | --- |
| [Knowledge management communities panel](https://archive.fosdem.org/2022/schedule/event/open_research_knowledge_management_panel/)，Paul Girard、Damien Goutte-Gattat、Lozana Rossenova、Dragan Espenschied，09:55–11:31 | `dialogue-stress/`、`blind-stress/panel/`，见[线上圆桌复测](docs/线上圆桌自动重剪复测.md) |
| [Open Hardware Panel](https://archive.fosdem.org/2022/schedule/event/open_research_open_hardware/)，Matthieu Totet、Andre Maia Chagas、Ihor Sobianin、Julian Stirling，03:00–04:36 | `blind-stress/online/` 及其 `detail/`、`independent-stress/development/`，见[冻结参数盲测](docs/四人会议冻结参数盲测.md) |

## 运动与跨场景试验

来源均为下表链接的 Wikimedia Commons 文件页。加工包括节选、去除音轨、转码、缩放及部分画面的打码或静帧提取。对照片另含并排画面、时间标记、说明字幕，部分动作另做放大或慢放。合辑按照对应子目录保留各段来源与许可。标有 **CC BY-SA 4.0** 的片段及其改编按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。其余公有领域标示按来源页所列地区记录。

| 试验位置 | 原作、作者或来源 | 原片秒数 | 来源标示 |
| --- | --- | --- | --- |
| `motion-stress/` | [Ueshiba Mitsuteru (Nippon Budokan, 2017)](https://commons.wikimedia.org/wiki/File:Ueshiba_Mitsuteru_%28Nippon_Budokan%2C_2017%29.webm) · Guillaume Erard | 16–88 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `return-stress/` | [Indonesia and Malaysia Aikido Demonstration (Block 3.3) at WCG 2013](https://commons.wikimedia.org/wiki/File:Indonesia_and_Malaysia_Aikido_Demonstration_%28Block_3.3%29_at_WCG_2013.webm) · IAF – International Aikido Federation | 0–116 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `scene-stress/cook/` | [Cooking Calimari at the Gilroy Garlic Festival](https://commons.wikimedia.org/wiki/File:Cooking_Calimari_at_the_Gilroy_Garlic_Festival.webm) · Eugene Kim | 33–53 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `scene-stress/talk/` | [Interview by Rupika Sharma with Abhinava Srivastava](https://commons.wikimedia.org/wiki/File:Interview_by_Rupika_Sharma_with_Abhinava_Srivastava_%28Partnerships_Working_Group_member%29.webm) · Rupika Sharma | 6–26 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `scene-stress/street/`、`grapple-stress/street/` | [Artemis II Live Launch Coverage – C7 Exit Walkout](https://commons.wikimedia.org/wiki/File:Artemis_II_Live_Launch_Coverage_-_C7_Exit_Walkout_%28KSC-20260401-MH-AJN01-0001-Artemis_II_Launch_ISO_C7_Exit_Walkout_4K%29.webm) · NASA Kennedy Space Center | 34–54 | 美国公有领域，另见 [NASA 媒体说明](https://www.nasa.gov/nasa-brand-center/images-and-media/) |
| `scene-stress/sport/`、`grapple-stress/sport/` | [Get Fit CrossFit B-roll](https://commons.wikimedia.org/wiki/File:Get_Fit_CrossFit_B-roll_%281021341%29.webm) · Senior Airman Ian Sullens / U.S. Air Force | 14–34 | 美国公有领域 |
| `scene-stress/extra/`、`grapple-stress/ring/` | [Heavyweight Wrestling At Manchester (1937)](https://commons.wikimedia.org/wiki/File:Heavyweight_Wrestling_At_Manchester_%281937%29.webm) · British Pathé | 41.36–61.36 | 英美公有领域 |
| `grapple-stress/hold/` | [Scissor sweep](https://commons.wikimedia.org/wiki/File:Scissor_sweep.webm) · [Ddanielcruzz](https://commons.wikimedia.org/wiki/User:Ddanielcruzz) | 2–22 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `grapple-stress/blind/` | [Brazilian Jiu-Jitsu Demonstration](https://commons.wikimedia.org/wiki/File:Brazilian_Jiu-Jitsu_Demonstration.ogv) · [Ahbeall](https://commons.wikimedia.org/wiki/User:Ahbeall) | 11.80–31.80 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

各场景测试说明见[合气道](docs/合气道自动打码复测.md)、[离场与重返](docs/同服装离场重返复测.md)、[跨场景](docs/跨场景自动打码复测.md)及[低清与贴身遮挡](docs/低清翻转与重返复测.md)。

## 未随公开版提供的素材

- [Story 6](https://zenodo.org/records/1203198) 来自 M. M. E. Hendrikse、G. Grimm、G. Llorach 和 V. Hohmann 的德语四人对话研究资料，采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业用途。项目曾裁出四个近景并混合原声，公开版保留试验说明，省略 `turn-stress/studio/` 媒体。
- 无法追溯来源的本机预览、个人工程、数据库、分析缓存、人脸参照图和 6 秒人脸裁片模拟测试视频不随公开版分发。文档中指向本机工作台或未随附素材的链接只能在具备相应数据的本地环境中使用。

如单独转发试验媒体，请同时附上对应的作者、原始链接、许可说明和加工记录。模型和第三方软件的来源、授权另见各自目录中的说明。
