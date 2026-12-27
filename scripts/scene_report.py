"""Build the local review data from exported plans and independent annotations."""
import json
from pathlib import Path

from scripts.check_scene_masks import OUT, audit, score

SOURCES = [
    {
        "id": "cook",
        "title": "美食节烹饪",
        "target": "开场左侧炉前，戴浅色帽子和墨镜、穿黑衣的主厨",
        "author": "Eugene Kim",
        "license": "CC BY 2.0",
        "source": "https://commons.wikimedia.org/wiki/File:Cooking_Calimari_at_the_Gilroy_Garlic_Festival.webm",
        "from": 33,
        "focus": 15
    },
    {
        "id": "street",
        "title": "航天员出场",
        "target": "四位橙色航天服队员中，开场左起第二位",
        "author": "NASA Kennedy Space Center",
        "license": "美国公有领域 · NASA",
        "source": "https://commons.wikimedia.org/wiki/File:Artemis_II_Live_Launch_Coverage_-_C7_Exit_Walkout_%28KSC-20260401-MH-AJN01-0001-Artemis_II_Launch_ISO_C7_Exit_Walkout_4K%29.webm",
        "from": 34,
        "focus": 15.4
    },
    {
        "id": "talk",
        "title": "户外访谈",
        "target": "长椅左侧的女采访者",
        "author": "Rupika Sharma",
        "license": "CC BY 3.0",
        "source": "https://commons.wikimedia.org/wiki/File:Interview_by_Rupika_Sharma_with_Abhinava_Srivastava_%28Partnerships_Working_Group_member%29.webm",
        "from": 6,
        "focus": 7.4
    },
    {
        "id": "sport",
        "title": "壶铃训练",
        "target": "开场右侧穿橄榄绿上衣、戴墨镜的训练者",
        "author": "Senior Airman Ian Sullens / U.S. Air Force",
        "license": "美国公有领域 · 美国空军",
        "source": "https://commons.wikimedia.org/wiki/File:Get_Fit_CrossFit_B-roll_%281021341%29.webm",
        "from": 14,
        "focus": 5.8
    },
    {
        "id": "extra",
        "title": "黑白摔跤赛",
        "target": "开场中央偏左的光头选手。抱摔和切镜后主要靠整屏保护，未能稳定跟住",
        "author": "British Pathé",
        "license": "英美公有领域（据 Commons 标注）",
        "source": "https://commons.wikimedia.org/wiki/File:Heavyweight_Wrestling_At_Manchester_%281937%29.webm",
        "from": 41.36,
        "focus": 10.6
    }
]


def read(path):
    return json.loads(path.read_text("utf8"))


def main():
    report = audit(True)
    extra = read(Path(__file__).with_name("scene_extra.json"))
    timings = {}
    for data in SOURCES:
        scene = data["id"]
        timings[scene] = {}
        for version in ("before", "after"):
            prefix = OUT / scene / version
            timing = read(prefix.with_name(version + "-timing.json"))
            check = read(prefix.with_name(version + "-check.json"))
            assert check["ok"] and check["picture"]["checked_frames"] == 600
            timings[scene][version] = timing
            record = report[scene][version]
            data[version] = {k: v for k, v in record.items() if k != "events"}
            data[version].update({k: timing[k] for k in ("scan", "plan", "export", "total")})
            if scene in extra:
                record["extra"] = score(read(prefix.with_suffix(".json")), extra[scene], offset=0)
        for k in ("target", "sha256", "job"):
            assert timings[scene]["before"][k] == timings[scene]["after"][k]
    (OUT / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (OUT / "stats.js").write_text("window.SCENES=" + json.dumps(SOURCES, ensure_ascii=False)
                                  + ";\n", encoding="utf8")


if __name__ == "__main__":
    main()

