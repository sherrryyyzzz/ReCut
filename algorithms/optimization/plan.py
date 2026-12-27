"""ReCut 的镜头选择器。只读镜头元数据，不读取文件或调用模型。

1. 主片顺序就是输入顺序。保留未受限原片，先验证并锁定手选替换。
2. 用自动关联或手工指定的同一非空事件建立候选集。禁用素材不能成为候选。
   优先使用未受限的画面，受限人物均有可用打码轨迹时才可选用该备用镜头。
   画面相似度不作为事件相同的证据。
3. 基础分为时长相似度 50%、与前后固定镜头的切点相似度 35%、与原镜头
   的余弦相似度 15%。缺少有效特征时去掉该项并重新归一化。
   新工程另计可用画质和同步证据，逐段独立的多机位候选还会比较相邻切点。
   固定镜头包含原样保留镜头及手选替换。连续待替换段共享前后参照，
   因此评分是对连贯性的估计，不等价于真实运动或音频连续性。
4. 每个事件独立求最大基数、最少备用打码、再最大总分的二分匹配。不同事件的候选
   互斥，分组最优即为该评分下的全局最优。每个备用镜头最多使用一次。
   未锁定的自动分配可被下一次手动指定重新调度。候选分数用于排序，
   不代表隐私置信度。结果仅覆盖输入中已标注、已识别的人物。
"""

from collections import defaultdict
from dataclasses import dataclass
from math import hypot, isfinite
from algorithms.optimization.crop import propose_crop
from algorithms.optimization.continuity import transition_score
from algorithms.optimization.angles import picture_score, refine_sequence
from algorithms.optimization.mosaic import targets


@dataclass(frozen=True)
class _Shot:
    id: str
    event: str
    duration: float
    vector: tuple[float, ...]
    blocked: bool


def _parse(raw: dict, blocked: set[str]) -> _Shot:
    sid = raw.get("id")
    if not isinstance(sid, str) or not sid.strip() or sid == "skip":
        raise ValueError("镜头编号为空或与保留指令冲突")
    event = raw.get("event", "")
    people = raw.get("people")
    if not isinstance(event, str):
        raise ValueError(f"镜头 {sid} 的事件标签应为文本")
    if not isinstance(people, list) or not all(isinstance(p, str) for p in people):
        raise ValueError(f"镜头 {sid} 的人物列表无效")
    try:
        start, end = float(raw["start"]), float(raw["end"])
        feature = tuple(float(x) for x in raw.get("feature", []))
    except (KeyError, ValueError, TypeError, OverflowError):
        raise ValueError(f"镜头 {sid} 的时间或画面特征无效") from None
    if not (0 <= start < end and isfinite(end)):
        raise ValueError(f"镜头 {sid} 的起止时间无效")
    length = hypot(*feature)
    if not isfinite(length) or any(x < 0 for x in feature):
        raise ValueError(f"镜头 {sid} 的画面特征无效")
    vector = tuple(x / length for x in feature) if length else ()
    denied = bool(raw.get("exclude") or raw.get("hold") or raw.get("guard") or targets(raw, blocked))
    return _Shot(sid, event.strip(), end - start, vector, denied)


def can_mask_alternate(shot, spec, required):
    """Accept only this camera's own tracks for every restricted person."""
    if (shot["role"] != "alt" or shot.get("exclude") or not required or
            not spec or spec.get("mosaic_full") or spec.get("mosaic_partial")):
        return False
    links = shot.get("mask_links", {})
    guarded = set(shot.get("guard_ids", ()))
    holds = shot.get("hold_ids", {})
    # A link to the same person elsewhere in the frame does not resolve
    # the ambiguous body. It must identify the track on hold itself.
    if ((shot.get("guard") and not guarded) or (shot.get("hold") and not any(holds.values()))
            or any(not links.get(pid, {}).get("target") for pid in guarded)
            or any(links.get(pid, {}).get("target") != owner
                   for owner, ids in holds.items() for pid in ids)):
        return False
    paths, owners = spec.get("mosaic", ()), spec.get("mosaic_owners", ())
    observed = {links.get(pid, {}).get("target", pid) for pid in required}
    return (set(spec.get("mosaic_people", ())) == set(owners) == required
            and len(paths) == len(owners) and all(paths)
            and len(observed) == len(required) and observed.issubset(shot["people"])
            and all(shot.get("tracks", {}).get(p) for p in observed))


def _new_link_guard(shot, denied):
    """Only a newly matched, previously absent ID may invalidate a saved pin."""
    links = shot.get("mask_links", {})
    guarded = shot.get("guard_ids", ())
    if shot.get("guard_reason") in ("presence", "foreground"):
        return (bool(guarded) and set(guarded) <= denied and denied.isdisjoint(shot["people"])
                and not shot.get("exclude") and not shot.get("hold") and not shot.get("distant_group"))
    return (shot.get("guard_reason") == "mask_link" and bool(guarded)
            and not shot.get("exclude") and not shot.get("hold") and not shot.get("distant_group")
            and denied.isdisjoint(shot["people"])
            and all(pid in denied and links.get(pid, {}).get("target", pid) != pid for pid in guarded))


def _score(main: _Shot, alt: _Shot, neighbors, raw, crops) -> int:
    def similarity(ref: _Shot) -> float:
        return sum(a * b for a, b in zip(alt.vector, ref.vector))

    duration = min(main.duration, alt.duration) / max(main.duration, alt.duration)
    total, weight = 50 * duration, 50
    edges = []
    for anchor, preceding in neighbors:
        left, right = (anchor.id, alt.id) if preceding else (alt.id, anchor.id)
        if raw[left].get("tail") and raw[right].get("head"):
            score = transition_score(raw[left], raw[right], crops.get(left), crops.get(right))
            if score is not None:
                edges.append(score/100)
                continue
        if alt.vector and len(anchor.vector) == len(alt.vector):
            edges.append(similarity(anchor))
    if edges:
        total += 35 * sum(edges) / len(edges)
        weight += 35
    if alt.vector:
        if len(main.vector) == len(alt.vector):
            total += 15 * similarity(main)
            weight += 15
    return picture_score(round(100 * total / weight), raw[main.id], raw[alt.id])


def _match(rows: list[str], cols: list[str], scores: dict[str, dict[str, int]],
           masked=frozenset()) -> dict[str, str]:
    """矩形匈牙利算法。较小的一侧逐个增广。输入顺序作为并列时的稳定顺序。"""
    if not rows or not cols:
        return {}
    flipped = len(rows) > len(cols)
    left, right = (cols, rows) if flipped else (rows, cols)
    n, m = len(left), len(right)
    # 使用 1 起始索引，第 0 列是当前增广路径的临时起点。
    u, v = [0] * (n + 1), [0] * (m + 1)
    owner, prev = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        col = 0
        visited = [False] * (m + 1)
        slack = [float("inf")] * (m + 1)
        while owner[col]:
            visited[col] = True
            row = owner[col]
            a = left[row - 1]
            delta, next_col = float("inf"), 0
            for j, b in enumerate(right, 1):
                if visited[j]:
                    continue
                score = scores[b][a] if flipped else scores[a][b]
                # Every row in the event can use every available column.
                # An unused clean column must beat any masked one (0..100).
                penalty = 101 if (a if flipped else b) in masked else 0
                cost = 100 - score + penalty - u[row] - v[j]
                if cost < slack[j]:
                    slack[j], prev[j] = cost, col
                if slack[j] < delta:
                    delta, next_col = slack[j], j
            for j in range(m + 1):
                if visited[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = next_col
        while col:
            owner[col] = owner[prev[col]]
            col = prev[col]

    assignment = {left[owner[j] - 1]: b for j, b in enumerate(right, 1) if owner[j]}
    return {b: a for a, b in assignment.items()} if flipped else assignment


def build_plan(shots: list[dict], blocked: list[str], overrides: dict[str, str], *,
               mosaics=None, saved_overrides=None) -> list[dict]:
    """裁切只在用户选定后启用。坐标由服务端根据原始轨迹重算。"""
    if not isinstance(blocked, list) or not all(isinstance(p, str) for p in blocked):
        raise ValueError("排除人物列表无效")
    if not isinstance(overrides, dict):
        raise ValueError("手动选择应为主镜头到备用镜头的映射")
    denied = set(blocked)
    index: dict[str, _Shot] = {}
    main: dict[str, _Shot] = {}
    pools = defaultdict(list)
    alternates = {}
    for raw in shots:
        if not isinstance(raw, dict) or raw.get("role") not in ("main", "alt"):
            raise ValueError("镜头类型应为主片或备用素材")
        item = _parse(raw, denied)
        if item.id in index:
            raise ValueError(f"镜头编号重复：{item.id}")
        index[item.id] = item
        if raw["role"] == "main":
            main[item.id] = item
        elif item.event:
            if item.blocked:
                spec = (mosaics or {}).get(item.id)
                if not can_mask_alternate(raw, spec, targets(raw, denied)):
                    continue
                alternates[item.id] = spec
            pools[item.event].append(item.id)

    records = {s["id"]: s for s in shots}
    proposals = {}
    for sid, shot in main.items():
        if (shot.blocked and not records[sid].get("exclude") and not records[sid].get("hold")
                and not records[sid].get("guard") and records[sid].get("tracks")):
            crop = propose_crop(records[sid], blocked)
            if crop:
                proposals[sid] = crop
    crops = {}
    locked: set[str] = set()
    stale = set()
    fixed = {s.id: s.id for s in main.values() if not s.blocked}
    # These primary shots are preserved with server-generated masks. Keep
    # them fixed throughout matching, so they cannot consume another shot's
    # alternative. A manual choice for this particular shot still wins.
    masks = {sid: spec for sid, spec in (mosaics or {}).items()
             if sid in main and main[sid].blocked and sid not in overrides
             and not records[sid].get("exclude") and spec.get("mosaic")}
    fixed.update({sid:sid for sid in masks})
    for sid, use in overrides.items():
        if sid not in main or not main[sid].blocked:
            raise ValueError(f"只能调整已受限的主镜头：{sid}")
        if use == "skip":
            continue
        if use == "crop":
            if sid not in proposals:
                raise ValueError("无法规划这个镜头的裁切，请改选替换或跳过")
            crops[sid] = proposals[sid]
            fixed[sid] = sid
            continue
        if not isinstance(use, str) or use not in index or use in main:
            raise ValueError(f"请为镜头 {sid} 选择有效的备用镜头")
        if index[use].blocked and use not in alternates:
            if (saved_overrides or {}).get(sid) != use or not _new_link_guard(records[use], denied):
                raise ValueError(f"备用镜头 {use} 已被禁用或含有受限人物")
            stale.add(sid)
        if not main[sid].event or main[sid].event != index[use].event:
            raise ValueError(f"镜头 {sid} 与 {use} 需要相同的非空事件标签")
        if use in locked:
            raise ValueError(f"备用镜头 {use} 已被手动指定，不可重复使用")
        locked.add(use)
        if sid not in stale:
            fixed[sid] = use

    # 两次线性扫描，定位前、后最近的固定镜头。跳过镜头不参与连续性计算。
    neighbors = defaultdict(list)
    for preceding, order in ((True, iter(main)), (False, reversed(main))):
        anchor = None
        for sid in order:
            if anchor:
                neighbors[sid].append((anchor, preceding))
            if sid in fixed:
                anchor = index[fixed[sid]]

    groups = defaultdict(list)
    scores = {}
    for sid, s in main.items():
        if not s.blocked:
            continue
        scores[sid] = {
            cid: _score(s, index[cid], neighbors[sid], records, crops)
            for cid in pools[s.event]
            if cid not in locked or overrides.get(sid) == cid
        }
        if sid not in overrides and sid not in masks:
            groups[s.event].append(sid)

    chosen = fixed.copy()
    for event, rows in groups.items():
        available = [cid for cid in pools[event] if cid not in locked]
        chosen.update(_match(rows, available, scores, alternates))

    # A subsequent comparison of cut points must not trade a clean angle
    # for a masked one. Keep the unfiltered scores for the manual picker.
    tuning = scores
    if alternates:
        tuning = {sid: {cid: score for cid, score in options.items()
                        if (cid in alternates) == (chosen.get(sid) in alternates)}
                  for sid, options in scores.items()}
    tuned = refine_sequence(main,records,chosen,tuning,crops,overrides.keys() | masks.keys())
    from algorithms.optimization.reactions import explain
    plan = []
    for sid, s in main.items():
        guard = {"return":"相同机位再次出现，人物身份待辨",
                 "mask_link":"跨镜头识别到疑似受限人物",
                 "presence":"检测到受限人物重新入画的轨迹",
                 "foreground":"画面边缘出现与受限人物衣着相近的前景",
                 "portrait":"同一机位的人脸复比命中"}.get(records[sid].get("guard_reason"),"远景身份不确定")
        use = chosen.get(sid)
        action = "keep" if use == sid else "replace" if use else "skip"
        ranking = sorted(scores.get(sid, {}).items(), key=lambda pair: (pair[0] in alternates, -pair[1]))
        if sid in masks:
            action = "mosaic"
            reason = "保留原镜头，按人物轨迹自动打码。"
            if masks[sid]["mosaic_full"]:
                reason = "缺少可靠位置，已对全画面打码。请复核，或为此段指定换镜或跳过。"
            elif masks[sid].get("mosaic_partial"):
                reason = "人物位置不确定时已全画面打码。请播放此段核对。"
            elif masks[sid].get("mosaic_absent"):
                reason = "已识别人物离场和返回，离场期间暂停此人的打码。请回放检查出入画的时刻。"
            elif masks[sid].get("mosaic_resumed"):
                reason = "已重新识别到同一人物并恢复跟踪，请回放核对。"
            elif masks[sid].get("mosaic_retracked"):
                reason = "已从手动框选的位置重新跟踪。请检查人物交错或被遮挡的画面。"
            elif masks[sid]["mosaic_review"]:
                reason = "保留原镜头，已按可能的位置打码。请复核遮挡范围，特别是转头和背影。"
        elif sid in crops:
            action = "crop"
            edge = "左" if crops[sid]["side"] == "left" else "右"
            reason = f"从{edge}侧裁去受限区域，放大 {1/crops[sid]['size']:.2f} 倍。请复核边缘和背影。"
        elif action == "keep" and records[sid].get("return_away"):
            reason = "连续镜头中识别到其他人物，推测打码对象已离场。此段未打码，请复核。"
        elif action == "keep":
            reason = "未命中排除条件，保留原镜头"
        elif action == "replace":
            how = "手动指定" if sid in overrides else "连贯选片" if sid in tuned else "全局匹配"
            diff = abs(s.duration - index[use].duration)
            reason = f"同事件{how} {scores[sid][use]} 分，时长差 {diff:.2f} 秒"
            if records[use].get("paired") == sid and records[use].get("auto_event")==s.event:
                reason = "跨机位同步 · " + reason
            if sid in tuned:
                reason = (f"比较 {len(tuning[sid])} 路同期画面及相邻切点，"
                          f"选用匹配分 {scores[sid][use]} 的镜头，时长差 {diff:.2f} 秒。")
            cue = explain(records[sid],records[use])
            if cue["delta"]>0 and sid not in overrides and len(ranking)>1:
                reason = reason.rstrip("。")+"。"+ "，".join(cue["reasons"])+"。"
            if records[sid].get("guard"):
                reason = guard+"，避开该画面。" + reason
            if use in alternates:
                action = "mosaic"
                reason = reason.rstrip("。")+"。已按备用机位的人物轨迹打码。"
                if alternates[use].get("mosaic_review"):
                    reason += "请回放核对遮挡范围。"
        elif sid in stale:
            reason = "原先指定的备用镜头中发现疑似受限人物，无法连续打码。已跳过此段，请重新选择镜头。"
        elif sid in overrides:
            reason = "已手动跳过"
        elif records[sid].get("guard"):
            reason = guard+"，暂无可用的同期机位，请核对人物"
        elif records[sid].get("hold"):
            reason = "可能出现受限人物，核对全身轨迹前暂不使用"
        elif not s.event:
            reason = "缺少事件标签，暂时跳过"
        elif not pools[s.event]:
            reason = "同一事件没有可用的备用镜头"
        else:
            reason = "同事件备用镜头已分配给其他片段"
        plan.append({
            "id": sid, "use": use, "action": action, "reason": reason,
            "can_crop": sid in proposals,
            **({"mosaic_review": True} if action == "keep" and records[sid].get("return_away") else {}),
            **masks.get(sid, {}),
            **(dict(alternates[use], mosaic_replacement=True) if use in alternates else {}),
            **({"crop": crops[sid]} if sid in crops else {}),
            "candidates": [{"id": cid, "score": score, **({"mosaic": True} if cid in alternates else {})}
                           for cid, score in ranking],
        })
    return plan
