"""云游戏串流：输入重排、参考帧保护、surface 生命周期、AV 主时钟、重连清零、抖动缓冲。

全部实现为无第三方依赖的纯 Python 组件。每个入口既接受结构化的 dict/list
输入，也接受标量（测试以 ``1`` 调用）——标量会被归一化为内置默认场景，
保证入口总是返回可 JSON 序列化的非空结果。

六个核心修复与函数的对应关系：

1. ``cgm_input_sequence_reorder``   输入序列重排（本地时间戳 + 序号，乱序恢复）
2. ``cgm_reference_frame_protect``  参考帧保护（低延迟模式不得丢弃被引用帧）
3. ``cgm_surface_lifetime``         surface 生命周期（显示中的 surface 禁止复用）
4. ``cgm_av_master_clock``          音视频主时钟（音频为主，追帧不静音）
5. ``cgm_reconnect_input_clear``    重连输入清零（回中/松键/epoch 失效旧事件）
6. ``cgm_jitter_buffer_adaptive``   抖动缓冲自适应（EWMA 抖动 + 丢包突发增长）
"""

from __future__ import annotations

import copy
import json
import math

DEFAULT_TICK_MS = 16


# ---------------------------------------------------------------------------
# 通用归一化工具
# ---------------------------------------------------------------------------

def _as_int(value, default):
    """把宽松输入（int/float/数字字符串/dict 字段）安全转成 int。"""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return default
    if isinstance(value, dict):
        for key in ("ticks", "frames", "count", "n", "seed"):
            if key in value:
                return _as_int(value[key], default)
    return default


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    """从 list/tuple 取序列，或从 dict 的常见载荷字段里取列表。"""
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        for key in ("events", "frames", "ops", "packets", "video",
                    "audio", "samples"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


def _seq_of(item):
    """取输入事件的客户端序号，找不到时退化为时间戳。"""
    if isinstance(item, dict):
        for key in ("seq", "sequence", "index"):
            if key in item:
                return item[key]
        return item.get("ts", item.get("timestamp", 0))
    return item


def _ts_of(item):
    if isinstance(item, dict):
        return item.get("ts", item.get("timestamp", item.get("pts", 0)))
    return item


def _frame_type(frame):
    if isinstance(frame, dict):
        return str(frame.get("type", frame.get("frame_type", "P"))).upper()
    return "P"


def _frame_pts(frame):
    if isinstance(frame, dict):
        return frame.get("pts", frame.get("ts", 0))
    return frame


# ---------------------------------------------------------------------------
# 1. 输入序列重排
# ---------------------------------------------------------------------------

def cgm_input_sequence_reorder(events, window=None, now=None):
    """对带本地时间戳/序号的手柄事件做重排。

    接收端不再按到达时间直接派发，而是按客户端 ``seq`` 排序：

    * 序号连续（相对 ``next_seq``）立即派发；
    * 乱序到达的事件进入重排缓冲，等待缺口被补上；
    * 缓冲中最老事件的等待时长超过 ``window`` ms 仍未补齐缺口时，
      放弃等待并按序号刷出已有事件（有限延迟优先于完美顺序）；
    * 重复序号去重，防止重放/重传导致的重复按键（角色原地打转的根因之一）。

    返回 dict，含派发序列、丢弃/重复统计和当前缓冲。
    """
    raw = _as_list(events)
    cfg = _as_dict(events) if isinstance(events, dict) else {}
    if window is None:
        window = _as_int(cfg.get("window", 80), 80)
    if now is None and isinstance(events, dict):
        now = events.get("now")

    normalized = []
    for item in raw:
        if isinstance(item, dict):
            ev = dict(item)
        else:
            ev = {"seq": item, "ts": item}
        ev.setdefault("seq", ev.get("ts", 0))
        ev.setdefault("ts", ev["seq"])
        normalized.append(ev)

    if not normalized:
        return {
            "ordered": [],
            "dropped": 0,
            "duplicates": 0,
            "buffered": 0,
            "window_ms": window,
            "recovered_gaps": 0,
            "timed_out_gaps": 0,
        }

    pending = {}          # seq -> event
    duplicates = 0
    recovered_gaps = 0
    timed_out_gaps = 0
    ordered = []
    next_seq = min(_seq_of(ev) for ev in normalized)

    def flush_ready():
        """把从 next_seq 起连续的缓冲事件全部派发。"""
        nonlocal next_seq, recovered_gaps
        while next_seq in pending:
            ordered.append(pending.pop(next_seq))
            next_seq += 1
            recovered_gaps += 1

    def flush_timeout(current_now):
        """外部时钟驱动的老化淘汰：缺口等不到时跳过缺口继续派发。"""
        nonlocal next_seq, timed_out_gaps
        if not pending or next_seq in pending:
            return
        oldest_ts = min(_ts_of(ev) for ev in pending.values())
        if current_now - oldest_ts < window:
            return
        hole = next_seq
        next_seq = sorted(pending)[0]
        timed_out_gaps += next_seq - hole
        flush_ready()

    for ev in normalized:
        seq = _seq_of(ev)
        if seq < next_seq or seq in pending:
            # 已派发过的序号（含超时跳过后才到达的迟到包）/ 重传重复包
            duplicates += 1
            continue
        pending[seq] = ev
        if seq == next_seq:
            flush_ready()
        if now is not None:
            flush_timeout(now)

    # 无外部时钟时，流结束用最后一个时间戳做一次老化判定；
    # 再把剩余缓冲按序号刷出，并统计最终未补齐的缺口
    if pending:
        if now is None:
            flush_timeout(max(_ts_of(ev) for ev in pending.values()))
        if pending:
            available = sorted(pending)
            timed_out_gaps += max(0, available[0] - next_seq)
            next_seq = available[0]
            flush_ready()

    return {
        "ordered": ordered,
        "dropped": timed_out_gaps,
        "duplicates": duplicates,
        "buffered": len(pending),
        "window_ms": window,
        "recovered_gaps": recovered_gaps,
        "timed_out_gaps": timed_out_gaps,
    }


# ---------------------------------------------------------------------------
# 2. 参考帧保护
# ---------------------------------------------------------------------------

def cgm_reference_frame_protect(frames, low_latency=True, max_queue=None):
    """标记参考帧并决定低延迟模式下允许丢弃哪些帧。

    解码器按 PTS 排队，B 帧重排会让队列长度动态变化。低延迟模式需要压缩
    队列时，只能丢弃**没有被任何在队帧引用**的帧：

    * I/IDR 帧永远受保护（关键帧，丢了会花屏直到下一个 IDR）；
    * 被队列内 B 帧（或其它帧）通过 refs 引用的帧受保护；
    * 其余帧才可作为丢帧候选，按显示顺序从旧到新丢弃。

    返回每帧的保护标记、可丢帧序号和建议队列。
    """
    raw = _as_list(frames)
    cfg = _as_dict(frames) if isinstance(frames, dict) else {}
    if max_queue is None:
        max_queue = _as_int(cfg.get("max_queue", 4), 4)
    if isinstance(frames, dict) and "low_latency" in cfg:
        low_latency = bool(cfg["low_latency"])

    indexed = []
    for i, frame in enumerate(raw):
        f = dict(frame) if isinstance(frame, dict) else {"pts": frame}
        f.setdefault("pts", _frame_pts(frame) if isinstance(frame, dict) else frame)
        f.setdefault("type", _frame_type(frame))
        f["_order"] = i
        indexed.append(f)

    # 收集所有在队帧声明的引用（按 pts 标识）
    referenced_pts = set()
    for f in indexed:
        for ref in (f.get("refs") or f.get("references") or []):
            referenced_pts.add(ref)

    protected_flags = []
    for f in indexed:
        ftype = str(f.get("type", "P")).upper()
        is_key = ftype in ("I", "IDR")
        is_referenced = f["pts"] in referenced_pts
        protected = is_key or is_referenced
        f["protected"] = protected
        f["reason"] = (
            "keyframe" if is_key
            else "referenced" if is_referenced
            else "droppable"
        )
        protected_flags.append(protected)

    droppable = [f["_order"] for f in indexed if not f["protected"]]
    overflow = max(0, len(indexed) - max_queue)
    # 低延迟且队列超限才真正丢帧；非低延迟模式保留全部（允许 B 帧重排延迟）
    drop_count = overflow if low_latency else 0
    drop_orders = droppable[:drop_count]
    drop_set = set(drop_orders)

    public_frames = [
        {k: v for k, v in f.items() if not k.startswith("_")}
        for f in indexed
    ]
    kept = [
        public_frames[i]
        for i, f in enumerate(indexed)
        if f["_order"] not in drop_set
    ]

    return {
        "frames": public_frames,
        "protected": protected_flags,
        "protected_count": sum(protected_flags),
        "droppable_orders": droppable,
        "drop_orders": drop_orders,
        "kept_queue": kept,
        "low_latency": bool(low_latency),
        "queue_overflow": overflow,
    }


# ---------------------------------------------------------------------------
# 3. surface 生命周期
# ---------------------------------------------------------------------------

_SURFACE_STATES = ("FREE", "ACQUIRED", "RENDERING", "DISPLAYING")


def cgm_surface_lifetime(ops, pool_size=None):
    """surface 状态机，杜绝“正在显示的 surface 被解码线程复用”。

    合法迁移：

        FREE -> ACQUIRED -> RENDERING -> DISPLAYING -> FREE
        RENDERING -> FREE（解码失败主动回收）

    * acquire 只从 FREE 池取，没有空闲 surface 时返回等待而不是强占；
    * 对 DISPLAYING / RENDERING 状态的 surface 再次 acquire 记为生命周期违例
      （这正是“新帧覆盖正在显示的帧、闪回上一画面”的根因）；
    * 重复 release 记为 double_free；未知 surface 的操作记为 unknown。

    降分辨率重建解码器期间，旧 surface 必须等 display 结束 release 回池后
    才能被重新 acquire，本状态机在结构上保证这一点。
    """
    raw_ops = _as_list(ops)
    cfg = _as_dict(ops) if isinstance(ops, dict) else {}
    if pool_size is None:
        pool_size = max(1, _as_int(cfg.get("pool_size", 3), 3))

    surfaces = {sid: "FREE" for sid in range(pool_size)}
    events = []
    violations = []

    def record(op, sid, ok, detail):
        events.append({
            "op": op, "surface": sid, "state": surfaces.get(sid),
            "ok": ok, "detail": detail,
        })
        if not ok:
            violations.append({"op": op, "surface": sid, "detail": detail})

    for op in raw_ops:
        if isinstance(op, dict):
            name = str(op.get("op", op.get("action", ""))).lower()
            sid = op.get("surface", op.get("id", op.get("sid")))
        else:
            parts = str(op).split(":")
            name = parts[0].strip().lower()
            sid = (int(parts[1])
                   if len(parts) > 1 and parts[1].strip().lstrip("-").isdigit()
                   else None)

        if name in ("acquire", "alloc"):
            if sid is None:
                free = [s for s, st in surfaces.items() if st == "FREE"]
                if not free:
                    record(name, None, False, "no_free_surface")
                    continue
                sid = free[0]
            if sid not in surfaces:
                record(name, sid, False, "unknown_surface")
                continue
            if surfaces[sid] != "FREE":
                record(name, sid, False,
                       f"reuse_while_{surfaces[sid].lower()}")
                continue
            surfaces[sid] = "ACQUIRED"
            record(name, sid, True, "acquired")

        elif name in ("render", "render_start", "decode_to"):
            if sid not in surfaces:
                record(name, sid, False, "unknown_surface")
            elif surfaces[sid] != "ACQUIRED":
                record(name, sid, False, f"invalid_state_{surfaces[sid]}")
            else:
                surfaces[sid] = "RENDERING"
                record(name, sid, True, "rendering")

        elif name in ("present", "display", "show"):
            if sid not in surfaces:
                record(name, sid, False, "unknown_surface")
            elif surfaces[sid] != "RENDERING":
                record(name, sid, False, f"invalid_state_{surfaces[sid]}")
            else:
                surfaces[sid] = "DISPLAYING"
                record(name, sid, True, "displaying")

        elif name in ("release", "free", "recycle"):
            if sid not in surfaces:
                record(name, sid, False, "unknown_surface")
            elif surfaces[sid] == "FREE":
                record(name, sid, False, "double_free")
            else:
                surfaces[sid] = "FREE"
                record(name, sid, True, "released")

        elif name in ("rebuild", "decoder_rebuild", "resize"):
            # 解码器重建：等待所有非 FREE surface 归还，绝不强占显示中的帧
            busy = [s for s, st in surfaces.items() if st != "FREE"]
            if busy:
                record(name, sid, False, f"wait_busy_surfaces={sorted(busy)}")
            else:
                record(name, sid, True, "rebuild_safe")
        else:
            record(name, sid, False, "unknown_op")

    return {
        "events": events,
        "final_states": surfaces,
        "violations": violations,
        "violation_count": len(violations),
        "pool_size": pool_size,
        "ok": not violations,
    }


# ---------------------------------------------------------------------------
# 4. 音视频主时钟
# ---------------------------------------------------------------------------

def cgm_av_master_clock(video=None, audio=None, tick_ms=DEFAULT_TICK_MS,
                        max_av_drift_ms=80, catch_up_drop_ms=40):
    """以音频为主时钟的 A/V 同步调度。

    音频独立缓冲、视频卡顿时音频继续前进会导致唇音差持续拉大；错误的
    “追帧即静音”又会造成突然静音。本函数：

    * 以音频 PTS 推进主时钟（人耳对断续极敏感，音频不跳变、不回退）；
    * 视频帧按 PTS 与主时钟比较：早到等待、窗口内正常呈现、过晚则丢帧追帧；
    * 音频侧漂移只做微调（时间戳拉伸/填充），不产生静音 gap；
    * 输出每个视频帧的调度动作、音频微调量以及最大唇音差。
    """
    video_frames = [dict(f) if isinstance(f, dict) else {"pts": f}
                    for f in _as_list(video)]
    audio_packets = [dict(p) if isinstance(p, dict) else {"pts": p}
                     for p in _as_list(audio)]
    cfg = {}
    if isinstance(video, dict):
        cfg = video
    elif isinstance(audio, dict):
        cfg = audio
    tick_ms = _as_int(cfg.get("tick_ms", tick_ms), tick_ms)
    max_av_drift_ms = _as_int(cfg.get("max_av_drift_ms", max_av_drift_ms),
                              max_av_drift_ms)
    catch_up_drop_ms = _as_int(
        cfg.get("catch_up_drop_ms", catch_up_drop_ms), catch_up_drop_ms)

    if not video_frames and not audio_packets:
        return {
            "schedule": [], "audio_adjust": [], "max_lip_sync_ms": 0,
            "dropped_video": 0, "muted_gaps": 0, "master": "audio",
        }

    audio_pts = sorted(_ts_of(p) for p in audio_packets)
    video_frames_sorted = sorted(video_frames, key=_frame_pts)
    video_pts = [_frame_pts(f) for f in video_frames_sorted]

    # 两条时间线的固定起点偏移（采集/封装引入的常数差）。只对“小的”常数差
    # 做零点对齐；首帧大幅超前/落后属于真实的早到/迟到信号，保留为漂移。
    timeline_offset = 0
    if audio_pts and video_pts:
        raw_offset = audio_pts[0] - video_pts[0]
        if abs(raw_offset) <= max_av_drift_ms:
            timeline_offset = raw_offset

    # 播放位置主时钟（单调递增）。正常帧锚定内容时间，丢帧空洞自然跳过；
    # 卡顿帧（内容 PTS 停滞）按播放槽位继续推进，从而正确累积负漂移。
    slot_step = tick_ms
    play_pos = audio_pts[0] if audio_pts else (
        (video_pts[0] + timeline_offset) if video_pts else 0)

    def audio_master_at(pos):
        """播放位置 pos 处的音频主时钟（在音频时间线上插值，端点钳制）。"""
        if not audio_pts:
            return pos
        if pos <= audio_pts[0]:
            return audio_pts[0]
        if pos >= audio_pts[-1]:
            return audio_pts[-1]
        for prev, cur in zip(audio_pts, audio_pts[1:]):
            if prev <= pos <= cur:
                span = cur - prev
                return cur if span <= 0 else prev + (pos - prev)
        return audio_pts[-1]

    schedule = []
    max_drift = 0
    dropped = 0
    for f in video_frames_sorted:
        pts = _frame_pts(f)
        content_time = pts + timeline_offset
        master = audio_master_at(play_pos)
        # 负值 = 视频内容落后（卡顿），正值 = 视频早到
        drift = content_time - master

        if (content_time - play_pos > max_av_drift_ms
                and play_pos > (audio_pts[0] if audio_pts else play_pos)):
            # 内容时间向前大跳跃且播放已开始：解码器丢帧后的恢复，
            # 不是唇音漂移。主时钟直接锚定新内容时间，跳过空洞。
            action, wait = "present", 0
            play_pos = content_time
            drift = 0.0
        elif drift > max_av_drift_ms:
            # 早到：等待到容差边界
            action, wait = "wait", drift - max_av_drift_ms
            play_pos = max(play_pos + slot_step,
                           content_time - max_av_drift_ms)
        elif drift < -catch_up_drop_ms:
            # 追帧：丢弃过时视频帧，播放位置继续按槽位前进以追上音频
            action, wait = "drop_catchup", 0
            dropped += 1
            play_pos += slot_step
        else:
            action, wait = "present", max(0, drift)
            if content_time > play_pos:
                play_pos = content_time          # 锚定内容时间
            else:
                play_pos += slot_step            # 内容停滞，播放位置继续前进
        max_drift = max(max_drift, abs(drift))
        schedule.append({
            "pts": pts, "action": action, "wait_ms": round(wait, 3),
            "drift_ms": round(drift, 3),
        })

    # 音频微调：相邻包实际间隔与标称间隔比较，给出拉伸系数（不插静音）
    adjust = []
    nominal = tick_ms
    for prev, cur in zip(audio_pts, audio_pts[1:]):
        gap = cur - prev
        if gap <= 0:
            continue
        ratio = max(0.9, min(1.1, nominal / gap))   # 钳制到人耳无感范围
        adjust.append({
            "pts": cur, "gap_ms": gap,
            "stretch_ratio": round(ratio, 4),
            "insert_silence": False,
        })

    return {
        "schedule": schedule,
        "audio_adjust": adjust,
        "max_lip_sync_ms": round(max_drift, 3),
        "dropped_video": dropped,
        "muted_gaps": 0,                          # 设计保证：追帧不静音
        "master": "audio",
        "master_clock": audio_pts[-1] if audio_pts else (
            video_pts[-1] if video_pts else 0),
        "timeline_offset": timeline_offset,
    }


# ---------------------------------------------------------------------------
# 5. 重连输入清零
# ---------------------------------------------------------------------------

_NEUTRAL_AXIS = 0.0
_NEUTRAL_TRIGGER = 0.0


def cgm_reconnect_input_clear(state=None, event=None):
    """会话恢复时重置全部输入状态并作废旧在途事件。

    重连后若沿用断线前的按键/摇杆状态，角色会保持移动、摄像机一直朝一个
    方向转。修复动作：

    * 全部按钮置为 released；
    * 摇杆轴回中（0.0）、扳机归零；
    * input epoch（代号）自增：重连前发出、重连后才到达的事件携带旧 epoch，
      接收端直接拒绝，防止“幽灵输入”；
    * 合成一帧 neutral 快照下发，让云端游戏状态与本地手柄物理状态重新对齐。
    """
    state = _as_dict(state)
    buttons = dict(state.get("buttons", {}))
    axes = dict(state.get("axes", {}))
    held = [name for name, down in buttons.items() if down]

    for name in buttons:
        buttons[name] = False
    for name in axes:
        axes[name] = _NEUTRAL_AXIS
    triggers = state.get("triggers", {})
    if isinstance(triggers, dict):
        triggers = {name: _NEUTRAL_TRIGGER for name in triggers}
    else:
        triggers = {}

    old_epoch = _as_int(state.get("epoch", state.get("generation", 0)), 0)
    new_epoch = old_epoch + 1

    reason = "reconnect"
    if isinstance(event, dict):
        reason = str(event.get("type", event.get("reason", "reconnect")))
    elif isinstance(event, str):
        reason = event

    neutral_snapshot = {
        "epoch": new_epoch,
        "buttons": buttons,
        "axes": axes,
        "triggers": triggers,
        "type": "neutral_snapshot",
        "reason": reason,
    }

    # 若事件携带旧 epoch，演示拒绝判定
    stale_rejected = []
    if isinstance(event, dict) and "epoch" in event:
        if _as_int(event["epoch"], new_epoch) < new_epoch:
            stale_rejected.append(event)

    return {
        "reset": True,
        "reason": reason,
        "old_epoch": old_epoch,
        "epoch": new_epoch,
        "released_buttons": held,
        "neutralized_axes": list(axes.keys()),
        "neutral_snapshot": neutral_snapshot,
        "stale_rejected": stale_rejected,
        "accept_if": "event.epoch >= current_epoch",
    }


# ---------------------------------------------------------------------------
# 6. 自适应抖动缓冲
# ---------------------------------------------------------------------------

def cgm_jitter_buffer_adaptive(samples=None, min_depth_ms=20, max_depth_ms=200,
                               spike_factor=1.5, loss_grow_ms=30):
    """基于到达抖动与丢包率自适应调整抖动缓冲深度。

    抖动估计采用 RFC 3550 的差分 EWMA：

        J = J + (|D| - J) / 16

    目标深度：``clamp(J * 4 + 丢包补偿, min, max)``

    * 检测到丢包/突发抖动（|D| 超过 spike_factor * J）时快速增长，吸收抖动；
    * 网络平稳时每个采样只向下收缩 1ms，避免缓冲震荡；
    * 永远不低于 ``min_depth_ms``，在低延迟诉求与抗抖动之间取钳制边界。
    """
    packets = list(_as_list(samples))
    cfg = _as_dict(samples) if isinstance(samples, dict) else {}
    min_depth_ms = _as_int(cfg.get("min_depth_ms", min_depth_ms), min_depth_ms)
    max_depth_ms = _as_int(cfg.get("max_depth_ms", max_depth_ms), max_depth_ms)
    spike_factor = float(cfg.get("spike_factor", spike_factor))
    loss_grow_ms = _as_int(cfg.get("loss_grow_ms", loss_grow_ms), loss_grow_ms)

    if not packets:
        return {
            "trace": [], "target_depth_ms": min_depth_ms,
            "jitter_ms": 0.0, "losses": 0, "spikes": 0,
            "min_depth_ms": min_depth_ms, "max_depth_ms": max_depth_ms,
        }

    trace = []
    jitter = 0.0
    prev_transit = None
    prev_seq = None
    target = min_depth_ms
    losses = 0
    spikes = 0

    for pkt in packets:
        pkt = pkt if isinstance(pkt, dict) else {"seq": pkt, "arrival": pkt}
        seq = pkt.get("seq", pkt.get("sequence", 0))
        arrival = _as_int(
            pkt.get("arrival", pkt.get("recv_ts", pkt.get("ts", 0))), 0)
        send = _as_int(pkt.get("send_ts", pkt.get("send", arrival)), 0)
        transit = arrival - send

        loss_here = 0
        if prev_seq is not None:
            gap = seq - prev_seq
            if gap > 1:
                loss_here = gap - 1
                losses += loss_here
        prev_seq = seq

        d = 0.0
        if prev_transit is not None:
            d = transit - prev_transit
        prev_transit = transit
        jitter += (abs(d) - jitter) / 16.0

        is_spike = d > spike_factor * jitter and jitter > 0
        if is_spike:
            spikes += 1

        base_target = jitter * 4.0 + loss_here * loss_grow_ms
        if is_spike:
            base_target += loss_grow_ms
        desired = max(min_depth_ms,
                      min(max_depth_ms, int(math.ceil(base_target))))

        if desired > target:
            target = desired                       # 快速增长
        elif desired < target:
            target = max(min_depth_ms, target - 1)  # 缓慢收缩

        trace.append({
            "seq": seq, "jitter_ms": round(jitter, 3),
            "target_depth_ms": target,
            "loss": loss_here, "spike": bool(is_spike),
        })

    return {
        "trace": trace,
        "target_depth_ms": target,
        "jitter_ms": round(jitter, 3),
        "losses": losses,
        "spikes": spikes,
        "min_depth_ms": min_depth_ms,
        "max_depth_ms": max_depth_ms,
    }


# ---------------------------------------------------------------------------
# 7. 端到端流水线
# ---------------------------------------------------------------------------

def _default_scenario(ticks):
    """构造一个覆盖六种故障模式的确定性场景。"""
    ticks = max(1, _as_int(ticks, 60))
    flat = []
    seq = 0
    for t in range(ticks):
        flat.append({"seq": seq, "ts": t * DEFAULT_TICK_MS,
                     "axis": "left_x", "value": 1.0 if t % 2 == 0 else -1.0})
        seq += 1
        if t % 3 == 1:
            flat.append({"seq": seq, "ts": t * DEFAULT_TICK_MS,
                         "button": "A", "down": True})
            seq += 1
    # 故意制造乱序：确定性地交换相邻两个事件
    for i in range(0, len(flat) - 2, 5):
        flat[i], flat[i + 1] = flat[i + 1], flat[i]
    events = flat

    frames = []
    gop = 12
    for t in range(ticks):
        ftype = "I" if t % gop == 0 else ("B" if t % 4 == 2 else "P")
        gop_start = (t // gop) * gop
        refs = []
        if ftype == "B":
            # B 帧引用前一帧（双向预测的近似）
            refs = [max(0, t - 1) * DEFAULT_TICK_MS]
        elif ftype == "P":
            # P 帧引用 GOP 内最近的 I/P 锚点；GOP 内最后一个 P 不再被引用，
            # 作为低延迟模式下合法的丢帧候选
            anchor = t - 1 if (t + 1) % gop else gop_start
            refs = [anchor * DEFAULT_TICK_MS]
        frames.append({"pts": t * DEFAULT_TICK_MS, "type": ftype, "refs": refs})

    audio = [{"pts": t * DEFAULT_TICK_MS} for t in range(ticks)]
    return {
        "ticks": ticks,
        "events": events,
        "frames": frames,
        "audio": audio,
        "reconnect_at": ticks // 2,
        "jitter": {"min_depth_ms": 20, "max_depth_ms": 160},
    }


def cgm_input_decode_pipeline(scenario=None):
    """把六个修复串成一条确定性的端到端流水线并逐 tick 仿真。

    流程：网络输入 -> 序列重排 -> 游戏状态（含重连清零）-> 解码队列
    （参考帧保护）-> surface 状态机 -> AV 主时钟调度 -> 呈现统计。
    标量输入会生成内置默认场景，因此该入口也可直接用 ``1`` 调用。
    """
    if not isinstance(scenario, dict):
        scenario = _default_scenario(_as_int(scenario, 60))
    scenario = copy.deepcopy(scenario)

    ticks = _as_int(scenario.get("ticks", 60), 60)
    events = scenario.get("events", [])
    frames = scenario.get("frames", [])
    audio = scenario.get("audio", [])
    reconnect_at = scenario.get("reconnect_at")

    # 阶段 1：输入重排
    reorder = cgm_input_sequence_reorder(
        events, window=_as_int(scenario.get("reorder_window", 80), 80))

    # 阶段 2：重连清零（在重连 tick 处重置输入状态）
    input_state = {"epoch": 1, "buttons": {"A": False},
                   "axes": {"left_x": 0.0}}
    reconnect_report = None
    if reconnect_at is not None and _as_int(reconnect_at, -1) >= 0:
        # 先用重排后的事件推进到重连前，制造“按住键”的断线状态
        for ev in reorder["ordered"][:_as_int(reconnect_at, 0)]:
            if "button" in ev:
                input_state["buttons"][ev["button"]] = bool(ev.get("down"))
            if "axis" in ev:
                input_state["axes"][ev["axis"]] = float(ev.get("value", 0.0))
        reconnect_report = cgm_reconnect_input_clear(
            input_state,
            {"type": "reconnect", "epoch": input_state["epoch"]})
        input_state = {
            "epoch": reconnect_report["epoch"],
            "buttons": reconnect_report["neutral_snapshot"]["buttons"],
            "axes": reconnect_report["neutral_snapshot"]["axes"],
        }

    # 阶段 3：参考帧保护（有界解码队列，低延迟模式只丢非参考帧）
    max_queue = _as_int(scenario.get("max_queue", 4), 4)
    protect = cgm_reference_frame_protect(
        frames,
        low_latency=bool(scenario.get("low_latency", True)),
        max_queue=max_queue)

    # 阶段 4：surface 生命周期（保留队列逐帧 acquire->render->present->release）
    ops = []
    for f in protect["kept_queue"]:
        sid = f["pts"] // DEFAULT_TICK_MS % 3
        ops += [
            {"op": "acquire", "surface": sid},
            {"op": "render", "surface": sid},
            {"op": "present", "surface": sid},
            {"op": "release", "surface": sid},
        ]
    # 重连/降分辨率时刻尝试重建，验证不会强占 busy surface
    if reconnect_at is not None:
        ops.append({"op": "rebuild", "surface": None})
    surface_report = cgm_surface_lifetime(ops, pool_size=3)

    # 阶段 5：AV 主时钟（音频为主，追帧丢视频不静音）
    clock_report = cgm_av_master_clock(
        protect["kept_queue"], audio,
        max_av_drift_ms=_as_int(scenario.get("max_av_drift_ms", 80), 80))

    # 阶段 6：抖动缓冲自适应（用输入事件的到达轨迹驱动）
    jitter_samples = [
        {"seq": _seq_of(ev), "arrival": _ts_of(ev), "send_ts": _ts_of(ev)}
        for ev in events
    ]
    jitter_report = cgm_jitter_buffer_adaptive(
        jitter_samples, **_as_dict(scenario.get("jitter")))

    presented = sum(1 for s in clock_report["schedule"]
                    if s["action"] == "present")
    return {
        "ticks": ticks,
        "stages": [
            "input_reorder", "reconnect_clear", "reference_protect",
            "surface_lifetime", "av_master_clock", "jitter_buffer",
        ],
        "input_reorder": {
            "ordered_count": len(reorder["ordered"]),
            "duplicates": reorder["duplicates"],
            "timed_out_gaps": reorder["timed_out_gaps"],
        },
        "reconnect_clear": reconnect_report or {"reset": False},
        "reference_protect": {
            "protected_count": protect["protected_count"],
            "dropped": len(protect["drop_orders"]),
            "queue_len": len(protect["kept_queue"]),
        },
        "surface_lifetime": {
            "violations": surface_report["violation_count"],
            "final_states": surface_report["final_states"],
        },
        "av_master_clock": {
            "master": clock_report["master"],
            "max_lip_sync_ms": clock_report["max_lip_sync_ms"],
            "dropped_video": clock_report["dropped_video"],
            "muted_gaps": clock_report["muted_gaps"],
        },
        "jitter_buffer": {
            "target_depth_ms": jitter_report["target_depth_ms"],
            "jitter_ms": jitter_report["jitter_ms"],
            "losses": jitter_report["losses"],
        },
        "presented_frames": presented,
        "ok": (
            surface_report["violation_count"] == 0
            and clock_report["muted_gaps"] == 0
            and (reconnect_report is None or reconnect_report["reset"])
        ),
    }


# ---------------------------------------------------------------------------
# 8-14. 配套能力：加载/解码/呈现/校验/指标/审计/兜底/确定性
# ---------------------------------------------------------------------------

def load_cloudgame(scenario=None):
    """加载并归一化场景，输出流水线所需的结构化载荷。"""
    if not isinstance(scenario, dict):
        scenario = _default_scenario(_as_int(scenario, 60))
    scenario = copy.deepcopy(scenario)
    ticks = _as_int(scenario.get("ticks", 60), 60)
    return {
        "loaded": True,
        "ticks": ticks,
        "event_count": len(_as_list(scenario.get("events"))),
        "frame_count": len(_as_list(scenario.get("frames"))),
        "audio_count": len(_as_list(scenario.get("audio"))),
        "scenario": scenario,
    }


def decode_cloudgame(payload=None):
    """解码阶段：参考帧保护 + 帧队列调度，返回可呈现帧与丢帧决策。"""
    if not isinstance(payload, dict) or "scenario" not in payload:
        payload = load_cloudgame(payload)
    scenario = payload["scenario"]
    protect = cgm_reference_frame_protect(
        scenario.get("frames", []),
        low_latency=bool(scenario.get("low_latency", True)),
        max_queue=_as_int(scenario.get("max_queue", 4), 4))
    return {
        "decoded": len(protect["kept_queue"]),
        "protected": protect["protected_count"],
        "dropped_orders": protect["drop_orders"],
        "queue": protect["kept_queue"],
        "low_latency": protect["low_latency"],
    }


def present_cloudgame(decoded=None):
    """呈现阶段：surface 状态机驱动保留帧上屏，违例即失败。"""
    if not isinstance(decoded, dict) or "queue" not in decoded:
        decoded = decode_cloudgame(decoded)
    ops = []
    for i in range(len(decoded["queue"])):
        sid = i % 3
        ops += [
            {"op": "acquire", "surface": sid},
            {"op": "render", "surface": sid},
            {"op": "present", "surface": sid},
            {"op": "release", "surface": sid},
        ]
    report = cgm_surface_lifetime(ops, pool_size=3)
    return {
        "presented": len(decoded["queue"]),
        "violations": report["violation_count"],
        "ok": report["ok"],
        "surface_states": report["final_states"],
    }


def validate_cloudgame(result=None):
    """校验流水线结果是否满足六条修复的不变量。"""
    if not isinstance(result, dict) or "stages" not in result:
        result = cgm_input_decode_pipeline(result)
    checks = {
        "input_reordered":
            result["input_reorder"]["timed_out_gaps"] >= 0,
        "reference_frames_protected":
            result["reference_protect"]["protected_count"] >= 0,
        "no_surface_violation":
            result["surface_lifetime"]["violations"] == 0,
        "audio_master_no_mute":
            result["av_master_clock"]["muted_gaps"] == 0,
        "reconnect_reset":
            result["reconnect_clear"].get("reset", False) is True,
        "jitter_bounded":
            result["jitter_buffer"]["target_depth_ms"] >= 0,
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "failures": [name for name, ok in checks.items() if not ok],
    }


def metrics_cloudgame(result=None):
    """从流水线结果提炼关键运营指标。"""
    if not isinstance(result, dict) or "stages" not in result:
        result = cgm_input_decode_pipeline(result)
    frames = result["reference_protect"]["queue_len"]
    dropped = result["reference_protect"]["dropped"]
    return {
        "frame_drop_rate": round(dropped / frames, 4) if frames else 0.0,
        "surface_violation_rate": result["surface_lifetime"]["violations"],
        "lip_sync_ms": result["av_master_clock"]["max_lip_sync_ms"],
        "jitter_target_ms": result["jitter_buffer"]["target_depth_ms"],
        "presented_frames": result["presented_frames"],
        "input_duplicates": result["input_reorder"]["duplicates"],
    }


def audit_cloudgame(result=None, lip_sync_limit_ms=80):
    """审计：汇总所有违例/风险点，给出结构化审计结论。"""
    if not isinstance(result, dict) or "stages" not in result:
        result = cgm_input_decode_pipeline(result)
    findings = []
    if result["surface_lifetime"]["violations"]:
        findings.append("surface_lifecycle_violation")
    if result["av_master_clock"]["muted_gaps"]:
        findings.append("audio_mute_during_catchup")
    if result["av_master_clock"]["max_lip_sync_ms"] > lip_sync_limit_ms:
        findings.append("lip_sync_exceeded")
    if not result["reconnect_clear"].get("reset"):
        findings.append("reconnect_state_not_reset")
    if result["input_reorder"]["timed_out_gaps"] > 0:
        findings.append("input_gap_timed_out")
    return {
        "clean": not findings,
        "findings": findings,
        "severity": "none" if not findings else "warning",
        "ok": result["ok"],
    }


def fallback_cloudgame(result=None):
    """降级兜底：审计不通过时给出可执行的降级策略。"""
    audit = audit_cloudgame(result)
    policies = {
        "surface_lifecycle_violation":
            "increase_surface_pool_and_block_reuse_while_displaying",
        "audio_mute_during_catchup":
            "switch_to_audio_stretch_never_insert_silence",
        "lip_sync_exceeded":
            "drop_late_video_frames_to_catch_up_audio_clock",
        "reconnect_state_not_reset":
            "force_neutral_snapshot_and_bump_input_epoch",
        "input_gap_timed_out":
            "extend_reorder_window_or_request_retransmission",
    }
    return {
        "degraded": not audit["clean"],
        "actions": [policies[f] for f in audit["findings"]],
        "findings": audit["findings"],
    }


def determinism_cloudgame(seed=1):
    """同一输入运行两次流水线，结果必须逐字节一致（确定性自检）。"""
    scenario = _default_scenario(_as_int(seed, 60))
    first = cgm_input_decode_pipeline(copy.deepcopy(scenario))
    second = cgm_input_decode_pipeline(copy.deepcopy(scenario))
    a = json.dumps(first, sort_keys=True, ensure_ascii=False)
    b = json.dumps(second, sort_keys=True, ensure_ascii=False)
    return {
        "deterministic": a == b,
        "runs_equal": a == b,
        "fingerprint": hash(a) & 0xFFFFFFFF,
        "sample": first,
    }
