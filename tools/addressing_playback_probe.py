"""寻址卡（标彰 PXIED01GXZ）播放方式探针：为什么 v3 写的序列启动后只播一次，而厂家上位机的无限循环。

只用 v3 自己的驱动（不启动应用），按上位机的方式开卡（不 All off），在接波导 AOD 的那一路（默认 AWG1 = DAC2）
依次跑一组变体；每种写卡后请你看示波器，启动后回答“一次 / 循环”，结束时 All off。最后打印结果表与结论，写一个 json。

第二轮（默认，``--round 2``）：数据差异。第一轮实测（2026-12-03，AWG1）V0/V5/V1/V3/V4 全部只播一次、V2 没有输出，
调用顺序不是原因，差别在写进卡的数据。每种都从 D0（= V0）出发只改一处：

  D0  对照：v3 现在的写卡（= 第一轮 V0）
  D1  被测分量的 idle（ssb_param_set 的初始幅度）= 斜坡顶点幅度（实验室表在启用的行上初始幅度非零，如 865）
  D2  被测这一路只写被测分量的 ssb_param_set / ra_param_set（上位机只写表里有的行；v3 写满 64 个）
  D3  不补末尾全零段（序列停在斜坡顶点）
  D4  另一路也写同样的段数（awg_sequency_num_set(另一路, N−1)；0x12C 两路各占 16 位，未写的那一路是 0）
  D7  斜坡拉长到与实验室表同样的 501 段（500 段斜坡 + 全零段）
  D5  实验室厂家表原样上卡：hardware_config_10.csv（49 行、501 段 × 1000 ns），按上位机逐行写（只写表里的行，
      初始幅度、组数、序列号、逐段幅度与相位照表；段数 N−1 = 500、段时长 250 tick），另一路不写
  （D6“D5 改写到 AWG1”省掉：厂家表没有路的列，D5 本来就写在被测那一路。）

第一轮（``--round 1``）：调用顺序差异，V0、V5（All off 之后的 V0）、V1（写前 ra_stop + awg_rst）、
V2（开卡后 PC_Reset：实测之后卡没有输出）、V3（开卡后 setParams）、V4（ra_runDouble 启动）。

用法（先关闭 v3 应用，或在设备管理器里关掉这块卡：探针独占这块卡）：

  双击 bin\\scripts\\addressing_playback_probe.bat（一键运行，无需参数，跑第二轮）。

  DLL 用设备自己的 vendor 文件夹里的 pxie.dll（与 v3 扫描同一个），--dll 可另给；Card_Find 只找到一块卡就用它，
  找到多块时列出总线号请你选（--card 0x130000 可直接指定）。结果写到 <仓库>\\workspace\\addressing_probe\\。
  --simulate 用虚拟卡跑一遍（不碰硬件）；--answers 1,2,1,1,1,1,2 按顺序自动回答（1 = 一次，2 = 循环，0 = 看不清）。
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
from dataclasses import replace
import json
import pathlib
import sys
import time
from typing import Callable, Iterator, Sequence

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "science" / "src"))

from zlc_atom.devices.addressing import AddressingCard  # noqa: E402
from zlc_atom.devices.addressing.backend import card_id_text, checked  # noqa: E402
from zlc_atom.devices.addressing.card import CLOCK_MODES  # noqa: E402
from zlc_atom.devices.addressing.compile import compile_card  # noqa: E402
from zlc_atom.devices.addressing.config import CHANNELS, AwgConfig, CardConfig, Gate, Shape, Tone  # noqa: E402
from zlc_atom.devices.addressing.vendor_csv import parse_csv  # noqa: E402
from zlc_atom.devices.simulation.addressing import InMemoryPxie  # noqa: E402

#: (编号, 说明, 做法)，按跑的顺序。做法：repeat = 写卡的播放方式；all_off = 写卡前先 All off；pc_reset / set_params =
#: 开卡后多做的一步；both = 用 ra_runDouble 启动。
VARIANTS: tuple[tuple[str, str, dict[str, object]], ...] = (
    ("V0", "上位机流程（v3 现在的开卡与写卡）", {}),
    ("V5", "V0，但写卡前先 All off（应用里 All off 后再 Write）", {"all_off": True}),
    ("V1", "V0 + 写卡前 ra_stop + awg_rst（v3 的 repeat: once）", {"repeat": "once"}),
    ("V2", "V0 + 开卡后 PC_Reset → 参考时钟 → Clock_Sync_End", {"pc_reset": True}),
    ("V3", "V0 + 开卡后 setParams(卡, 0, 0, 0)", {"set_params": True}),
    ("V4", "V0，用 ra_runDouble（两路同时启动）启动", {"both": True}),
)
ANSWERS = {"1": "once", "2": "forever", "0": "unclear"}
WORDS = {"once": "一次", "forever": "循环", "unclear": "看不清"}
#: The ramp: one tone on the output probed, 100 segments of 1000 ns rising to SCALE, then the all-zero segment (101 µs a pass).
SEGMENTS, SEGMENT_NS = 100, 1000
#: Round 2's variants, in the order they run: (name, what differs from D0, the one change).
DATA_VARIANTS: tuple[tuple[str, str, dict[str, object]], ...] = (
    ("D0", "对照：v3 现在的写卡（= 第一轮 V0）", {}),
    ("D1", "被测分量的 idle（ssb_param_set 初始幅度）= 斜坡顶点幅度", {"idle": True}),
    ("D2", "被测这一路只写被测分量（不写其它 63 个分量）", {"only_used": True}),
    ("D3", "不补末尾全零段（序列停在斜坡顶点）", {"no_tail": True}),
    ("D4", "另一路也写同样的段数 awg_sequency_num_set(另一路, N−1)", {"both_counts": True}),
    ("D7", "斜坡 501 段（与实验室表同长：500 段斜坡 + 全零段）", {"long": True}),
    ("D5", "实验室厂家表原样上卡（只写表里的行，照表；另一路不写）", {"table": True}),
)
#: The lab's vendor table D5 writes as the vendor program does (the same file the tests read).
LAB_TABLE = REPOSITORY / "crates" / "zlc-plugin-host" / "tests" / "addressing_hardware_config_10.csv"
#: Its segment length (the lab's 1000 ns, 250 ticks).
LAB_TABLE_SEGMENT_NS = 1000


class ProbeCard(AddressingCard):
    """The card opened as the vendor program opens it: nothing written back, nothing switched off at the open."""

    def _restore(self) -> None:
        pass


class ProbePxie(InMemoryPxie):
    """The virtual card, with the two exports v3 no longer calls (the probe's V2 and V3 call them)."""

    def PC_Reset(self, card_id: int) -> int:
        return self._answer("PC_Reset", card_id)

    def setParams(self, card_id: int, ssb_mode: int, amp_mode: int, a_shift: int) -> int:
        return self._answer("setParams", card_id, ssb_mode, amp_mode, a_shift)


def extra_call(backend: object, card_id: int, name: str, *args: int) -> None:
    """One export v3's driver does not declare (PC_Reset, setParams), called as the vendor's DLL takes it."""

    if hasattr(backend, name):
        code = getattr(backend, name)(card_id, *args)
    else:
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import DLL_LOCK

        function = getattr(backend._dll._dll, name)  # the loaded pxie.dll under the driver's one-call-at-a-time lock
        function.restype, function.argtypes = ctypes.c_int, (ctypes.c_int,) * (1 + len(args))
        with DLL_LOCK:
            code = function(card_id, *args)
    checked(name, int(code))


def output_words(awg: int) -> tuple[str, str, str]:
    """The output's name, its RF connector and its start-flag output (vendor manual §2: DAC1/DO0 = AWG0, DAC2/DO1 = AWG1)."""

    return f"AWG{awg}", f"DAC{awg + 1}", f"DO{awg}"


def ramp_config(frequency_hz: int, scale: int, awg: int, segments: int = SEGMENTS) -> CardConfig:
    ramp = Shape("probe ramp", tuple((k + 1) / segments for k in range(segments)), SEGMENT_NS)
    probed = AwgConfig(awg, (Tone(0, frequency_hz, 0, 0, "probe"),), (Gate((0,), ramp.name, scale),))
    return CardConfig(tuple(probed if number == awg else AwgConfig(number) for number in (0, 1)), (ramp,))


def choose_card(backend: object, wanted: str | None, ask: Callable[[str], str] = input) -> int:
    code, found = backend.Card_Find()
    if code < 0:
        checked("Card_Find", int(code))
    if wanted:
        card_id = int(wanted, 0)
        if card_id not in found:
            raise SystemExit(f"卡 {card_id_text(card_id)} 不在 Card_Find 找到的卡中：{', '.join(map(card_id_text, found)) or '没有卡'}")
        return card_id
    if len(found) == 1:
        return found[0]
    if not found:
        raise SystemExit("Card_Find 找到 0 块卡：检查驱动与插槽")
    # Card_Find lists every Biaozhang card behind the transfer card: the operator names the one driving the waveguides.
    print(f"Card_Find 找到 {len(found)} 块卡：")
    for number, card in enumerate(found, 1):
        print(f"  {number}. {card_id_text(card)}（PCI 总线 {card >> 16}）")
    while True:
        picked = ask(f"接波导 AOD 的是哪一块？输入编号 1–{len(found)}：").strip()
        if picked.isdigit() and 1 <= int(picked) <= len(found):
            return found[int(picked) - 1]
        print("请输入列表里的编号。")


def run(backend: object, card_id: int, config_for: Callable[[str], CardConfig], answer: Callable[[str], str],
        say: Callable[[str], None], wait: Callable[[float], None] = time.sleep, awg: int = 1) -> list[dict[str, object]]:
    """Every variant on the card in turn: open, its extra step, write, start, ask, all off, close."""

    output, dac, flag = output_words(awg)
    results = []
    for name, description, how in VARIANTS:
        say(f"\n======== {name}：{description} ========")
        card = ProbeCard(backend, card_id=card_id, wait=wait, identity="playback-probe")
        steps: list[str] = []
        try:
            card.open()
            if how.get("pc_reset"):
                extra_call(backend, card_id, "PC_Reset")
                checked("ClockCard_REFCLK_Freq", backend.ClockCard_REFCLK_Freq(card_id, card.clock_mhz))
                wait(0.001)
                checked("ClockCard_REFCLK_Mode", backend.ClockCard_REFCLK_Mode(card_id, CLOCK_MODES[card.clock_mode]))
                checked("Clock_Sync_End", backend.Clock_Sync_End(card_id))
                steps.append("PC_Reset -> ClockCard_REFCLK_Freq -> ClockCard_REFCLK_Mode -> Clock_Sync_End after the open")
            if how.get("set_params"):
                extra_call(backend, card_id, "setParams", 0, 0, 0)
                steps.append("setParams(card, 0, 0, 0) after the open")
            if how.get("all_off"):
                card.all_off()
                steps.append("All off (ra_stop, awg_rst, sequences cleared, amplitudes 0, ssb_param_init, ssb_run) before writing")
            repeat = str(how.get("repeat", "forever"))
            card.write(config_for(repeat), keep=False)
            if repeat == "once":
                steps.append(f"ra_stop + awg_rst on {output} before writing it")
            answer(f"已写卡，{output} ({dac}) 等待启动。\n"
                   f"  示波器：接 {output} 的 RF 输出（{dac}），或前面板 {flag}（{output} 的序列开始标志）；\n"
                   f"  触发源选 {flag} 上升沿（或 RF），时基约 20 µs/格，触发方式选「正常」。\n"
                   f"  准备好后按回车，脚本启动输出。")
            if how.get("both"):
                card.trigger_both()
                steps.append("started with ra_runDouble")
            else:
                card.trigger_once(awg)
                steps.append(f"started with ra_run({output})")
            reply = ""
            while reply not in ANSWERS:
                reply = answer(f"已启动。看示波器：一段约 {SEGMENTS * SEGMENT_NS // 1000} µs 由低到高的斜坡，之后约 1 µs 为零。\n"
                               f"  只出现一次（之后再无信号，屏幕停在那一次）→ 输入 1\n"
                               f"  每约 {(SEGMENTS + 1) * SEGMENT_NS // 1000} µs 重复一次（屏幕一直刷新）→ 输入 2\n"
                               f"  看不到信号或不确定 → 输入 0\n  你的答案：").strip()
            result = ANSWERS[reply]
            say(f"{name}：{WORDS[result]}")
            results.append({"variant": name, "description": description, "steps": steps, "answer": result})
        finally:
            try:
                if card.opened:
                    card.all_off()
            finally:
                card.close()
    return results


# ------------------------------------------------------------------ round 2: what is written
#: One output's writes: rows of (channel, frequency, idle, phase, ra_en, ids, amplitudes, phases) in the order written,
#: and its awg_sequency_num_set value (None: not called).
Rows = list[tuple[int, int, int, int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]]


def v3_plan(config: CardConfig) -> tuple[dict[int, tuple[Rows, int | None]], int]:
    """What AddressingCard.write writes for ``config`` (forever), as data: per output its rows and segment count,
    and the card's segment length in ticks.  write_plan(v3_plan(c)) makes the same calls as AddressingCard.write(c)."""

    plan: dict[int, tuple[Rows, int | None]] = {}
    compiled = compile_card(config, CHANNELS)
    for awg in compiled:
        tones = {tone.index: tone for tone in awg.tones}
        rows: Rows = []
        for channel in range(CHANNELS):
            tone = tones.get(channel)
            amplitudes, phases = awg.sequences.get(channel, ((), ()))
            rows.append((channel, *((tone.frequency_hz, tone.idle, tone.phase) if tone else (0, 0, 0)),
                         1 if amplitudes else 0, tuple(range(len(amplitudes))), tuple(amplitudes), tuple(phases)))
        plan[awg.awg] = (rows, awg.segment_count - 1 if awg.sequences else None)
    return plan, max(awg.segment_ticks for awg in compiled)


def table_plan(data: bytes, awg: int, segment_ns: int) -> tuple[dict[int, tuple[Rows, int | None]], int]:
    """The lab's vendor table as the vendor program writes it: its rows only, as written; the segments played are the
    shortest nonzero group count (the vendor program clamps to it), minus one."""

    rows, _layout = parse_csv(data)
    plan_rows: Rows = [(row.index, row.frequency_hz, row.amplitude, row.phase, row.enabled, tuple(row.ids),
                        tuple(row.amplitudes), tuple(row.phases)) for row in rows]
    counts = [len(row.ids) for row in rows if row.ids]
    return {awg: (plan_rows, min(counts) - 1 if counts else None)}, segment_ns // 4


def changed_plan(how: dict[str, object], awg: int, frequency_hz: int, scale: int, table: pathlib.Path
                 ) -> tuple[dict[int, tuple[Rows, int | None]], int]:
    """D0's writes with the variant's one change."""

    if how.get("table"):
        return table_plan(table.read_bytes(), awg, LAB_TABLE_SEGMENT_NS)
    plan, ticks = v3_plan(ramp_config(frequency_hz, scale, awg, 500 if how.get("long") else SEGMENTS))
    rows, count = plan[awg]
    probed = rows[0]  # the probed tone is tone 0
    if how.get("idle"):
        rows[0] = (*probed[:2], scale, *probed[3:])
    if how.get("only_used"):
        rows = [rows[0]]
    if how.get("no_tail"):
        channel, frequency, idle, phase, enabled, ids, amplitudes, phases = rows[0]
        assert amplitudes[-1] == 0, "the compiler's last segment is the all-zero one"
        rows[0] = (channel, frequency, idle, phase, enabled, ids[:-1], amplitudes[:-1], phases[:-1])
        count -= 1
    plan[awg] = (rows, count)
    if how.get("both_counts"):
        other = 1 - awg
        plan[other] = (plan[other][0], count)
    return plan, ticks


def write_plan(backend: object, card_id: int, plan: dict[int, tuple[Rows, int | None]], ticks: int, time_awg: int = 0) -> None:
    """The writes in AddressingCard.write's order: per output (AWG0 first) every row's ssb_param_set, ssb_param_init and
    ssb_run, every row's ra_param_set, its segment count; then the card's segment length once (``time_awg``: the
    output argument, which the DLL does not read; the vendor program passes its own output, v3 passes 0)."""

    for awg in sorted(plan):
        rows, count = plan[awg]
        for channel, frequency, idle, phase, _enabled, _ids, _amplitudes, _phases in rows:
            checked("ssb_param_set", backend.ssb_param_set(card_id, awg, channel, frequency, idle, phase))
        checked("ssb_param_init", backend.ssb_param_init(card_id, awg))
        checked("ssb_run", backend.ssb_run(card_id, awg))
        for channel, _frequency, _idle, _phase, enabled, ids, amplitudes, phases in rows:
            checked("ra_param_set", backend.ra_param_set(card_id, awg, channel, enabled, len(ids), ids, amplitudes, phases))
        if count is not None:
            checked("awg_sequency_num_set", backend.awg_sequency_num_set(card_id, awg, count))
    if ticks:
        checked("awg_sequency_time_set", backend.awg_sequency_time_set(card_id, time_awg, ticks))


def looks(how: dict[str, object], scale: int) -> tuple[str, str]:
    """What one pass looks like on the scope, and how long it lasts."""

    if how.get("table"):
        return ("实验室表的 6 个分量：约 501 µs 的包络（由低升高再回落，末尾约 1 µs 为零），", "约 501 µs")
    if how.get("long"):
        return ("一段约 500 µs 由低到高的斜坡，之后约 1 µs 为零，", "约 501 µs")
    if how.get("no_tail"):
        return ("一段约 100 µs 由低到高的斜坡（没有末尾的零段：一次的话停在顶点幅度常亮），", "约 100 µs")
    if how.get("idle"):
        return (f"启动前分量以顶点幅度 {scale} 常亮；启动后一段约 100 µs 由低到高的斜坡，之后约 1 µs 为零，", "约 101 µs")
    return ("一段约 100 µs 由低到高的斜坡，之后约 1 µs 为零，", "约 101 µs")


def run_data(backend: object, card_id: int, answer: Callable[[str], str], say: Callable[[str], None],
             wait: Callable[[float], None], awg: int, frequency_hz: int, scale: int, table: pathlib.Path
             ) -> list[dict[str, object]]:
    """Round 2: every data variant in turn: open as the vendor program does, write, start, ask, all off, close."""

    output, dac, flag = output_words(awg)
    results = []
    for name, description, how in DATA_VARIANTS:
        say(f"\n======== {name}：{description} ========")
        card = ProbeCard(backend, card_id=card_id, wait=wait, identity="playback-probe")
        try:
            card.open()
            plan, ticks = changed_plan(how, awg, frequency_hz, scale, table)
            write_plan(backend, card_id, plan, ticks, awg if how.get("table") else 0)
            rows, count = plan[awg]
            pass_words, period = looks(how, scale)
            answer(f"已写卡，{output} ({dac}) 等待启动。\n"
                   f"  示波器：接 {output} 的 RF 输出（{dac}），或前面板 {flag}（{output} 的序列开始标志）；\n"
                   f"  触发源选 {flag} 上升沿（或 RF），时基约 {'100' if period.startswith('约 501') else '20'} µs/格，触发方式选「正常」。\n"
                   f"  准备好后按回车，脚本启动输出。")
            checked("ra_run", backend.ra_run(card_id, awg))
            reply = ""
            while reply not in ANSWERS:
                reply = answer(f"已启动。看示波器：{pass_words}\n"
                               f"  只出现一次（之后不再重复，屏幕停在那一次）→ 输入 1\n"
                               f"  每隔{period}重复一次（屏幕一直刷新）→ 输入 2\n"
                               f"  看不到信号或不确定 → 输入 0\n  你的答案：").strip()
            result = ANSWERS[reply]
            say(f"{name}：{WORDS[result]}")
            results.append({"variant": name, "description": description, "answer": result,
                            "written": {"rows": len(rows), "segments": None if count is None else count + 1,
                                        "segment_ticks": ticks,
                                        "other_output": "not written" if 1 - awg not in plan else
                                        ("segment count written" if plan[1 - awg][1] is not None else "tones off, no count")}})
        finally:
            try:
                if card.opened:
                    card.all_off()
            finally:
                card.close()
    return results


def data_conclusion(results: Sequence[dict[str, object]]) -> str:
    by = {item["variant"]: item["answer"] for item in results}
    if by.get("D0") != "once":
        return (f"D0（对照）这次答的是“{WORDS.get(str(by.get('D0')), by.get('D0'))}”，与第一轮的“一次”不同："
                "先核对接线与触发，再重跑。")
    single = [name for name in ("D1", "D2", "D3", "D4", "D7") if by.get(name) == "forever"]
    if single:
        named = "、".join(f"{name}（{next(d for v, d, _ in DATA_VARIANTS if v == name)}）" for name in single)
        return f"单独改动这一处就从一次变成循环：{named}。"
    if by.get("D5") == "forever":
        return ("没有一处单独改动让它循环，但厂家表原样上卡循环：差别在表的其它内容"
                "（行数与通道、逐段相位、序列号、几个分量同时播放），需再细分。")
    return ("没有一处单独改动让它循环，厂家表原样上卡也只播一次：差别不在写进卡的数据，"
            "需再查上位机做而 v3 没做的事（例如上位机界面里的其它按钮）。")


def conclusion(results: Sequence[dict[str, object]]) -> str:
    by = {item["variant"]: item["answer"] for item in results}
    if by.get("V0") != "forever":
        return (f"V0（上位机流程）答的是“{WORDS.get(str(by.get('V0')), by.get('V0'))}”，不是循环：先查接线与触发；"
                "卡也可能停在探针之前某次 All off 之后的状态，重启机箱后再跑。")
    if by.get("V5") == "once":
        return ("V5 只播一次：All off（含 ra_stop + awg_rst）之后的写卡就只播一次，V1–V4 都在 All off 之后，不能单独归因。"
                "这说明单次来自 ra_stop / awg_rst 留下的状态；应用里 All off 后再 Write 也会只播一次，需另定恢复循环的办法。")
    once = [name for name in ("V1", "V2", "V3", "V4") if by.get(name) == "once"]
    if not once:
        return "没有一种变体只播一次：单次不来自这几步，需要另找。"
    return "只播一次的变体：" + "、".join(f"{name}（{next(d for v, d, _ in VARIANTS if v == name)}）" for name in once)


def results_table(results: Sequence[dict[str, object]]) -> str:
    lines = ["变体  结果    做法", "----  ------  ----"]
    lines += [f"{item['variant']:<4}  {WORDS[str(item['answer'])]:<4}  {item['description']}" for item in results]
    return "\n".join(lines)


def _scripted(answers: Iterator[str]) -> Callable[[str], str]:
    def answer(prompt: str) -> str:
        print(prompt)
        if "你的答案" not in prompt:
            return ""
        reply = next(answers)
        print(reply)
        return reply
    return answer


def main(argv: Sequence[str] | None = None, backend: object | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description="寻址卡播放方式探针：为什么序列只播一次")
    parser.add_argument("--round", type=int, choices=(1, 2), default=2,
                        help="2（默认）：写进卡的数据差异 D0–D7；1：调用顺序差异 V0–V5")
    parser.add_argument("--table", help="D5 原样上卡的厂家表（默认仓库里的实验室表 hardware_config_10.csv）")
    parser.add_argument("--dll", help="寻址版 pxie.dll 的绝对路径（不给：设备 vendor 文件夹里的 pxie.dll，与 v3 扫描同一个）")
    parser.add_argument("--card", help="卡号，如 0x130000（不给：只有一块就用它，多块时列出请你选）")
    parser.add_argument("--awg", type=int, choices=(0, 1), default=1,
                        help="探测哪一路：接波导 AOD 的那一路（实验室是 AWG1 = DAC2，默认 1）")
    parser.add_argument("--freq-mhz", type=float, default=80.0, help="斜坡分量的频率，MHz（默认 80）")
    parser.add_argument("--scale", type=int, default=10000, help="斜坡顶点的幅度码值（默认 10000，满量程 32767）")
    parser.add_argument("--simulate", action="store_true", help="用虚拟卡跑（不碰硬件）")
    parser.add_argument("--answers", help="按顺序自动回答，如 1,2,1,1,1,1,2（1 一次，2 循环，0 看不清）")
    parser.add_argument("--out", help="结果 json 的路径（默认 <仓库>/workspace/addressing_probe/addressing_playback_probe_<时间>.json）")
    args = parser.parse_args(argv)
    simulated = backend is not None or args.simulate
    if backend is None:
        if args.simulate:
            backend = ProbePxie()
        else:
            from zlc_atom.devices.addressing.biaozhang_pxied01 import device_types
            from zlc_atom.devices.addressing.biaozhang_pxied01.driver import PxieLibrary
            from zlc_atom.devices.vendor import resolve_vendor_file

            try:
                dll = args.dll or resolve_vendor_file(device_types.__file__, "pxie.dll",
                                                      what="the addressing build's 64-bit pxie.dll")
            except FileNotFoundError as error:
                raise SystemExit(str(error)) from error
            backend = PxieLibrary(dll)
    card_id = choose_card(backend, args.card) if args.card or not simulated else backend.Card_Find()[1][0]
    answer = _scripted(iter(args.answers.split(","))) if args.answers else input
    frequency_hz, scale = round(args.freq_mhz * 1e6), int(args.scale)
    awg = int(args.awg)
    output, dac, _flag = output_words(awg)
    table = pathlib.Path(args.table) if args.table else LAB_TABLE
    print(f"第 {args.round} 轮；卡 {card_id_text(card_id)}，{backend.description}；斜坡：{output}（{dac}）分量 0，{frequency_hz} Hz，"
          f"{SEGMENTS} 段 × {SEGMENT_NS} ns，顶点幅度 {scale}")

    def config_for(repeat: str) -> CardConfig:
        config = ramp_config(frequency_hz, scale, awg)
        return config.with_awg(replace(config.awgs[awg], repeat=repeat))

    wait = (lambda seconds: None) if simulated else time.sleep
    if args.round == 1:
        results = run(backend, card_id, config_for, answer, print, wait, awg)
        said = conclusion(results)
    else:
        results = run_data(backend, card_id, answer, print, wait, awg, frequency_hz, scale, table)
        said = data_conclusion(results)
    now = _dt.datetime.now()
    document = {"probe": "addressing_playback", "round": args.round, "time": now.isoformat(timespec="seconds"),
                "simulated": simulated, "card": card_id_text(card_id), "driver": backend.description,
                "ramp": {"awg": awg, "tone": 0, "frequency_hz": frequency_hz, "segments": SEGMENTS, "segment_ns": SEGMENT_NS,
                         "scale": scale},
                "results": results, "conclusion": said}
    if args.round == 2:
        document["table"] = {"file": table.name, "segment_ns": LAB_TABLE_SEGMENT_NS}
    out = (pathlib.Path(args.out) if args.out else
           REPOSITORY / "workspace" / "addressing_probe" / f"addressing_playback_probe_{now:%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + results_table(results) + "\n\n" + document["conclusion"] + f"\n\n结果已写入 {out.resolve()}")
    return document


if __name__ == "__main__":
    main()
