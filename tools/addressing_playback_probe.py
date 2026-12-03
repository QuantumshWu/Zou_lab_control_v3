"""寻址卡（标彰 PXIED01GXZ）播放方式探针：哪一步让启动后的序列只播一次。

已知：厂家上位机的流程启动后无限循环；v3 旧流程（每次开卡 PC_Reset + setParams、写卡前 ra_stop + awg_rst）
启动后只播一次。本脚本只用 v3 自己的驱动（不启动应用），在一块卡上依次跑六种变体，每种启动后请你看示波器回答
“一次 / 循环”，最后打印结果表并写一个 json，据此确定 ``repeat: once`` 的实现（card.ONCE_STEPS）。

开卡只做上位机的那几步（不像应用那样在没有保存配置时先 All off）；每种变体结束时 All off（停下输出），
所以 V0 之后的变体都在一次 All off 之后。V5 就是“All off 之后的 V0”，用来看 All off（含 ra_stop + awg_rst）
本身会不会让之后的写卡只播一次：若会，V1–V4 的结果都受它影响，结论只看 V0 与 V5。

  V0  上位机流程（v3 现在的开卡与写卡），本次第一个跑
  V5  All off 之后的 V0（应用里 All off 后再 Write 就是这样）
  V1  V0 + 写卡前 ra_stop + awg_rst（即 v3 的 repeat: once）
  V2  V0 + 开卡后 PC_Reset（再设参考时钟、Clock_Sync_End）
  V3  V0 + 开卡后 setParams(卡, 0, 0, 0)
  V4  V0，但用 ra_runDouble（两路同时启动）启动

用法（先关闭 v3 应用，或在设备管理器里关掉这块卡：探针独占这块卡）：

  双击 bin\\scripts\\addressing_playback_probe.bat（一键运行，无需参数）。

  DLL 用设备自己的 vendor 文件夹里的 pxie.dll（与 v3 扫描同一个），--dll 可另给；Card_Find 只找到一块卡就用它，
  找到多块时列出总线号请你选（--card 0x130000 可直接指定）。结果写到 <仓库>\\workspace\\addressing_probe\\。
  --simulate 用虚拟卡跑一遍（不碰硬件）；--answers 2,2,1,2,2,2 按顺序自动回答（1 = 一次，2 = 循环，0 = 看不清）。
  若 V0 就不循环：卡可能停在探针之前某次 All off 之后的状态，重启机箱后再跑。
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
from zlc_atom.devices.addressing.config import AwgConfig, CardConfig, Gate, Shape, Tone  # noqa: E402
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


def ramp_config(frequency_hz: int, scale: int, awg: int) -> CardConfig:
    ramp = Shape("probe ramp", tuple((k + 1) / SEGMENTS for k in range(SEGMENTS)), SEGMENT_NS)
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


def table(results: Sequence[dict[str, object]]) -> str:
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
    parser = argparse.ArgumentParser(description="寻址卡播放方式探针：哪一步让序列只播一次")
    parser.add_argument("--dll", help="寻址版 pxie.dll 的绝对路径（不给：设备 vendor 文件夹里的 pxie.dll，与 v3 扫描同一个）")
    parser.add_argument("--card", help="卡号，如 0x130000（不给：只有一块就用它，多块时列出请你选）")
    parser.add_argument("--awg", type=int, choices=(0, 1), default=1,
                        help="探测哪一路：接波导 AOD 的那一路（实验室是 AWG1 = DAC2，默认 1）")
    parser.add_argument("--freq-mhz", type=float, default=80.0, help="斜坡分量的频率，MHz（默认 80）")
    parser.add_argument("--scale", type=int, default=10000, help="斜坡顶点的幅度码值（默认 10000，满量程 32767）")
    parser.add_argument("--simulate", action="store_true", help="用虚拟卡跑（不碰硬件）")
    parser.add_argument("--answers", help="按顺序自动回答，如 2,1,2,2,2（1 一次，2 循环，0 看不清）")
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
    print(f"卡 {card_id_text(card_id)}，{backend.description}；斜坡：{output}（{dac}）分量 0，{frequency_hz} Hz，"
          f"{SEGMENTS} 段 × {SEGMENT_NS} ns，顶点幅度 {scale}")

    def config_for(repeat: str) -> CardConfig:
        config = ramp_config(frequency_hz, scale, awg)
        return config.with_awg(replace(config.awgs[awg], repeat=repeat))

    results = run(backend, card_id, config_for, answer, print, (lambda seconds: None) if simulated else time.sleep, awg)
    now = _dt.datetime.now()
    document = {"probe": "addressing_playback", "time": now.isoformat(timespec="seconds"), "simulated": simulated,
                "card": card_id_text(card_id), "driver": backend.description,
                "ramp": {"awg": awg, "tone": 0, "frequency_hz": frequency_hz, "segments": SEGMENTS, "segment_ns": SEGMENT_NS,
                         "scale": scale},
                "results": results, "conclusion": conclusion(results)}
    out = (pathlib.Path(args.out) if args.out else
           REPOSITORY / "workspace" / "addressing_probe" / f"addressing_playback_probe_{now:%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + table(results) + "\n\n" + document["conclusion"] + f"\n\n结果已写入 {out.resolve()}")
    return document


if __name__ == "__main__":
    main()
