# 标彰中性原子寻址卡（PXIED01GXZ）

杭州标彰「中性原子寻址设备」PXIED01GXZ，寻址固件 V2.1.x。一块卡两路输出 AWG0（DAC1）、AWG1（DAC2），
每路 64 个频率分量（2×64 模式，与厂家上位机相同；不提供 1×128），每个分量有自己的逐段幅度/相位序列，
等外部硬件触发播放。v3 里一块卡是一个设备，在设备管理器里点 Control 打开专用窗口 `addressing-editor`。

## 1. v3 中的位置

| 内容 | 位置 |
|---|---|
| 设备族（共用逻辑：配置、编译、厂家 CSV、卡、编辑器命令、契约、保存） | `science/src/zlc_atom/devices/addressing/` |
| 真卡：ctypes 驱动、设备类型 `addressing.biaozhang_pxied01`、驱动诊断 | `.../addressing/biaozhang_pxied01/` |
| 模拟卡：内存假卡（记录每个调用）、设备类型 `addressing.virtual` | `.../devices/simulation/addressing/` |
| 测试 | `crates/zlc-plugin-host/tests/python_addressing.py`（`Saved` 一组需要本地引擎写文件：`ZLC_NATIVE_EXECUTABLE`） |

真卡与模拟卡共用同一份卡与编辑器代码，只换后端（`addressing/backend.py` 的 `PxieBackend`：`pxie.dll` 的导出，名字与 DLL 一致）。

## 2. 驱动安装（厂家 `PCIe驱动安装说明.pdf` 与驱动包）

- 驱动包 `drives\pxie\x64\`：`windrvr6.inf`/`windrvr6.sys`（Jungo WinDriver 10.2.0）、`pxie.inf`、`wdapi1020.dll`、`Setup.bat`。
- `Setup.bat` 做的事：`wdreg -inf windrvr6.inf install`，`wdreg -inf pxie.inf install`，把 `wdapi1020.dll` 复制到
  `%windir%\System32`（32 位版复制到 `SysWOW64`）。`pxie.dll` 的导入表只依赖 `WDAPI1020.dll`、`WS2_32.dll`、`KERNEL32.dll`。
- `pxie.inf`：设备名 “PXIe Card”，硬件号 `PCI\VEN_10EE&DEV_8025&SUBSYS_000710EE&REV_00`，设备类 `Jungo`，服务 `WinDriver6`。
- Win7：右键 `Setup.bat` 以管理员身份运行。
- Win10/11：驱动未签名，须先进入“禁用驱动程序强制签名”模式：设置 → 更新和安全 → 恢复 → 高级启动“立即重启” →
  疑难解答 → 高级选项 → 启动设置 → 重启 → 按 7。然后以管理员身份打开 PowerShell/CMD，进入驱动目录（不在 C 盘先切换盘符），
  运行 `./Setup.bat`（PowerShell 下须加 `./`），出现提示时选“始终安装此驱动程序软件”。
- v3 不安装、不修改任何驱动；厂家包里的程序与脚本都由操作者自己运行。

## 3. 转接卡 tips（用户原话）与 v3 的对应

记录标彰桥接卡使用 tips：
1. 确认设备管理器的系统设备中是否有 ADLINK SMBus Controller，以及 jungo 中是否有正确数量的 PXIe Card。
2. 双击 PXIe Card 确认 PCI 总线后的数字。
3. 打开上位机根目录下的 config.ini，将 transfercard= 这一行中的一项改成上一步中确认的 PCI 总线数字，保存文件后关闭。
4. 打开上位机，先点击机箱选择，选 transfercard，再点击板卡-打开。

v3 中：
- 第 1 步：**打开失败或 Init 找不到卡时自动做**（`biaozhang_pxied01/diagnose.py`，只在失败时运行，用 Windows 自带的
  `Get-PnpDevice` 只读查询）：ADLINK SMBus Controller 在不在、PXIe Card（`VEN_10EE&DEV_8025`）有几块、各自的总线号和状态、
  是否在 Jungo 类下、`WinDriver6` 服务、System32 里的 `WDAPI1020.dll`。结论和上面的 tips 原文一起作为错误信息给出。
- 第 2、3 步：v3 不需要。`Card_Find` 直接给出每块卡的 id = 总线<<16 | 设备<<8 | 功能（`0x170000` = 总线 23），Init 用这个号打开，
  不读写厂家的 `config.ini`。
- 第 4 步：= Init 里的打开与时钟同步（见 §4）。
- 第 2–4 步仍是**厂家上位机**的用法，保留在此供用上位机时参考。
- 厂家上位机打开失败时会用自带的 `devcon.exe` 把该 PnP 设备禁用再启用（从其 IL 读出）。v3 不做（需要管理员权限、改系统状态）；
  诊断里若 PXIe Card 状态异常，会提示在设备管理器里禁用再启用或重启。
- 总线号不是卡的身份：加拔卡、BIOS 重新编号都会改变它，两块卡的号码还可能互换。v3 用卡的**物理位置**认卡（见 §4），
  总线号只是每次打开时现查的事实。

## 4. 设备：Init、发现、打开

Init 字段：`dll_path`（必填，寻址版 64 位 `pxie.dll`，即厂家 `mult_atom_ra_xz_v2_1_1_a\pxie.dll`）、`location`（卡的 PCI 位置路径，
如 `PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)`，由扫描给出，只取决于插在哪个槽；留空 = 唯一的空闲卡）、参考时钟 `clock_mode`（内部/外部）与 `clock_mhz`（内部只能 125；外部 10 或 125，前面板 CLK 接同频时钟）。

- 卡在哪里：Windows 自带的 PnP 信息（`Get-PnpDevice` / `Get-PnpDeviceProperty`，只读，限时 20 s）：硬件号 `PCI\VEN_10EE&DEV_8025`
  的每块卡的位置路径（`DEVPKEY_Device_LocationPaths` 中以 `PCIROOT(` 开头的那条）、总线（`DEVPKEY_Device_BusNumber`）、
  设备与功能（`DEVPKEY_Device_Address`）；卡号 = 总线<<16 | 设备<<8 | 功能。查询失败或超时就说明原因，不当作“没有卡”。
- 发现（硬件扫描）：调用 `Card_Find`（DLL 取自本类型的 `vendor/` 文件夹：把 `pxie.dll` 放进去，或在 `vendor/vendor.json` 写绝对路径），
  再问 Windows 每块卡在哪里；**只提供既在 Card_Find 列表里、又有位置的卡**，每块一行，行名只由位置推出（例如
  `addressing_44f8a8`：`addressing_` 加位置路径（大写）的 SHA-1 前 6 位；保存配置的文件名同名），参数是 DLL 路径和位置。已被别的设备行占用的位置跳过（资源 `pxie:<位置>`）；
  Windows 说不出位置的卡不提供，并说明原因。
- Init 时位置留空：恰好一块空闲且有位置的卡就写入它的位置；一块没有则附带驱动诊断；多块则列出，请扫描后添加接波导的那块。
- 打开顺序：按位置在 Windows 当前报告的卡中找到它 → 由它现在的总线/设备/功能得到本次的卡号 → `Card_Find`（该卡号必须在列）→
  `Card_Close` → 100 ms →
  `Card_Open`（与厂家上位机的打开相同）→ `ClockCard_REFCLK_Freq` → 1 ms → `ClockCard_REFCLK_Mode` → `Clock_Sync_End`（上位机时钟按钮与“时钟同步完成”的顺序）→
  读温度 → 写回保存的配置（没有则全部关断）。**不调用 `PC_Reset`，不调用 `setParams`**：厂家上位机打开、编程 PC 端的卡时都不调用它们。
  分量模式只用 2×64（上位机 PC 端从不调用 `setParams`，卡停在 2×64）；Init 里不再有 1×128 选项。位置找不到时打开失败，列出 Windows 现在报告的每块卡的总线和位置，**绝不去开别的卡**。
  任何一步失败：关卡，错误信息带驱动诊断与 tips。Board 面板与 device_info 显示位置，以及本次打开时的卡号与总线号。
- 从旧版本（按卡号 `card_id` 建的设备行）升级：旧行不再能打开。删除旧行，重新硬件扫描，添加接波导的那块卡；旧的保存配置按旧行名存放，
  新行按位置命名，需重新导入表格并「Write to card」一次。
- 行名从长名（`addressing_r0_1c04_0000_0800_0000` 这种）改为短摘要（`addressing_44f8a8`）后：按长名加的行仍能打开同一块卡，但保存配置按长名的文件存放；
  删除旧行，重新硬件扫描并添加，再「Write to card」一次（或把 `.local/addressing/` 里的旧文件改成新行名）。
- 本类型在独立进程里运行（寻址版与重排版 `pxie.dll` 同名、导出名相同）。

## 5. DLL：版本与签名确认结果

文件：寻址版 `pxie.dll` 716800 字节，PE 时间戳 2025-06-28 07:51:57 UTC，SHA-256 前缀 `778038715743071f`，**无版本资源**；
x64（machine 0x8664）。重排版（`mult_atom_ra_v2_18_5\Release\pxie.dll`，2026-02-10）导出名几乎相同，**少 `awg_sequency_num_set`、
`awg_sequency_time_set`**——v3 用这两个导出区分，载入重排版会直接说明。固件：`atom_xunzhi_v2_1_1`（V2_1_1：解决 seq_num 超过 128 的 bug）、
`atom_xunzhi_v2_1_2`（V2_1_2：增加背板传输，计数卡/相机卡 ARM 程序控制寻址，2025-10-10）。

签名依据：厂家《Pxie.dll 动态库函数说明》第 1–27 条，并用 PowerShell 5.1 **仅反射加载**（`ReflectionOnlyLoadFrom`，不执行代码）读厂家
C# 上位机 `auto_rearrange.exe` 1.3.0.0（寻址版同目录）的 `DllImport` 声明与按钮处理函数的 IL 核对：

| 函数 | 确认结果 | 依据 |
|---|---|---|
| 全部 | `CallingConvention.Cdecl`，参数与返回均为 32 位 int | 文档每条“引入方法”；上位机 DllImport |
| `Card_Find(int[] ids)` | 上位机给 32 个元素；返回 <0 失败、0 无卡、>0 为卡数 | 文档 #1；上位机 `FormPCIeDevices.GetDevInfo` IL |
| `Card_Close(int)` | 无返回值 | 文档 #3；DllImport |
| `Card_ReadTemp(int, ref float)` | float 输出参数 | 文档 #4；DllImport |
| `ClockCard_REFCLK_Mode(int, int)` | 文档写成 “ClockCard_REFCLK Mode”（缺下划线），导出名带下划线；0 内部、1 外部 | 文档 #9；导出表；DllImport |
| `ssb_param_set(card, awg, ch, freq, amp, init_phase)` | 寻址版 6 参（重排版 7 参） | 文档 #12；DllImport |
| `ra_param_set(card, awg, ch, ra_en, group_count, int[] sequency_id, int[] amplitude, int[] delta_phase)` | 8 参；第 5 参文档名 group_count、上位机名 length_flag，传的是该行“组数”；上位机按 4096 长分配数组，v3 同样 | 文档 #13；DllImport；`awg0_ra_set_Click`、`ProcessCsv` IL |
| `awg_sequency_num_set(card, awg, n)` | **上位机传 “段数 − 1”**（IL：`ldloc; ldc.i4.1; sub`），文档只说“需要执行序列段数”。v3 传 N−1，列入待确认 | 文档 #26；`awg0_sequency_set_Click` IL |
| `awg_sequency_time_set(card, awg, t)` | 单位 ×4 ns；**不看 awg**：写的是整卡唯一的寄存器 0x13A（bit 20..29），同时把 0x13A 其余位（分量模式、增益模式）清零（与上位机相同，卡停在 2×64、增益模式 0）。v3 每次写卡只调用一次（两路共用），t 为 1..1023，驱动拒绝其它值 | 文档 #27、说明书 §3.3；IL；2.1.5 pxie.dll 机器码 |
| `ra_runDouble(card)` | 两路同时启动（上位机“两维同时重排”，0x12F 的 0x20 位；与 DIO6 输入相同）。窗口的 Trigger both | 上位机 IL；机器码 |
| `ra_param_init` | 上位机从不调用；说明书运行步骤也不含它；v3 不调用 | 文档 #16；IL 全量扫描 |
| 返回值 | 0 成功；-1 板卡打开失败；-2 初始化板卡失败；-3 数据写入失败；-4 card_id 不存在（上位机 `getErrorMsg` 同样四条）。v3 报错格式：`<函数> returned <码>: <英文> (<厂家原文>)` | 文档“函数返回值说明”；IL |
| `awg_sequency_num_set`、`awg_sequency_time_set` 的返回值 | **不是状态码**：上位机调用后直接丢弃（IL 紧跟 `pop`，其它函数的返回值都存下并判断）；实验室的卡对 `awg_sequency_num_set(500)` 返回了 500。v3 只把这两个函数的负返回值当失败（`backend.SETTING_ANSWERS`），2026-11-30 实机报错后修正 | `awg0_sequency_set_Click`、`awg1_sequency_num_set_Click` IL；实机 |

v3 写卡顺序与厂家上位机 2.1.5 的按钮顺序逐项一致（之前不加的都不加：**写参数前不 `ra_stop`、不 `awg_rst`，不 `setParams`，不 `PC_Reset`**）：
每路（先 AWG0 再 AWG1）：64 个分量各 `ssb_param_set`（#12；表中没有的分量 0 Hz、idle 0）→ `ssb_param_init`、`ssb_run`（#14、#15，“子波运行”）→
64 个分量各 `ra_param_set`（#13；`ra_en` = 该分量编译后是否有序列）→ 有序列时 `awg_sequency_num_set(N−1)`（#26）；
两路写完后，有序列时 `awg_sequency_time_set(卡, 0, 格子 tick)` **一次**（#27，整卡共用的段时长）。之后等待触发：
AWG0 = DIO7，AWG1 = DIO8，两路同时 = DIO6；DO0/DO1 为序列开始标志输出（说明书 §2）。
窗口：Trigger once = 所选一路 `ra_run`（上位机“开始波形变化”）；Trigger both = `ra_runDouble`（上位机“两维同时重排”，与 DIO6 相同）。

**播放方式 `repeat`（每路一个，存进保存配置；Program 页摘要行的 Playback：Once / Forever）**：`forever`（默认，保存文件里不写）=
上面与上位机对齐的流程，启动后循环播放直到 All off；`once` = 写这一路之前先做 `card.ONCE_STEPS`，启动后只播一次。
已知：上位机流程循环；v3 旧流程（每次开卡 `PC_Reset` + `setParams`、写卡前 `ra_stop` + `awg_rst`）只播一次——单次来自其中某一步，
哪一步由下面 §8 的探针在卡上确定。确定之前 `ONCE_STEPS` = 写前 `ra_stop` + `awg_rst`（说明书称这两步为退出重排、重置序列运行，最可疑），
列入 hardware_checks。窗口与运行记录写明方式：启动后 forever 显示 “playing (repeats until All off)”，once 显示 “started (plays its sequence once)”。

**启动后循环播放直到 All off（实测，以实测为准）**：厂家上位机的“开始波形变化”只调用一次 `ra_run`（IL 里没有定时器或循环），用户实测上位机启动后波形一直重复，直到“退出重排”（`ra_stop`）。所以重复是卡本身的行为：一次启动（Trigger once、Trigger both 或外部触发）之后，该路循环播放它的序列，直到 All off。说明书 §1 的“序列播放完成后保持序列最后的参数的波形”与实测不符，以实测为准。每条序列末尾那段全零（见 §6）就是两遍之间的间隔。窗口里启动后该路显示 “playing (repeats until All off)”；外部触发软件看不到，所以“armed”的文字写明“then repeats until All off”。
全部关断 = 每路 `ra_stop`、`awg_rst`、每个分量序列清空（`ra_en=0`、0 段）且幅度 0、`ssb_param_init`、`ssb_run`。
增益/开关模式与分量模式 v3 都不设：`awg_sequency_time_set` 每次把它们清零，与上位机一样（说明书称它们在厂家上位机中为无效参数）。

### 5.1 控制寄存器（2.1.5 pxie.dll 导出函数的机器码读出；只记事实）

| 寄存器 | 写入方 | 内容 |
|---|---|---|
| 0x12F（AWG0）/ 0x135（AWG1） | 各控制函数 | 每个函数是一个脉冲：写 0 → 写该位 → 写 0。`ra_run`=0x1，`ra_stop`=0x2，`ssb_run`=0x4，`ra_param_init`=0x8，`ssb_param_init`=0x10，`awg_rst`=0x80；`ra_runDouble`=0x20、`dac_sync_ssb_run`=0x40 只在 0x12F |
| 0x13A（整卡一个） | `setParams`；`awg_sequency_time_set` | `setParams` 写 `(ssb_mode<<30) + (amp_mode<<17) + (a_shift<<20)`；`awg_sequency_time_set(card, awg, t)` 不看 awg，先写 0 再写 `t<<20`。所以段时长是整卡一个、两路共用；`awg_sequency_time_set` 会把分量模式、增益模式清零（上位机也如此，卡停在 2×64）；t ≥ 1024 会溢出到 bit 30（分量模式）。计数卡 ARM 源码的 `freq_conversion(time_interval)` 写的是同一字段（bit 20..29，`time_interval: 0-1023`） |
| 0x12C | `awg_sequency_num_set` | 低 16 位 AWG0、高 16 位 AWG1 的播放段数（减 1） |

因此 v3：两路用同一个格子（编译时取两路所有采样间隔与非零间隔的最大公约数，再取不超过 1023 tick 的最大约数），每次写卡用 `awg_sequency_time_set` 写一次（与上位机相同的调用），不调用 `setParams`。

## 6. 配置模型、编译、厂家 CSV

每路：分量表（频率 Hz、idle 码值、初始相位码值、标签；idle = 触发前持续输出的幅度，没有门的分量全程输出它，默认 0：分量在门播放它之前不亮）、门序列（门 = 一个形状作用于若干分量、按 scale 缩放、
phase 偏移、与上一组结束的间隔 gap_ns 或与上一行同时开始；一层重复块）。整卡一份形状库（归一化幅度样点 0..1、可选相位样点、
样点间隔 sample_ns），样点存进配置。`addressing/compile.py` 是唯一的编译：写卡、导出 CSV、编辑器预览与校验都读它。

- 段时长（格子）不是设置，由编译推出，**整卡一个、两路共用**（段时长寄存器 0x13A 整卡只有一个，见 §5.1）：格子 = 两路程序实际播放的所有形状的 sample_ns 与所有非零门间隔的最大公约数（再取不超过 1023 tick 的最大约数，见下）。程序在 g ns 的段上能精确表示，当且仅当 g 整除每个 sample_ns 和每个间隔；最粗的这种 g 就是最大公约数——更粗放不下，更细波形相同却白占段数。硬件唯一的限制是 4 ns：形状的 sample_ns 必须是 4 ns 的正整数倍（导入时就拒绝），门间隔必须是 4 ns 的整数倍（否则编译列出是哪一行）。界面显示 “Resolution X ns (set by …)”。
- **两个硬件上限**（证据：寻址固件 2.1.3 的调试信号表 `instru_top.ltx` 中 `awg_block_i/seq_clk_len` 只有 [9:0] 10 位、`awg0_seq_num` 为 [11:0] 12 位；计数卡 SDK 的 ARM 源码 `freq_conversion(u16 time_interval)` 注释 `time_interval: 0-1023`，把它写进寄存器 bit 20..29，SDK 说明写明对寻址卡它就是播放时间长度；说明书：序列时长 = 4096 × gap_n × 4 ns）：每段最多 **1023 个 4 ns 时钟（4092 ns）**，`awg_sequency_time_set` 的值超过 1023 时被硬件截断、播放时长就不对；播放段数最多 **4096**（`awg_sequency_num_set` 收 0..4095，即段数减 1）。所以一条序列最长 4096 × 1023 × 4 ns ≈ **16.76 ms**。编译保证这两点：最大公约数超过 1023 tick 时，格子取它**不超过 1023 tick 的最大约数**（一个样点占多段，仍精确、不插值），`grid_set_by` 写明“the gcd … divided down to …”；段数仍超 4096 时，问题里写明这张卡一条序列最长约 16.76 ms。驱动（`driver.py`）在写卡前只做断言式校验：段 tick 不在 1..1023、段数参数不在 0..4095 时拒绝并说明，不交给 DLL。
- 不插值：每个样点占 sample_ns / 格子 段；同一分量上重叠的门拒绝；总段数 ≤ 4096；每一段（及触发前的 idle）
  同一路所有分量幅度之和 ≤ 32767（各分量各有波形，不削顶的条件是逐段的和）。拒绝时列出全部原因，从不截断。
- 门外该分量幅度 0；没有门的分量无序列、全程保持 idle。卡在序列播完后保持最后一段，所以**每个有序列的程序末尾都无条件补一段全零**（幅度 0，相位回到 0；计入段数与 4096 上限），不论门结束在什么值，也不再检查最后一段是否为零。导入实验室表后再导出：每个带序列的行多一段 `序号,0,相位`、组数 +1、第 4 列为 0，其余逐字节相同。
- 没填完的门（没有分量或没有形状）留在草稿里，由编译列为问题，写卡因此禁用；程序以 JSON 文本整份发送。
- 分量表每次按整行修改 `{index, frequency_hz, amplitude, phase, label}`（核心会把省略的文字列补成空串，所以不能用“省略 = 不变”）。
- 段数超过 4096 时，问题里写明格子由哪些形状/间隔决定（例如 “grid 4 ns is set by … gap 1004 ns in … row 2; 125251 segments > 4096”）。
- 保存配置格式为第 3 版（不含段时长，分量的初始幅度字段名为 `idle`）；更早版本的文件读不了：打开时卡保持关断并在编辑器状态里说明原因，需重新导入表格、「Write to card」一次。
- 相位：门 phase + 形状相位样点（单位 1/4096 × 90°）是该段的目标相位；写卡值 = 与上一段之差（第一段与 0 之差），
  即按文档“相位变化”字面实现，集中在 `card_phase_changes`/`phases_from_card` 一处。初始相位是另一种码值（满量程未写明），按原始码值显示。
- 厂家 CSV（UTF-8 带 BOM、CRLF、中文表头；每行 `重排使能,通道号,频率,幅度,初始相位,组数,` 后接每段 `序列号,幅度,相位`）：
  导入 = 分量表 + 每个带序列的分量一个形状 `<文件名>#<通道号>`（幅度归一到该行峰值，sample_ns = 导入时给的段时长）+
  每个这样的分量一个 t=0 的门；表里第 4 列“幅度”（触发前的电平）**不作为 idle 载入**，一律为 0，表里有非零值时状态行说明一次（需要分量常亮对光路时手动填 Idle (before trigger)）；导出时第 4 列写 idle；同名形状内容相同则复用，不同则新形状取 `名字 (2)` 这样不重复的名字，已有形状永远不被改动；`重排使能=0` 却带序列的行不载入该序列并在该行说明；表格软件补齐的空单元格、BOM、换行方式都保留，
  未改动的表导出逐字节相同（`hardware_config_10.csv` 与补齐版均测试）。导出 = 编译结果。厂家上位机要求文件路径不含中文。

## 7. 保存、恢复、Stop all、运行

- 「Write to card」成功后，配置（含形状样点）保存为 `.local/addressing/<由位置推出的行名>.json`（`zlc.addressing.configuration` 版本 1，
  可读 JSON，原子写入）。文件名由卡的位置推出（与行名相同），不用总线号。先保存、保存成功才记为保存配置；保存失败时报“已写入板卡但未保存”，草稿保持 dirty，下次打开写回的仍是之前保存的配置。
- 打开时写回保存的配置并进入等触发；文件读不了或当前分量模式装不下时，卡保持全部关断，原因显示在编辑器状态里（文件保留）。
- Stop all（物理输出 `addressing`）= 全部关断，可并发于正在执行的命令；两路的每一步都会尝试，全部成功才算已关断（`safe`），否则报告每个失败的步骤；窗口显示已关断，再「Write to card」恢复。关闭设备不改变输出。
- 运行记录：设备的 `snapshot()` 每次运行由工作台采集一次，写入运行的 apparatus：配置摘要（digest、每路分量数、程序行数、段数、推出的格子 grid_ns、
  峰值和、播放方式 `repeat`、来源表名、形状名）与卡状态（`armed` / `playing (repeats until All off)` / `started (plays its sequence once)` /
  两路不同时逐路写明 / `off` / 非保存配置）。不记录逐段数组，不逐发记录。
- 卡只在**打开**和**「Write to card」**时写入并进入等触发；运行开始时设备不做任何事（v3 没有设备侧的运行开始挂钩，这次也不为它新造机制）。
  **All off / Stop all 之后必须手动「Write to card」才恢复**；窗口 state 的 `safe` 与运行记录的 `state: off` 都会显示这次运行时卡已关断。
  已知（实测）：启动后该路循环播放直到 All off，不需要重新装载；每发之间的处理不另做设计。

## 8. 需要在硬件上确认的事项

1. 播放中（启动后循环播放时）再来一次触发（DIO 或 Trigger once）会怎样：从头重新开始，还是被忽略。
   已知（实测）：`ra_run` 立即启动，之后循环播放直到 All off（原先“播完是否需要重新装载”“ra_run 是立即播放还是等待触发”两条由此关闭）。
2. 由 `awg_sequency_time_set` 写入的段时长（寄存器 0x13A bit 20..29）对两路都生效（机器码如此，未在示波器上看过）。
3. `awg_sequency_num_set(N−1)` 是否播放 N 段（文档说“段数”，上位机传 N−1）。
4. 逐段相位值是“与上一段之差”还是“相位本身”（v3 按差值写。反面证据：`hardware_config.csv` 第 5 通道每一段的相位都等于它的初始相位 5396，更像绝对相位）。
5. 初始相位码值的满量程（实验室表最大 14912）。
6. 全部关断（序列停止并清空、所有幅度 0、重新 `ssb_run`）后两路输出确实无信号。
7. 诊断里 “ADLINK SMBus Controller” 的确切设备名（v3 按名称同时含 ADLINK 与 SMBus 匹配）。
8. 哪一步让启动后的序列只播一次（`repeat: once` 的实现，`card.ONCE_STEPS`），以及 All off 之后再 Write 是否仍循环：用探针确定。
   已知（实测，探针第一轮）：v3 现在的写卡（与上位机调用顺序一致）在实验室的卡上**只播一次**，调用顺序的五处差异都不改变这一点；差别在写进卡的数据，由探针第二轮（§8.1）定位。
9. `repeat: once` 时，下一次触发能否不重新写卡就再播一遍。

已知（实测，探针第一轮 V2）：开卡后 `PC_Reset`（再设参考时钟、`Clock_Sync_End`）之后卡**没有输出**。v3 不调用 `PC_Reset`。

### 8.1 播放方式探针（一键：`bin\scripts\addressing_playback_probe.bat`）

只用 v3 的驱动，不启动应用；先关闭 v3 应用（或在设备管理器里关掉这块卡），探针独占这块卡。**双击 `bin\scripts\addressing_playback_probe.bat`**，
不需要任何参数（跑第二轮）：DLL 用设备 vendor 文件夹里的 `pxie.dll`（与 v3 扫描同一个）；`Card_Find` 找到多块卡时列出总线号请你选接波导 AOD 的那块；
结果写到 `<仓库>\workspace\addressing_probe\`。需要时仍可加参数（`--round 1`、`--card 0x130000`、`--dll <路径>`、`--awg 0`、`--simulate --answers …`）。

它按上位机的方式开卡（不 All off），在接波导 AOD 的那一路（实验室是 AWG1 = DAC2，`--awg` 可改）依次跑一组变体：每种写卡后请你把示波器接这一路的 RF
（AWG1 是 DAC2）或前面板对应的序列开始标志（AWG1 是 DO1），触发选该标志上升沿、「正常」触发，按回车启动，再按提示回答：只出现一次 → 1，
重复 → 2，看不清 → 0。每种结束时 All off。最后打印结果表与结论，并写 `addressing_playback_probe_<时间>.json`（`--out` 可改）。

**第一轮（`--round 1`，调用顺序差异）**：斜坡在分量 0（100 段 × 1000 ns 升到 `--scale`，默认 10000；频率 `--freq-mhz`，默认 80）。

| 变体 | 做法 | 实测（2026-12-03，AWG1） |
|---|---|---|
| V0 | 上位机流程（v3 现在的开卡与写卡） | 一次 |
| V5 | V0，但写卡前先 All off | 一次 |
| V1 | V0 + 写卡前 `ra_stop` + `awg_rst`（即现在的 `repeat: once`） | 一次 |
| V2 | V0 + 开卡后 `PC_Reset` → 参考时钟 → `Clock_Sync_End` | **没有输出** |
| V3 | V0 + 开卡后 `setParams(卡, 0, 0, 0)` | 一次 |
| V4 | V0，用 `ra_runDouble` 启动 | 一次 |

结论：调用顺序不是原因；用户确认官方上位机每次都无限循环（用过 v3 之后也一样，卡没有被锁住），所以差别在**写进卡的数据**。

**第二轮（默认，`--round 2`，数据差异）**：每种都从 D0 出发只改一处，结论给出“哪一处单独改动使它从一次变成循环”。

| 变体 | 与 D0 的唯一不同 |
|---|---|
| D0 | 对照：v3 现在的写卡（= V0；与应用的 Write 逐个调用相同） |
| D1 | 被测分量的 idle（`ssb_param_set` 初始幅度）= 斜坡顶点幅度（实验室表在启用的行上初始幅度非零，如 865） |
| D2 | 被测这一路只写被测分量的 `ssb_param_set` / `ra_param_set`（上位机只写表里有的行，v3 写满 64 个） |
| D3 | 不补末尾全零段（序列停在斜坡顶点） |
| D4 | 另一路也写同样的段数 `awg_sequency_num_set(另一路, N−1)`（0x12C 两路各 16 位，未写的那一路是 0） |
| D7 | 斜坡 501 段（与实验室表同长） |
| D5 | 实验室厂家表 `hardware_config_10.csv` 原样上卡（`--table` 可换）：按上位机逐行写——只写表里的 49 行，初始幅度、组数、序列号、逐段幅度与相位照表，段数 N−1 = 500，段时长 250 tick（`awg_sequency_time_set` 的路参数与上位机一样给被测那一路），另一路不写 |

（协调者列的 D6“D5 写到 AWG1”省掉：厂家表没有路的列，D5 本来就写在被测那一路。）
