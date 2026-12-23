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

**每次启动播一遍（实测，§8.1）**：卡没有循环播放功能。一次启动（Trigger once、Trigger both 或外部触发）把序列播一遍，播完保持最后一段（说明书 §1“序列播放完成后保持序列最后的参数的波形”）。v3 让最后一段是每个分量的 idle（§6），所以播完每个分量回到 idle 电平。窗口里启动后该路显示 “started (plays once)”；等触发时显示 “armed, waiting for …; plays its gates once per start”。厂家上位机下的“一直有输出”是分量的初始幅度（v3 的 idle）在 `ssb_run` 之后持续输出，不是循环。
全部关断 = 每路 `ra_stop`、`awg_rst`、每个分量序列清空（`ra_en=0`、0 段）且幅度 0、`ssb_param_init`、`ssb_run`。
增益/开关模式与分量模式 v3 都不设：`awg_sequency_time_set` 每次把它们清零，与上位机一样（说明书称它们在厂家上位机中为无效参数）。

### 5.1 控制寄存器（2.1.5 pxie.dll 导出函数的机器码读出；只记事实）

| 寄存器 | 写入方 | 内容 |
|---|---|---|
| 0x12F（AWG0）/ 0x135（AWG1） | 各控制函数 | 每个函数是一个脉冲：写 0 → 写该位 → 写 0。`ra_run`=0x1，`ra_stop`=0x2，`ssb_run`=0x4，`ra_param_init`=0x8，`ssb_param_init`=0x10，`awg_rst`=0x80；`ra_runDouble`=0x20、`dac_sync_ssb_run`=0x40 只在 0x12F |
| 0x13A（整卡一个） | `setParams`；`awg_sequency_time_set` | `setParams` 写 `(ssb_mode<<30) + (amp_mode<<17) + (a_shift<<20)`；`awg_sequency_time_set(card, awg, t)` 不看 awg，先写 0 再写 `t<<20`。所以段时长是整卡一个、两路共用；`awg_sequency_time_set` 会把分量模式、增益模式清零（上位机也如此，卡停在 2×64）；t ≥ 1024 会溢出到 bit 30（分量模式）。计数卡 ARM 源码的 `freq_conversion(time_interval)` 写的是同一字段（bit 20..29，`time_interval: 0-1023`） |
| 0x12C | `awg_sequency_num_set` | 低 16 位 AWG0、高 16 位 AWG1 的播放段数（减 1） |

因此 v3：两路用同一个格子（编译时取两路所有采样间隔与空 period 时长的最大公约数，再取不超过 1023 tick 的最大约数），每次写卡用 `awg_sequency_time_set` 写一次（与上位机相同的调用），不调用 `setParams`。

## 6. 配置模型、编译、厂家 CSV

在 Tones 页可以从 Label、频率等单元格或行号按住鼠标左键拖选多行，也可以用 Shift 连选、Ctrl 加选。选好后用 Set On、Set Off 或 Remove selected 批量操作。双击可编辑的单元格即可改值。如果选择中有 gate 正在使用的分量，删除前会列出引用位置。

| 模式 | 写卡时采用的门外幅度 |
|---|---|
| Off | 0 |
| On | 当前 AWG 的 On amplitude，初始值为 30 |
| Custom | 本行的自定义值，仅在此模式下可编辑 |

切换模式会保留该行的自定义值。改 On amplitude 会同时更新当前输出所有 On 行的草稿数值。已有配置中的非零 idle 打开为 Custom。改草稿后仍需 Write to card 才会改变输出。

每路：分量表（频率 Hz、idle 码值、初始相位码值、标签；idle = 分量在门之外保持的幅度——触发前、period 里短形状播完后、等待中、播完之后，没有门的分量全程输出它；默认 0：门之外不亮，填非零即“常亮”）、
程序 = **有序的 period 列表**（首尾相接，没有间隔、没有“与上一行同时”；用户 2026-12-04 定）加一层重复块（块里是 period，×N）。
一个 period 有若干门（门 = 一个形状作用于若干分量 `{shape, tones, scale, phase}`），**同一 period 的门都从 period 开头开始**，
period 时长 = 其中最长形状的时长，短的形状播完后该分量回到 idle 直到 period 结束；**没有门的 period 是等待**，必须给 `duration_ns`（4 ns 正整数倍），
期间所有分量处在 idle。整卡一份形状库（归一化幅度样点 0..1、可选相位样点、
每点长度 sample_ns，界面写作 Length per point），样点存进配置。`addressing/compile.py` 是唯一的编译：写卡、导出 CSV、编辑器预览与校验都读它。

- 段时长（格子）不是设置，由编译推出，**整卡一个、两路共用**（段时长寄存器 0x13A 整卡只有一个，见 §5.1）：格子 = 两路程序实际播放的所有形状的 sample_ns 与所有等待（空 period）时长的最大公约数（再取不超过 1023 tick 的最大约数，见下）。程序在 g ns 的段上能精确表示，当且仅当 g 整除每个 sample_ns 和每个等待；最粗的这种 g 就是最大公约数——更粗放不下，更细波形相同却白占段数。硬件唯一的限制是 4 ns：形状的 sample_ns 必须是 4 ns 的正整数倍（导入时就拒绝），等待必须是 4 ns 的正整数倍（否则编译列出是哪一行）。界面显示 “Resolution X ns (set by …)”。
- **两个硬件上限**（证据：寻址固件 2.1.3 的调试信号表 `instru_top.ltx` 中 `awg_block_i/seq_clk_len` 只有 [9:0] 10 位、`awg0_seq_num` 为 [11:0] 12 位；计数卡 SDK 的 ARM 源码 `freq_conversion(u16 time_interval)` 注释 `time_interval: 0-1023`，把它写进寄存器 bit 20..29，SDK 说明写明对寻址卡它就是播放时间长度；说明书：序列时长 = 4096 × gap_n × 4 ns）：每段最多 **1023 个 4 ns 时钟（4092 ns）**，`awg_sequency_time_set` 的值超过 1023 时被硬件截断、播放时长就不对；播放段数最多 **4096**（`awg_sequency_num_set` 收 0..4095，即段数减 1）。所以一条序列最长 4096 × 1023 × 4 ns ≈ **16.76 ms**。编译保证这两点：最大公约数超过 1023 tick 时，格子取它**不超过 1023 tick 的最大约数**（一个样点占多段，仍精确、不插值），`grid_set_by` 写明“the gcd … divided down to …”；段数仍超 4096 时，问题里写明这张卡一条序列最长约 16.76 ms。驱动（`driver.py`）在写卡前只做断言式校验：段 tick 不在 1..1023、段数参数不在 0..4095 时拒绝并说明，不交给 DLL。
- 不插值：每个样点占 sample_ns / 格子 段；同一 period 里同一分量出现在两个门 → 编译问题（不相加、不拒绝编辑）；总段数 ≤ 4096；每一段（含门外各分量的 idle）及触发前（各分量 idle 之和）
  同一路所有分量幅度之和 ≤ 32767（各分量各有波形，不削顶的条件是逐段的和）。拒绝时列出全部原因，从不截断。
- **门之外，每个分量处在它的 idle 电平**：触发前（`ssb_param_set` 的初始幅度，硬件本来如此）、period 里短形状播完后、等待中、序列结束后都一样；没有门的分量无序列、全程保持 idle。卡每次启动把序列播一遍、播完保持最后一段（§8.1 实测），所以**每个有序列的程序末尾都无条件补一段，取每个分量的 idle**（相位回到 0；计入段数与 4096 上限），不论门结束在什么值。idle 默认 0，所以默认播完变暗；给某分量填了 idle 就是“常亮”，触发播完门后回到常亮。用户要的两种用法都由此给出：“一次 trigger”= 门序列每次启动播一遍；“inf / 常亮”= 分量的 Idle (outside gates) 填非零（厂家上位机的“一直有输出”就是初始幅度）。导入实验室表后再导出（idle 为 0）：每个带序列的行多一段 `序号,0,相位`、组数 +1、第 4 列为 0，其余逐字节相同。
- 没填完的门（没有分量、没有形状或形状不存在）、没有门也没有时长的 period、有门却给了时长的 period、没有 period 的块都留在草稿里，由编译列为问题，写卡因此禁用；程序以 JSON 文本整份发送：`[{gates: [{tones, shape, scale, phase}], duration_ns?}, {repeat: N, items: [period, ...]}]`。
- 分量表每次按整行修改 `{index, frequency_hz, amplitude, phase, label}`（核心会把省略的文字列补成空串，所以不能用“省略 = 不变”）。
- 段数超过 4096 时，问题里写明格子由哪些形状/间隔决定（例如 “grid 4 ns is set by … wait 1004 ns in … row 2; 125252 segments > 4096”）。
- 保存配置格式为第 5 版（程序为 period；不含段时长，分量的初始幅度字段名为 `idle` 且在门之外都生效，没有每路的播放方式 `repeat`）；更早版本的文件读不了：打开时卡保持关断并在编辑器状态里说明原因，需重新导入表格、「Write to card」一次。
- 相位：门 phase + 形状相位样点（单位 1/4096 × 90°）是该段的目标相位；写卡值 = 与上一段之差（第一段与 0 之差），
  即按文档“相位变化”字面实现，集中在 `card_phase_changes`/`phases_from_card` 一处。初始相位是另一种码值（满量程未写明），按原始码值显示。
- 厂家 CSV（UTF-8 带 BOM、CRLF、中文表头；每行 `重排使能,通道号,频率,幅度,初始相位,组数,` 后接每段 `序列号,幅度,相位`）：
  导入 = 分量表 + 每个带序列的分量一个形状 `<文件名>#<通道号>`（幅度归一到该行峰值，sample_ns = 导入时给的段时长）+
  一个 period，里面每个这样的分量一个门（各自的形状，都从触发开始）；表里第 4 列“幅度”（触发前的电平）**不作为 idle 载入**，一律为 0，表里有非零值时状态行说明一次（需要分量常亮时手动填 Idle (outside gates)）；导出时第 4 列写 idle；同名形状内容相同则复用，不同则新形状取 `名字 (2)` 这样不重复的名字，已有形状永远不被改动；`重排使能=0` 却带序列的行不载入该序列并在该行说明；表格软件补齐的空单元格、BOM、换行方式都保留，
  未改动的表导出逐字节相同（`hardware_config_10.csv` 与补齐版均测试）。导出 = 编译结果。厂家上位机要求文件路径不含中文。

## 7. 保存、恢复、Stop all、运行

- 「Write to card」成功后，配置（含形状样点）保存为 `.local/addressing/<由位置推出的行名>.json`（`zlc.addressing.configuration`，版本见 §6，
  可读 JSON，原子写入）。文件名由卡的位置推出（与行名相同），不用总线号。先保存、保存成功才记为保存配置；保存失败时报“已写入板卡但未保存”，草稿保持 dirty，下次打开写回的仍是之前保存的配置。
- 打开时写回保存的配置并进入等触发；文件读不了或当前分量模式装不下时，卡保持全部关断，原因显示在编辑器状态里（文件保留）。
- 整份配置存成文件、以后再载入（像 pulse 文件、SLM 的 science context）：编辑器的 Save configuration（`editor_save_config {path}`）把当前草稿——两路分量表、period 程序和形状库——写成 `zlc.addressing.configuration` 文件（与每块卡的保存配置同一格式、同一写入函数）；Open configuration（`editor_open_config {path}`）读文件替换草稿，不写卡（确认后再「Write to card」），读不了（版本不符、格式错误、文件不存在）就拒绝并说明，草稿不变。
- Stop all（物理输出 `addressing`）= 全部关断，可并发于正在执行的命令；两路的每一步都会尝试，全部成功才算已关断（`safe`），否则报告每个失败的步骤；窗口显示已关断，再「Write to card」恢复。关闭设备不改变输出。
- 运行记录：设备的 `snapshot()` 每次运行由工作台采集一次，写入运行的 apparatus：配置摘要（digest、每路分量数、程序行数、段数、推出的格子 grid_ns、
  峰值和、来源表名、形状名）与卡状态（`armed` / `started (plays once)` / `off` / 非保存配置）。不记录逐段数组，不逐发记录。
- 打开卡和「Write to card」会装载实验配置并进入等触发。普通实验运行沿用卡上已装载的配置。下述频率校准任务会临时改变所选输出的 tone。
  **All off / Stop all 之后必须手动「Write to card」才恢复**；窗口 state 的 `safe` 与运行记录的 `state: off` 都会显示这次运行时卡已关断。
  已知（实测）：每次启动播一遍、播完保持最后一段；播完后下一次触发能否不重新写卡再播一遍待确认（§8）。

### 7.1 波导频率校准

在 Tasks 里添加 `waveguide_frequency_calibration`，绑定寻址卡和相机，选定 AWG（默认 AWG1）、测试 tone 和门外幅度。固定增益，填写频率范围与预计最小峰间距。频率字段可切换单位。任务临时关掉所选输出的其他分量，另一输出保持原状态。相机整个扫描连续拍摄；每次调频并等稳定后，丢掉稳定结束时可能正在曝光的那一帧，用下一帧。这要求相机传输跟得上、不在相机里积压帧。相机按 Camera Measurement 的方式设置和采集（同一个曝光字段，空着就保留相机当前值），只能用可自由运行的相机。每帧都作为相机帧实时显示，调制响应图（各像素的最大减最小）在粗扫中每帧更新。

相机的 ROI 由 Camera 组的开关 **ROI from an ROI dataset** 决定。关：读整个传感器。开：编辑页出现 ROI 数据集的选择框，选一个从这台相机的帧上画 Area 得到的区域数据集（如 `@logic/<面板>/roi_frame`）。Start 时只读一次它的两个空间坐标轴（传感器像素），从第一个坐标到最后一个坐标再加一个 binning 步长，就是任务运行时相机的 ROI，之后每个频点只读出这一块；数据本身不读，也不订阅它的更新。开关开着却没选数据集时 Start 被拒绝（“ROI must be selected”）；数据集不是这台相机的帧、或坐标轴不在传感器像素上时，任务在第一帧之前停下并说明原因。实际用的 ROI 记在相机的运行记录里，任务的运行记录只多一项 `roi_dataset`，写明 ROI 取自哪个数据集（开关关着时不写）。ROI 偏移和硬件 binning 都会反映到最终的传感器坐标中。

发现阶段按预计最小峰间距铺设采样点，并在相邻点之间交错补扫。响应峰只有一两个采样点覆盖半高宽时，任务还会在整个频段补扫，以寻找第一轮可能错过的窄峰。初次没有找到亮点时也会尝试补扫。峰间距只描述两个中心相隔多远，不能据此保证发现任意窄峰。粗扫 Figure 保留实际采到的频率。

噪声按相机实际测到的起伏估计，不低于整数计数的取整噪声，判定阈值不低于一个计数。相机黑电平把背景截在 0 时，那里的噪声和比黑电平还暗的光斑都量不到，任务在结果里注明。候选点先过便宜的检验（高于噪声、频率曲线上的突出度、积分孔径内的光高于孔径噪声），之后才逐个拟合；候选位置多于频段按最小峰间距能容纳的共振数时，任务停下并给出这两个数。分析的每一步都报告进度，Stop 在一次拟合之内生效。

密集区域的定位保留频率维度。程序先按亮度变化找小块区域，在各频点的图上估计光斑位置和宽度，再联合拟合相邻光斑，用同一组空间轮廓提取每帧各位置的信号。完全重叠的空间轮廓可能只有一处可定位，即使频率曲线呈双峰也需要复核。

每个可定位的波导按所选目标独立细化频率，并在同一频点重复曝光。

| 停止条件 | 达标依据 |
|---|---|
| 允许的峰值亮度损失 | 输入百分比，例如 2 表示所选频率下的净信号至少达到该波导净峰值的 98%。在峰顶局部为凹形的假设下，用峰两侧的实测斜率约束频点之间可能出现的更高峰，再把候选点的亮度下界与这个上界比较。扣除背景时采用偏保守的估计。 |
| 允许的峰值频率误差 | 输入误差半径。对于单个局部共振，要在两侧都找到有统计证据表明亮度更低的测量点，并让两侧边界到候选频率的距离都小于或等于容差。宽平顶可能满足亮度目标，但难以唯一定位中心。 |

同频重复曝光用来估计均值的不确定度，并在精扫 Figure 的 repeat 轴上保留各次测量。均值区间以曝光噪声近似独立且近似正态、光路在本次扫描期间稳定为前提。任务可以缩小频点间隔，或重复原频点以减少噪声。到达可下发的频率刻度、重复曝光上限或局部峰形无法支持判定时，会保留实测曲线并标记未确认。受相机饱和影响的波导也需要复核。`waveguide_map.json` 给出各位置的传感器坐标、测试过的候选频率、收敛状态和复核原因。

频率误差使用下发给卡的频率坐标。厂家接口接受整数 Hz，真实 RF 的绝对频率准确度及物理调谐分辨率需另行标定。任务结束或取消后恢复原输出，Stop all 优先并保持关断。中途停止或出错时，已测到的响应图、粗扫曲线和已精扫的波导照样保存；没测完的结果不会写成可下发的配置文件。

## 8. 需要在硬件上确认的事项

1. 序列还在播放时再来一次触发（DIO 或 Trigger once）会怎样：从头重新开始，还是被忽略。
2. 播完之后，下一次触发不重新写卡能否再播一遍。
3. 由 `awg_sequency_time_set` 写入的段时长（寄存器 0x13A bit 20..29）对两路都生效（机器码如此，未在示波器上看过）。
4. `awg_sequency_num_set(N−1)` 是否播放 N 段（文档说“段数”，上位机传 N−1）。
5. 逐段相位值是“与上一段之差”还是“相位本身”（v3 按差值写。反面证据：`hardware_config.csv` 第 5 通道每一段的相位都等于它的初始相位 5396，更像绝对相位）。
6. 初始相位码值的满量程（实验室表最大 14912）。
7. 全部关断（序列停止并清空、所有幅度 0、重新 `ssb_run`）后两路输出确实无信号。
8. 诊断里 “ADLINK SMBus Controller” 的确切设备名（v3 按名称同时含 ADLINK 与 SMBus 匹配）。

### 8.1 实测：卡怎样播放（2026-12-03，实验室的卡，AWG1 = DAC2，示波器看 RF 与 DO1）

用一个一次性的探针脚本（只用 v3 的驱动，不启动应用；按上位机的方式开卡，在分量 0 写 100 段 × 1000 ns 的斜坡，每种变体之后 All off）
跑了两轮，加上用户对厂家上位机的观察。结论是事实，v3 按它们设计：

- **卡没有循环播放功能。每次启动（`ra_run`、`ra_runDouble` 或触发输入）把序列播一遍，播完保持最后一段。**
  证据：第一轮 V0（v3 与上位机逐步一致的开卡和写卡）、V5（先 All off）、V1（写前 `ra_stop` + `awg_rst`）、V3（开卡后 `setParams`）、
  V4（`ra_runDouble` 启动）全部只播一次；第二轮 D0（对照）只播一次，末尾零段后输出变空。
- **厂家上位机的“一直有输出”（用户说的 inf）是子波的初始幅度持续输出，不是波形循环**：用户确认它在示波器上是一条平的带子（恒定幅度）。
  证据：第二轮 D1 把分量的初始幅度（`ssb_param_set` 的 amp，v3 的 idle）设为斜坡顶点幅度：写卡后、启动前就一直有输出（`ssb_run` 之后），
  启动后播一遍斜坡，末尾零段后变空。实验室厂家表在启用的行上初始幅度非零（如 865），所以上位机下的输出“一直有”。
- **`PC_Reset` 之后卡没有输出**：第一轮 V2（开卡后 `PC_Reset`，再设参考时钟、`Clock_Sync_End`）启动后示波器上没有任何信号。v3 不调用 `PC_Reset`。
- 调用顺序的差异（写前 `ra_stop` + `awg_rst`、开卡 `setParams`、两路同时启动）都不改变“播一遍”。

因此 v3 的规则（§6）：门之外，每个分量处在它的 idle 电平——触发前（`ssb_param_set` 的初始幅度，硬件本来如此）、period 里短形状播完后、等待中、序列结束后都一样；
序列末尾无条件补的那一段取每个分量的 idle（idle 默认 0：播完变暗）。用户要的两种用法都由它给出：
“一次 trigger”= 门序列每次启动播一遍；“常亮（inf）”= 把分量的 idle 填非零，门之外它一直以这个幅度输出，触发后播完门回到常亮。
