# 请求文件

每个文件是原生求解程序收到的一次请求（`modelSchema`、`options`、`model`），测量入口 `ZLC_REQUEST`（`motion-solve/src/measure.rs`）读它。

## 应用示例的原样请求（验收用这三个）

`APP_pgc3d.json`、`APP_probe.json`、`APP_pgc1d.json`：应用"示例…"菜单里三个场景（`src/examples.ts`）的运动求解。它们与应用发出的请求逐字相同，经同一个请求生成函数得到（`scripts/native-protocol.mjs` 的 `prepareNativeSolve`，选项照 `src/solver-client.ts`）。三个都是 1 ms、1001 个输出、初温 100 µK、device gpu。

- `APP_pgc3d`：光镊 · 3D PGC，应用启动时自动求解的场景。三对 σ+σ− 反射冷却光，加一束回泵光。
- `APP_probe`：光镊 + 探测光 + 回泵光，零场。
- `APP_pgc1d`：光镊 + 探测光 + 1D PGC，3 G。探测光与 PGC 光各 100 µW（束腰 1 mm），同轴对射，从 ±z 向光镊轴 +x 倾 5°（2026-12-06 起；此前 1 mW、沿 ±z），绕各自的 k 圆偏振（对 B 近 σ+ / σ−），频差补偿塞曼分裂；光镊沿 x；回泵光沿 +y（π）。

**示例一改就要重导**：

    node scripts/build.mjs && node scripts/export-example-requests.mjs

## 较早的请求（研究和回归用，不是应用现在的示例）

| 文件 | 场景 |
|---|---|
| `PGC3D_1ms.json` | 旧引擎的 3D PGC 门：三对线偏光冷却光（哈密顿量虚部全 0），初温 30 µK，101 个输出，device cpu。与 `APP_pgc3d` 的光、初温、输出数都不同。 |
| `PGC1D_TILT_0.json`、`PGC1D_TILT_01.json`、`PGC1D_TILT_2.json` | 1D PGC，3 G，探测光倾角三档（见文件名），初温 100 µK，100 个输出。`TILT_0` 与 2026-12-06 以前的 `APP_pgc1d`（1 mW、沿 ±z）的冷却光、光镊、磁场相同；不同的是回泵光方向（`TILT_0` 沿 +x 与光镊平行，`APP_pgc1d` 沿 +y）和输出数。 |
| `S2.json`、`S2Q.json` | 场景 S2：探测光（带反射）加回泵光，3 G，5 ms，初温 30 µK，101 个输出。`S2Q` 的模型与 `S2` 不同（哈密顿量带虚部）。 |
| `S3.json` | 场景 S3：同样的光，3 G，100 ms，201 个输出，初温 30 µK；8 态模型在这里不成立（早信号）。 |
| `E3_SPSM.json` | 零场探测光（带反射）加回泵光，100 µs、5 个输出、初温 1 µK。 |
| `OUTSIDE_776_*.json`（及 `.scene.json`） | 场景 R2_RECOIL 加一束 776 nm 阶梯光（5P3/2 → 5D5/2），失谐 30 MHz、500 MHz、100 GHz 三档，3 G，30 µK，101 个输出。 |
