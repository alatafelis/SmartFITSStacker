# Smart FITS Stacker (SFStacker)

A free FITS stacking app for smart telescopes (ZWO Seestar, DWARF / DRACO). Windows, single exe, no installation.

**[Download the latest release](https://github.com/alatafelis/SmartFITSStacker/releases/latest)**

![Smart FITS Stacker – rejected subs on the left, stack result and selected frame side by side](docs/screenshot.png)

## Features

- **Automatic sub rejection** – frames with clouds, haze, trailed stars, bad focus, high noise or few stars are compared with a reference frame and rejected. Thresholds can be adjusted and every decision is shown on the thumbnail (with the reason), so you can override it.
- **Reference frame chosen automatically** from star count and sharpness.
- **Mosaics** – panels are aligned and joined automatically; clouds are also checked across overlapping panels.
- **Several nights and pre-stacked files** – Seestar, DWARF and AstroWizard stacks are recognised and weighted by their sub count; duplicates of the same night are skipped.
- **Find overlapping FITS** across folders.
- **Lens distortion correction** from the stars of all frames.
- **Comet mode** – star-aligned, comet-aligned and combined images in one run.
- **2x drizzle**, **GPU stacking**, **live preview** while stacking.
- Japanese / English UI.

## Usage

Unzip and run `SmartFITSStacker.exe`, then open a folder of FITS files. See `README_EN.txt` in the zip for details.

Windows may show a SmartScreen warning on first launch because the exe is not signed: click "More info" → "Run anyway".

## Building

Rust 1.97 or later. The Windows exe is built with the GNU toolchain (mingw-w64, incl. `windres` for the icon):

```bash
rustup target add x86_64-pc-windows-gnu
cargo build --release --target x86_64-pc-windows-gnu -p fitstack
# -> target/x86_64-pc-windows-gnu/release/SmartFITSStacker.exe
```

A Linux build (`cargo build --release -p fitstack`) runs too and is used for testing. Developer notes (Japanese) are in `HANDOVER.md`.

## License

GPL-3.0-or-later. Copyright (C) 2026 asuka ([@alatafelis](https://x.com/alatafelis)).
Images you create with the program are yours; the GPL does not apply to them.

Developed with the help of Claude (Anthropic).

---

## 日本語

スマート望遠鏡（Seestar、DWARF）で撮った FITS をまとめて選別・スタックする無料ソフトです。Windows 用、exe ひとつで動き、インストールは不要です。

- 雲・もや・星像の流れ・ピンぼけのフレームを、リファレンスと比べて自動で除外（理由をサムネイルに表示、手動で切り替え可）
- モザイク、複数の夜やスタック済みファイルの合成、重なる FITS の検索
- レンズ歪み補正、彗星モード、ドリズル2倍、GPU スタック、スタック中の途中経過表示

ダウンロードは [Releases](https://github.com/alatafelis/SmartFITSStacker/releases/latest) から。使い方は zip 内の `README.txt` を見てください。初回起動時に Windows の警告が出たら「詳細情報」→「実行」を押してください。

ライセンスは GPL-3.0（またはそれ以降）。作成した画像の著作権は利用者にあります。
