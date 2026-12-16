#!/usr/bin/env bash
# エンジンごとのモデル資産を取得する（setup_assets.ps1 の Linux・macOS 版）。
#
# **主な対象は Linux（主に Docker）**。engine_manager は Windows 以外で一律この
# スクリプトを呼ぶ。macOS（Apple Silicon）は既定のステップ（KanariaModel・SmartTurn・
# UnidicDictIfInstalled・VoicevoxRuntime・VerifyAssets）に対応する。VoicevoxRuntime は
# uname で分岐して macOS 用の ONNX Runtime を取る。ほかのエンジンの資産には Linux 向けの
# バイナリ（audio-*-bin-linux-x64-cuda*.zip など）があり、macOS では動かないものがある。
#
# Windows 版と同じステップ名を受け付ける。engine_manager が OS を見てどちらを呼ぶか
# 決めるので、ステップ名は両者で一致させること。
#
#   bash scripts/setup_assets.sh --only SenseVoiceModel
#   bash scripts/setup_assets.sh --only TsukasaVendor
set -euo pipefail

case "$(uname -s)" in
    Linux) ;;
    Darwin)
        printf '[info] macOS: 既定のステップ（ASR・smart-turn・VOICEVOX ランタイム）に対応しています。ほかのエンジンの資産には Linux 向けのものがあります。\n' >&2 ;;
    *) printf '[warn] このスクリプトは Linux・macOS 向けです（検出: %s）。取得するバイナリはこの OS では動きません。\n' "$(uname -s)" >&2 ;;
esac

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${MAAI_SDS_DATA_ROOT:-$APP_ROOT}"
TMP_ROOT="${PROJECT_ROOT}/tmp/setup_assets"
# sherpa-onnx のビルド済みパッケージを置いている GitHub リポジトリ（Releases）。フォークでは差し替える
RELEASE_REPO="${MAAI_SDS_RELEASE_REPO:-MaAI-Kyoto/MaAI-SDS}"
VENV_PYTHON="${MAAI_SDS_VENV_PYTHON:-$APP_ROOT/.venv/bin/python}"
VOICEVOX_RUNTIME="${MAAI_SDS_VOICEVOX_RUNTIME:-$PROJECT_ROOT/voicevox_runtime}"
ONLY=""
TSUKASA_REPO="Respair/Tsukasa_Speech"
QWEN3_ONNX_TAR="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"

step() { printf '\n=== %s ===\n' "$1"; }
ok()   { printf '[ok] %s\n' "$1"; }
warn() { printf '[warn] %s\n' "$1"; }
die()  { printf '[error] %s\n' "$1" >&2; exit 1; }

# SHA-256 を出す。sha256sum は Linux と新しい macOS にしか無いので、無ければ shasum（macOS に必ずある）。
sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$1" | awk '{print $1}'
    else
        shasum -a 256 -- "$1" | awk '{print $1}'
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY="${2:-}"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

download() {
    local url="$1" dest="$2"
    mkdir -p "$(dirname "$dest")"
    printf '[get] %s\n' "$url"
    # 途中で切れても続きから取り直す（-C -）。--retry-all-errors が無いと、転送の途中で接続が切れた場合
    # （curl のエラー 56 など）は再試行されない。60 秒ほとんど進まなければ切って再試行する。
    curl -L --fail --retry 5 --retry-all-errors --retry-delay 5 -C - --speed-limit 1024 --speed-time 60 --connect-timeout 30 -o "${dest}.part" "$url"
    mv -f "${dest}.part" "$dest"
}

# GitHub Releases の latest から glob に合う資産 URL を 1 件出す。
github_release_asset_url() {
    local repo="$1" pattern="$2"
    local py="$VENV_PYTHON"
    [ -x "$py" ] || py="$(command -v python3 || true)"
    [ -n "$py" ] || return 1
    "$py" - "$repo" "$pattern" <<'PY'
import fnmatch, json, sys, urllib.request

# `releases/latest` は使えない。VOICEVOX/onnxruntime-builder では latest が
# 1.17.3（2025-03）を指したまま 1.23.2（2026-07）が出ており、古い方を掴む。
# 全リリースを published_at の新しい順に見て、最初に一致した資産を返す。
# draft は資産が揃っていないことがあるので除く。
repo, pattern = sys.argv[1], sys.argv[2]
url = f"https://api.github.com/repos/{repo}/releases?per_page=100"
req = urllib.request.Request(url, headers={"User-Agent": "maai-sds-setup"})
with urllib.request.urlopen(req, timeout=30) as response:
    releases = json.load(response)
releases = [r for r in releases if not r.get("draft")]
releases.sort(key=lambda r: r.get("published_at") or "", reverse=True)
for release in releases:
    for asset in release.get("assets") or []:
        name = asset.get("name") or ""
        if fnmatch.fnmatch(name, pattern):
            print(asset["browser_download_url"])
            sys.exit(0)
sys.exit(1)
PY
}

# k2-fsa の release tarball を取得してデータルート直下へ展開する。
get_sherpa_tarball() {
    local tar_name="$1" marker="$2"
    local dir_name="${tar_name%.tar.bz2}"
    local target="${PROJECT_ROOT}/${dir_name}"
    if [ -e "${target}/${marker}" ]; then
        ok "既にあるためスキップ: ${dir_name}"
        return 0
    fi
    mkdir -p "${TMP_ROOT}"
    local archive="${TMP_ROOT}/${tar_name}"
    download "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${tar_name}" "$archive"
    tar -xf "${archive}" -C "${PROJECT_ROOT}"
    rm -f "${archive}"
    [ -e "${target}/${marker}" ] || die "展開後も ${marker} が見つかりません: ${target}"
    ok "配置完了: ${dir_name}"
}

install_nemotron_preprocessor() {
    local model_dir="$1"
    local asset_dir="${APP_ROOT}/assets/nemotron-3.5-asr-streaming-preprocessor"
    local file source destination expected source_hash destination_hash
    local updated=0
    [ -d "$model_dir" ] || die "Nemotron model directory が見つかりません: ${model_dir}"

    for file in preprocessor.onnx preprocessor.export.onnx.data; do
        case "$file" in
            preprocessor.onnx) expected="a21d8788d37a71cef45050988bd9bbd4b19112e60bd7958d52ce1cfe314963c1" ;;
            preprocessor.export.onnx.data) expected="272f9ed95b43e15437df20b7d124daa6a8c831d8cdde3f40e6e71ec3acd06e38" ;;
        esac
        source="${asset_dir}/${file}"
        destination="${model_dir}/${file}"
        [ -f "$source" ] || die "Nemotron preprocessor asset が見つかりません: ${source}"
        source_hash="$(sha256_of "$source")"
        [ "$source_hash" = "$expected" ] || die "Nemotron preprocessor asset の SHA-256 が不正です: ${source}"
        destination_hash=""
        if [ -f "$destination" ]; then
            destination_hash="$(sha256_of "$destination")"
        fi
        if [ "$destination_hash" != "$source_hash" ]; then
            cp -f -- "$source" "$destination"
            updated=1
        fi
    done
    if [ "$updated" -eq 1 ]; then
        ok "Nemotron preprocessor 配置: ${model_dir}"
    fi
}

invoke_sherpa_prebuilt() {
    step "カスタム sherpa-onnx プリビルド"

    # 公式 v1.13.5 + MaAI パッチ（NeMo mel 再計算 / max_symbols=30）。
    # 展開先は vendor/sherpa_onnx_prebuilt/。site-packages へ入れるのは
    # engine_manager の _restore_sherpa_snapshot（uv sync の後に走る）。
    # 生成は scripts/build_sherpa_prebuilt_linux.sh（CUDA devel コンテナ内）。
    # 展開先は PROJECT_ROOT（Docker ではホストのリポジトリ /host_repo）ではなく APP_ROOT。
    # _restore_sherpa_snapshot は REPO_ROOT（= APP_ROOT。Docker では /app）を見るので、
    # PROJECT_ROOT に置くと写し直されず、しかもホストの vendor/ に Linux 用のビルドが入り、
    # ホストの setup_env.ps1 がそれを Windows の venv へ写してしまう。
    local target="${APP_ROOT}/vendor/sherpa_onnx_prebuilt"
    if [ -d "${target}/sherpa_onnx" ]; then
        ok "既にあるためスキップ: ${target}"
        return 0
    fi

    if [ "$(uname -s)" != "Linux" ]; then
        ok "配布物は Linux x86_64 向けです（検出: $(uname -s)）。取得せず PyPI 版を使います。"
        # Nemotron ONNX はパッチ入りのビルドが無いと動かない。この PC でビルドして入れる手順を案内する。
        if [ "$(uname -s)" = "Darwin" ]; then
            ok "Nemotron ONNX を使うなら bash scripts/upgrade_sherpa_onnx.sh でこの Mac 用にビルドして入れてください（数分かかります）。"
        fi
        return 0
    fi

    # 配布物は CPython 3.11 の拡張。他の版では読めないので取りに行かない。
    local abi=""
    if [ -x "${VENV_PYTHON:-}" ]; then
        abi="$("${VENV_PYTHON}" -c 'import sys;print(f"cp{sys.version_info.major}{sys.version_info.minor}")' 2>/dev/null || true)"
    elif command -v python3 >/dev/null 2>&1; then
        abi="$(python3 -c 'import sys;print(f"cp{sys.version_info.major}{sys.version_info.minor}")' 2>/dev/null || true)"
    fi
    if [ -n "$abi" ] && [ "$abi" != "cp311" ]; then
        ok "配布物は cp311 向けです（検出: ${abi}）。取得せず PyPI 版を使います。"
        return 0
    fi

    local url="${MAAI_SDS_SHERPA_PREBUILT_URL:-}"
    if [ -z "$url" ]; then
        url="$(github_release_asset_url "$RELEASE_REPO" "sherpa_onnx_prebuilt_*linux_x86_64*.zip" || true)"
    fi
    if [ -z "$url" ]; then
        ok "配布物が見つかりませんでした。PyPI 版を使います（品質は落ちます）。"
        return 0
    fi

    local zip="${TMP_ROOT}/$(basename "${url%%\?*}")"
    download "$url" "$zip"
    local ex="${TMP_ROOT}/sherpa_prebuilt_extract"
    rm -rf "$ex"; mkdir -p "$ex"
    unzip -q "$zip" -d "$ex"
    rm -f "$zip"

    # ZIP 直下が sherpa_onnx/ か、1 段フォルダを噛んでいるかの両方を許容する。
    local root="$ex"
    if [ ! -d "${root}/sherpa_onnx" ]; then
        root="$(find "$ex" -mindepth 1 -maxdepth 1 -type d -exec test -d '{}/sherpa_onnx' \; -print | head -1)"
    fi
    if [ -z "$root" ] || [ ! -d "${root}/sherpa_onnx" ]; then
        rm -rf "$ex"
        die "ZIP 内に sherpa_onnx/ が見つかりません: ${url}"
    fi

    mkdir -p "$target"
    cp -a "$root"/. "$target"/
    rm -rf "$ex"
    local label="(版不明)"
    [ -f "${target}/VERSION.txt" ] && label="$(cat "${target}/VERSION.txt")"
    ok "配置完了: ${target} (${label})"
}

host_python() {
    if [ -x "${VENV_PYTHON}" ]; then
        printf '%s' "${VENV_PYTHON}"
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    die "python が見つかりません（.venv か PATH 上の python3）"
}

invoke_qwen3_onnx_modelscope() {
    local variant="$1"
    local py
    py="$(host_python)"
    "${py}" -B "${APP_ROOT}/scripts/download_qwen3_onnx.py" --root "${PROJECT_ROOT}" --variant "${variant}"
}

invoke_qwen3_asr_onnx_model() {
    step "Qwen3-ASR 0.6B int8（qwen3-asr-onnx）"
    get_sherpa_tarball "$QWEN3_ONNX_TAR" "conv_frontend.onnx"
}

invoke_qwen3_asr_onnx_fp32_model() {
    step "Qwen3-ASR 0.6B fp32（ModelScope）"
    invoke_qwen3_onnx_modelscope "0.6b-fp32"
}

invoke_qwen3_asr_onnx_17b_model() {
    step "Qwen3-ASR 1.7B int8（ModelScope）"
    invoke_qwen3_onnx_modelscope "1.7b-int8"
}

invoke_sherpa_models() {
    step "sherpa-onnx 日本語 zipformer（ReazonSpeech。既定の ASR）"
    # Qwen3-ASR ONNX と Nemotron ONNX は、エンジン管理で選んだときだけ取る。
    get_sherpa_tarball "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2" "tokens.txt"
}

invoke_nemotron_onnx_models() {
    step "Nemotron 3.5 streaming ONNX（80/320/560/1120 ms int8）"
    local ms dir_name
    for ms in 80 320 560 1120; do
        dir_name="sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-${ms}ms-int8-2026-06-11"
        get_sherpa_tarball "${dir_name}.tar.bz2" "encoder.int8.onnx"
        install_nemotron_preprocessor "${PROJECT_ROOT}/${dir_name}"
    done
}

# speech.cpp（MIT）。Linux の GPU は Vulkan。libvulkan が無い環境（多くの Docker イメージ）では CPU 版を入れる。
# macOS（Apple Silicon）は公式の Metal 版を入れる。
# 版を上げるときは src/maai_sds/speechcpp.py の VERSION と setup_assets.ps1 もそろえる。
SPEECHCPP_VERSION="0.19.0"
SPEECHCPP_SHA256_VULKAN="f5c0044cb6ecc8b6976a9df31d936461d5b11a35f2263c8f33073e924ad03dea"
SPEECHCPP_SHA256_CPU="192bd0e342ead8b83df713b30421ef0566b317293d0891fa73ebf007734fb7c2"
SPEECHCPP_SHA256_MACOS_METAL="f5d769da192f0fdc99ae6e9d671ce235ba21348f9728238b32955aa16ccb9e20"

invoke_speechcpp_runtime() {
    if [ "$(uname -s)" = "Darwin" ]; then
        step "speech.cpp ${SPEECHCPP_VERSION}（macOS arm64・Metal）"
    else
        step "speech.cpp ${SPEECHCPP_VERSION}（Linux x64）"
    fi
    # 実行ファイルはアプリ側（Docker ではイメージ内の /app）に置く。モデルはデータの置き場に置く。
    local dir="${APP_ROOT}/vendor/speechcpp"
    local exe="${dir}/speech"
    if [ -x "$exe" ] && "$exe" --version 2>/dev/null | grep -q "speech.cpp ${SPEECHCPP_VERSION}"; then
        ok "既にあるためスキップ: ${exe}"
        return 0
    fi
    local platform flavor sum
    if [ "$(uname -s)" = "Darwin" ]; then
        # 以前は macOS でも Linux 版を取り、「cannot execute binary file」で止まっていた。
        # 公式の macOS 版は Apple Silicon（arm64）の Metal 版だけ。
        if [ "$(uname -m)" != "arm64" ]; then
            die "speech.cpp の macOS 版は Apple Silicon（arm64）用だけです（検出: $(uname -m)）"
        fi
        platform="macos-arm64"; flavor="metal"; sum="${SPEECHCPP_SHA256_MACOS_METAL}"
    else
        if [ "${MAAI_SDS_SPEECHCPP_FLAVOR:-}" = "cuda" ]; then
            build_speechcpp_cuda "$dir"
            return 0
        fi
        platform="linux-x64"; flavor="cpu"; sum="${SPEECHCPP_SHA256_CPU}"
        if [ "${MAAI_SDS_SPEECHCPP_FLAVOR:-}" = "vulkan" ] || { [ -z "${MAAI_SDS_SPEECHCPP_FLAVOR:-}" ] && ldconfig -p 2>/dev/null | grep -q "libvulkan.so.1"; }; then
            flavor="vulkan"; sum="${SPEECHCPP_SHA256_VULKAN}"
        fi
    fi
    local url="https://github.com/nyosegawa/speech.cpp/releases/download/v${SPEECHCPP_VERSION}/speech-${SPEECHCPP_VERSION}-${platform}-${flavor}.zip"
    mkdir -p "${TMP_ROOT}"
    local zip="${TMP_ROOT}/speechcpp-${platform}.zip"
    download "$url" "$zip"
    local got
    got="$(sha256_of "$zip")"
    if [ "$got" != "$sum" ]; then
        rm -f "$zip"
        die "speech.cpp の zip の SHA-256 が違います: ${got}（期待値 ${sum}）"
    fi
    rm -rf "$dir"
    mkdir -p "$dir"
    unzip -q -o "$zip" -d "$dir"
    rm -f "$zip"
    chmod +x "$exe"
    "$exe" --version >/dev/null || die "speech.cpp を起動できません: ${exe}"
    ok "配置完了（${flavor}）: ${exe}"
}

# CUDA 版をソースから作る（GPU 版の Docker イメージ用。MAAI_SDS_SPEECHCPP_FLAVOR=cuda）。
# Docker Desktop（WSL2）のコンテナでは NVIDIA の Vulkan ドライバーが使えず、配布の Vulkan 版は CPU で
# 動いてしまう。CUDA はコンテナでも使えるので、speech.cpp を GGML_CUDA で作る。speech.cpp の公式では
# CUDA 版は「ビルドは通るが確認も配布もしていない」扱いなので、版を固定し、Vulkan 版と同じ文字起こしに
# なることを確かめて使っている。nvcc（CUDA の devel イメージ）と cmake・ninja・git が要る。
# GGML_NATIVE=OFF：ビルドした PC の CPU 専用の命令に寄せず、どの x86-64（AVX2）でも動くようにする。
SPEECHCPP_CUDA_ARCHS="${MAAI_SDS_SPEECHCPP_CUDA_ARCHS:-75-real;80-real;86-real;89-real;90-real;120-real;120-virtual}"

build_speechcpp_cuda() {
    local dir="$1"
    command -v nvcc >/dev/null || die "nvcc がありません（CUDA の devel イメージで実行してください）"
    local src="${TMP_ROOT}/speechcpp-src"
    rm -rf "$src"
    mkdir -p "${TMP_ROOT}"
    git clone -q --recurse-submodules --depth 1 --shallow-submodules --branch "v${SPEECHCPP_VERSION}" \
        https://github.com/nyosegawa/speech.cpp.git "$src"
    # ggml の CUDA の ssm_conv は、チャンネル数が 128 の倍数でないと GGML_ASSERT で止まる。speech.cpp の
    # FastConformer（Haas-ja など）がこれに当たるので、どんな形でも動く版へ回すパッチを当てる。
    local patch
    for patch in "${APP_ROOT}/scripts/speechcpp_patches/"*.patch; do
        git -C "$src/ggml" apply "$patch" || die "パッチを当てられません: ${patch}"
    done
    # ビルドする場（docker build）には GPU のドライバーが無く libcuda.so.1 が無い。リンクだけは CUDA の
    # スタブで通す（実行時はコンテナに渡されるドライバーの libcuda を使う）。確認用のプログラムは
    # 作らず、speech だけを作る。
    local stubs="${TMP_ROOT}/cuda-stubs"
    mkdir -p "$stubs"
    ln -sf "$(dirname "$(command -v nvcc)")/../lib64/stubs/libcuda.so" "$stubs/libcuda.so.1"
    cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${SPEECHCPP_CUDA_ARCHS}" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,${stubs}" \
        -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,${stubs}" >/dev/null
    cmake --build "$src/build" --target speech -j "${MAAI_SDS_BUILD_JOBS:-$(nproc)}"
    rm -rf "$dir"
    mkdir -p "$dir"
    # speech は libspeech と ggml を静的に取り込んでいるので、これ 1 つでよい
    cp -a "$src/build/speech" "$dir/"
    rm -rf "$src" "$stubs"
    # ドライバーの無いビルドの場では起動できない（libcuda.so.1 が要る）ので、ここではできたかだけを見る
    [ -x "$dir/speech" ] || die "speech.cpp（CUDA 版）ができていません: ${dir}/speech"
    ok "配置完了（cuda、ソースからビルド）: ${dir}/speech"
}

invoke_speechcpp_pull() {
    local model="$1"
    local exe="${APP_ROOT}/vendor/speechcpp/speech"
    [ -x "$exe" ] || invoke_speechcpp_runtime
    local models="${MAAI_SDS_SPEECHCPP_MODELS:-${PROJECT_ROOT}/speechcpp_models}"
    mkdir -p "$models"
    SPEECH_MODEL_DIR="$models" "$exe" pull "$model" || die "speech.cpp のモデルを取得できません: ${model}"
    ok "取得済み: ${model}"
}

invoke_speechcpp_asr_model() {
    step "speech.cpp の ASR モデル（Haas-ja v1.0）"
    invoke_speechcpp_pull "haas-ja-v1.0"
}

invoke_speechcpp_irodori_model() {
    step "speech.cpp の TTS モデル（Irodori-TTS v4.1 Small MF・q8_0）"
    invoke_speechcpp_pull "irodori-tts-mf:q8_0"
}

invoke_speechcpp_irodori_v5_model() {
    step "speech.cpp の TTS モデル（Irodori-TTS v5 Small MF・q8_0）"
    invoke_speechcpp_runtime  # v5 は speech.cpp 0.16.0 以降でしか動かない。古い版が入っていれば入れ替える
    invoke_speechcpp_pull "irodori-tts-v5-mf:q8_0"
}

invoke_speechcpp_irodori_v5_pdd_model() {
    step "speech.cpp の TTS モデル（Irodori-TTS v5 Small PDD 4-step・q8_0）"
    invoke_speechcpp_runtime  # PDD は speech.cpp 0.19.0 以降でしか動かない
    invoke_speechcpp_pull "irodori-tts-v5-pdd4:q8_0"
}

# Irodori の Yomi-MF。speech.cpp のカタログに無いので、アプリと同じ取り方で speechcpp_models に置く。
invoke_speechcpp_irodori_yomi_model() {
    step "speech.cpp の TTS モデル（Irodori-TTS v4.1 Small MF Yomi・q8_0）"
    [ -x "${VENV_PYTHON}" ] || die ".venv が無いため Yomi-MF を取得できません（先に uv sync すること）"
    "${VENV_PYTHON}" -B -c "from maai_sds.speechcpp import resolve_irodori_model; print(resolve_irodori_model('yomi-mf', print))"
    ok "取得済み: Irodori Yomi-MF"
}

# irodori-cpu（Irodori v5 を CPU だけで動かす実行系。Apache-2.0）。公式の配布物には AVX2 向けの速い処理がまだ
# 入っていない（0.1.7）ので、版を固定してソースからビルドする（十数秒〜数分）。git・cmake・C++17 のコンパイラーが要る。
# 版を上げるときは src/maai_sds/irodori_cpu.py の VERSION と setup_assets.ps1 の値もそろえる。
IRODORI_CPU_VERSION="0.1.8"
IRODORI_CPU_COMMIT="fe0b20cfbd13152a516fe76c061aa16d556d6adc"

invoke_irodori_cpu_runtime() {
    step "irodori-cpu ${IRODORI_CPU_VERSION}（ソースからビルド）"
    local dir="${PROJECT_ROOT}/vendor/irodori-cpu"
    local exe="${dir}/irodori-cpu"
    if [ -x "$exe" ] && [ "$(cat "${dir}/BUILD.txt" 2>/dev/null)" = "${IRODORI_CPU_COMMIT}" ] && "$exe" --version >/dev/null 2>&1; then
        ok "既にあるためスキップ: ${exe}"
        return 0
    fi
    local tool
    for tool in git cmake; do
        command -v "$tool" >/dev/null || die "irodori-cpu のビルドに ${tool} が要ります（Ubuntu: sudo apt install git cmake build-essential、macOS: brew install cmake）"
    done
    command -v c++ >/dev/null || command -v g++ >/dev/null || die "irodori-cpu のビルドに C++ のコンパイラーが要ります（Ubuntu: sudo apt install build-essential、macOS: xcode-select --install）"
    local src="${TMP_ROOT}/irodori-cpu-src"
    rm -rf "$src"
    mkdir -p "${TMP_ROOT}"
    git clone -q https://github.com/nyosegawa/irodori-cpu "$src"
    git -C "$src" checkout -q "${IRODORI_CPU_COMMIT}"
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$src/build" --target irodori-cpu -j "${MAAI_SDS_BUILD_JOBS:-$(getconf _NPROCESSORS_ONLN)}"
    mkdir -p "$dir"
    cp -f "$src/build/irodori-cpu" "$exe"
    cp -f "$src/LICENSE" "${dir}/LICENSE.txt"
    rm -rf "$src"
    "$exe" --version >/dev/null || die "irodori-cpu を起動できません: ${exe}"
    printf '%s\n' "${IRODORI_CPU_COMMIT}" > "${dir}/BUILD.txt"
    ok "配置完了: ${exe}"
}

# モデルのファイルも置き場所も speech.cpp の v5 Small MF と同じ。どちらかで取ってあれば取り直さない。
invoke_irodori_cpu_model() {
    step "irodori-cpu の TTS モデル（Irodori-TTS v5 Small MF・q8_0）"
    local models="${MAAI_SDS_SPEECHCPP_MODELS:-${PROJECT_ROOT}/speechcpp_models}"
    mkdir -p "$models"
    SPEECH_MODEL_DIR="$models" "${PROJECT_ROOT}/vendor/irodori-cpu/irodori-cpu" pull "irodori-tts-v5-mf:q8_0" \
        || die "irodori-cpu のモデルを取得できません"
    ok "取得済み: irodori-tts-v5-mf:q8_0"
}

# Phonon 40M ja（非商用の CC BY-NC 4.0。利用条件への同意と Hugging Face へのログインが要る）。
invoke_phonon_model() {
    step "Phonon 40M ja（ptts）"
    [ -x "${VENV_PYTHON}" ] || die ".venv が無いため Phonon を取得できません（先に uv sync すること）"
    "${VENV_PYTHON}" -B -m maai_sds.tts.engines_phonon "${PROJECT_ROOT}/phonon_models/phonon-40m-ja" \
        || die "Phonon のモデルを取得できません（上の案内を参照）"
    ok "取得済み: Phonon 40M ja"
}

invoke_smart_turn() {
    step "smart-turn ONNX"
    local target="${PROJECT_ROOT}/smart-turn-v3.2-gpu.onnx"
    if [ -e "$target" ]; then
        ok "既にあるためスキップ: ${target}"
        return 0
    fi
    download "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-gpu.onnx" "$target"
    ok "配置完了: ${target}"
}

# Kanaria v1.0（Parakeet 社、Apache-2.0）。Hugging Face の版を固定し、SHA-256 で確かめる。
invoke_kanaria_model() {
    step "Kanaria v1.0 ONNX（kanaria-onnx）"
    local dir="${PROJECT_ROOT}/sherpa-onnx-kanaria-v1.0"
    local base="https://huggingface.co/Parakeet-Inc/kanaria/resolve/f3a3e7d8d36931e281bebc41764d705b64895339/onnx/v1_0"
    local name sum got tmp
    mkdir -p "${TMP_ROOT}" "$dir"
    while read -r name sum; do
        if [ -f "${dir}/${name}" ] && [ "$(sha256_of "${dir}/${name}")" = "$sum" ]; then
            ok "既にあるためスキップ: ${dir}/${name}"
            continue
        fi
        tmp="${TMP_ROOT}/kanaria-${name}"
        download "${base}/${name}" "$tmp" </dev/null
        got="$(sha256_of "$tmp")"
        if [ "$got" != "$sum" ]; then
            rm -f "$tmp"
            die "Kanaria の ${name} の SHA-256 が違います: ${got}（期待値 ${sum}）"
        fi
        mv -f "$tmp" "${dir}/${name}"
    done <<'FILES'
encoder.q8.onnx 462b7554baad4a64ec9272cfe5126904c296c5be7e6ca6ada9aa4709d33af115
decoder.onnx c707b1ec5a984187731492ffe7fdcf71d07c3100d00994df95407dd0814b456b
joiner.onnx d5adbd7cc44de800307c89b55dfc3f6aa7888b071c553e367618c563d5f9071e
tokens.txt 591d1ef10411dda0bda1d01c3d7f17d3e6b9bdf4127b617186fae724fd1ba254
FILES
    ok "配置完了: ${dir}"
}

invoke_sensevoice_model() {
    step "SenseVoiceSmall ONNX（sensevoice-onnx）"
    # **2024-07-17 を使うこと**。同名の 2025-09-09 は広東語ファインチューンで、
    # 日本語音声を簡体字で書き起こす（実測 CER 0.79）。
    get_sherpa_tarball "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2" "model.int8.onnx"
}

invoke_parakeet_ja_model() {
    step "Parakeet TDT-CTC 0.6B 日本語 ONNX（parakeet-onnx）"
    get_sherpa_tarball "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8.tar.bz2" "model.int8.onnx"
}

invoke_funasr_nano_model() {
    step "Fun-ASR-Nano-2512 ONNX（funasr-nano-onnx）"
    get_sherpa_tarball "sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2" "llm.int8.onnx"
}

invoke_cohere_asr_model() {
    step "Cohere Transcribe 14 言語 ONNX（cohere-asr-onnx）"
    get_sherpa_tarball "sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01.tar.bz2" "tokens.txt"
}

invoke_unidic_dict() {
    # unidic は tts-kokoro の extra でだけ入る。既定の実行（引数 if-installed）では、入っていなければ飛ばす
    # （Kokoro はエンジン管理の「適用」で入れ、そのとき --only UnidicDict で辞書を取る）。Windows 版と同じ。
    step "unidic 辞書"
    [ -x "${VENV_PYTHON}" ] || { warn ".venv が無いためスキップ（先に uv sync すること）"; return 0; }
    if [ "${1:-}" = "if-installed" ] && ! "${VENV_PYTHON}" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('unidic') else 1)" 2>/dev/null; then
        echo "[skip] unidic が入っていない（Kokoro を入れていない）ので取らない"
        return 0
    fi
    if "${VENV_PYTHON}" -c "import unidic,os,sys; sys.exit(0 if os.path.exists(os.path.join(unidic.DICDIR,'dicrc')) else 1)" 2>/dev/null; then
        ok "既にあるためスキップ: unidic 辞書"
        return 0
    fi
    "${VENV_PYTHON}" -m unidic download
    ok "配置完了: unidic 辞書"
}

invoke_tsukasa_vendor() {
    step "Tsukasa-HF ベンダーディレクトリ"
    local target="${PROJECT_ROOT}/Tsukasa-HF"
    # importable.py だけでは、途中で止まったダウンロード（text_utils.py などが無い）をずっとスキップしてしまう
    local f missing=0
    for f in importable.py text_utils.py utils.py models.py Models/Style_Tsukasa_v02/Top_ckpt_24khz.pth; do
        [ -e "${target}/${f}" ] || missing=1
    done
    if [ "$missing" = 0 ]; then ok "既にあるためスキップ: Tsukasa-HF/"; return 0; fi
    [ -x "${VENV_PYTHON}" ] || die ".venv が無いため Tsukasa-HF を取得できません（先に uv sync すること）"
    "${VENV_PYTHON}" - "$target" "$TSUKASA_REPO" <<'PY'
import sys
from huggingface_hub import snapshot_download
target, repo = sys.argv[1], sys.argv[2]
print(snapshot_download(repo_id=repo, local_dir=target, token=False))
PY
    ok "ダウンロード完了: Tsukasa-HF/"
}

# VOICEVOX 版 ONNX Runtime（Linux x64）。CUDA 版があればそれを取る。
install_voicevox_ort_linux() {
    local rt="$1"
    local so_target="${rt}/onnxruntime/lib/libvoicevox_onnxruntime.so"
    local so_alt="${rt}/onnxruntime/lib/libvoicevox_onnxruntime.so.1"
    # 「あればスキップ」だけでは古い版が残り続ける。1.17.3 の CUDA ビルドは
    # Blackwell（compute capability 12.0）のカーネルを持たず推論できない。
    # 版は libvoicevox_onnxruntime.so.<version> というファイル名が持っている。
    local needs_fetch=0
    if [ -e "$so_target" ] || [ -e "$so_alt" ]; then
        local found_ver
        found_ver="$(ls -1 "${rt}/onnxruntime/lib/" 2>/dev/null | sed -n -e 's/^libvoicevox_onnxruntime\.so\.\([0-9][0-9.]*\)$/\1/p' | sort -V | tail -n 1)"
        if [ -z "$found_ver" ]; then
            warn "既存 ORT の版をファイル名から読めなかったので取り直します"
            needs_fetch=1
        elif [ "$(printf '1.23.0\n%s\n' "$found_ver" | sort -V | head -n 1)" != "1.23.0" ]; then
            warn "既存の ONNX Runtime が古い（${found_ver}）。Blackwell 世代の GPU では"
            warn "カーネルが無く推論できないため取り直します。"
            needs_fetch=1
        fi
    else
        needs_fetch=1
    fi
    if [ "$needs_fetch" -eq 0 ]; then
        ok "既にあるためスキップ: ${rt}/onnxruntime/lib/ (${found_ver:-?})"
    else
        # 種類を変えた場合に使われないプロバイダが残らないよう、先に消す。
        rm -f "${rt}"/onnxruntime/lib/libvoicevox_onnxruntime*.so*
        local url=""
        url="$(github_release_asset_url "VOICEVOX/onnxruntime-builder" "voicevox_onnxruntime-linux-x64-cuda-*.tgz" || true)"
        if [ -z "$url" ]; then
            url="$(github_release_asset_url "VOICEVOX/onnxruntime-builder" "voicevox_onnxruntime-linux-x64-*.tgz" || true)"
        fi
        [ -n "$url" ] || die "VOICEVOX Linux onnxruntime のリリース資産が見つかりません"
        mkdir -p "${TMP_ROOT}"
        local tgz="${TMP_ROOT}/voicevox_onnxruntime.tgz"
        download "$url" "$tgz"
        local ex="${TMP_ROOT}/ort_extract"
        rm -rf "$ex"
        mkdir -p "$ex"
        tar -xzf "$tgz" -C "$ex"
        rm -f "$tgz"
        local src
        src="$(find "$ex" -name 'libvoicevox_onnxruntime.so*' -type f | head -n 1 || true)"
        [ -n "$src" ] || die "tgz 内に libvoicevox_onnxruntime.so が見つかりません"
        mkdir -p "$(dirname "$so_target")"
        cp -a "$(dirname "$src")/." "$(dirname "$so_target")/"
        rm -rf "$ex"
        ok "配置完了: $(dirname "$so_target")"
    fi
}

# VOICEVOX 版 ONNX Runtime（macOS・Apple Silicon）。VOICEVOX Core の macOS 版は CPU だけで動く。
# 版は 1.17.3 に固定する。Linux で 1.23 系を選ぶのは Blackwell 世代の GPU のためで、CPU だけの macOS には
# 関係なく、M4 Max では 1.17.3 の方が 1.23.2 より長い文で約 25 % 速かった。
VOICEVOX_ORT_MACOS_VERSION="1.17.3"
install_voicevox_ort_macos() {
    local rt="$1"
    local ver="$VOICEVOX_ORT_MACOS_VERSION"
    local lib="${rt}/onnxruntime/lib"
    local target="${lib}/libvoicevox_onnxruntime.dylib"
    if [ "$(uname -m)" != "arm64" ]; then
        die "VOICEVOX の macOS 版 ONNX Runtime は Apple Silicon（arm64）用だけです（検出: $(uname -m)）"
    fi
    if [ -e "${lib}/libvoicevox_onnxruntime.${ver}.dylib" ]; then
        # 実体を指すリンク。フォルダーを写すとリンクが落ちることがあるので、無ければ作り直す
        [ -e "$target" ] || ln -sf "libvoicevox_onnxruntime.${ver}.dylib" "$target"
        ok "既にあるためスキップ: ${lib}/ (${ver})"
        return 0
    fi
    local url="https://github.com/VOICEVOX/onnxruntime-builder/releases/download/voicevox_onnxruntime-${ver}/voicevox_onnxruntime-osx-arm64-${ver}.tgz"
    mkdir -p "${TMP_ROOT}"
    local tgz="${TMP_ROOT}/voicevox_onnxruntime.tgz"
    download "$url" "$tgz"
    local ex="${TMP_ROOT}/ort_extract"
    rm -rf "$ex"
    mkdir -p "$ex"
    tar -xzf "$tgz" -C "$ex"
    rm -f "$tgz"
    local src
    src="$(find "$ex" -name "libvoicevox_onnxruntime.${ver}.dylib" -type f | head -n 1 || true)"
    [ -n "$src" ] || die "tgz 内に libvoicevox_onnxruntime.${ver}.dylib が見つかりません"
    rm -f "${lib}"/libvoicevox_onnxruntime*
    mkdir -p "$lib"
    cp -a "$(dirname "$src")/." "${lib}/"
    [ -e "$target" ] || ln -sf "libvoicevox_onnxruntime.${ver}.dylib" "$target"
    rm -rf "$ex"
    ok "配置完了: ${lib}/ (${ver})"
}

invoke_voicevox_runtime() {
    step "VOICEVOX ランタイム（ORT / OpenJTalk 辞書 / VVM）"
    local rt="$VOICEVOX_RUNTIME"
    mkdir -p "$rt"

    if [ "$(uname -s)" = "Darwin" ]; then
        install_voicevox_ort_macos "$rt"
    else
        install_voicevox_ort_linux "$rt"
    fi

    local dict_target="${rt}/dict/open_jtalk_dic_utf_8-1.11"
    if [ -e "${dict_target}/sys.dic" ]; then
        ok "既にあるためスキップ: ${dict_target}"
    else
        mkdir -p "${TMP_ROOT}" "${rt}/dict"
        local tgz="${TMP_ROOT}/open_jtalk_dic_utf_8-1.11.tar.gz"
        local downloaded=0
        local url
        for url in \
            "https://master.dl.sourceforge.net/project/open-jtalk/Dictionary/open_jtalk_dic-1.11/open_jtalk_dic_utf_8-1.11.tar.gz?viasf=1" \
            "https://jaist.dl.sourceforge.net/project/open-jtalk/Dictionary/open_jtalk_dic-1.11/open_jtalk_dic_utf_8-1.11.tar.gz"
        do
            if download "$url" "$tgz"; then
                downloaded=1
                break
            fi
            warn "取得失敗、次のミラーを試す: $url"
        done
        [ "$downloaded" -eq 1 ] || die "OpenJTalk 辞書をどのミラーからも取得できませんでした"
        tar -xzf "$tgz" -C "${rt}/dict"
        rm -f "$tgz"
        [ -e "${dict_target}/sys.dic" ] || die "辞書の展開に失敗した: ${dict_target}"
        ok "配置完了: ${dict_target}"
    fi

    local vvm_target="${rt}/models/vvms/0.vvm"
    if [ -e "$vvm_target" ]; then
        ok "既にあるためスキップ: ${vvm_target}"
        return 0
    fi
    download "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.16.4/0.vvm" "$vvm_target"
    ok "配置完了: ${vvm_target}"
}

# macOS（Apple Silicon）用の VOICEVOX ENGINE・AivisSpeech Engine。どちらも公式の .7z（1 つ目の分割 .7z.001 だけで全部）。
# 置き場は src/maai_sds/paths.py の macos_tts_engine_run と同じ。設定の voicevox_exe_path・aivisspeech_exe_path が
# 空か Windows の場所のままなら、アプリはここの run を起動する。
VOICEVOX_ENGINE_VERSION="0.26.2"
VOICEVOX_ENGINE_SHA256_MACOS_ARM64="60aa5610682960aa74e4f1abc17a1d014c67cd569f116a37e65e6ed0bf6eb1fd"
AIVISSPEECH_ENGINE_VERSION="1.2.0"
AIVISSPEECH_ENGINE_SHA256_MACOS_ARM64="581a7f34afb2c5343ff8b27d6d88859083375868607657de95fad506939185df"

install_macos_tts_engine() {
    local label="$1" url="$2" sum="$3" target="$4"
    if [ -x "${target}/run" ]; then
        ok "既にあるためスキップ: ${target}/run"
        return 0
    fi
    if [ "$(uname -m)" != "arm64" ]; then
        die "このスクリプトが入れる ${label} の macOS 版は Apple Silicon（arm64）用だけです（検出: $(uname -m)）"
    fi
    # .7z は macOS の標準の道具では開けない
    local sevenzip
    sevenzip="$(command -v 7zz || command -v 7z || true)"
    [ -n "$sevenzip" ] || die "${label} の展開に 7-Zip が要ります。brew install sevenzip で入れてからもう一度実行してください"
    mkdir -p "${TMP_ROOT}"
    local archive="${TMP_ROOT}/$(basename "$url")"
    download "$url" "$archive"
    local got
    got="$(sha256_of "$archive")"
    if [ "$got" != "$sum" ]; then
        rm -f "$archive"
        die "${label} の .7z の SHA-256 が違います: ${got}（期待値 ${sum}）"
    fi
    local ex="${TMP_ROOT}/$(basename "$target")_extract"
    rm -rf "$ex"
    mkdir -p "$ex"
    "$sevenzip" x -y -bd -o"$ex" "$archive" >/dev/null || die "${label} を展開できません: ${archive}"
    rm -f "$archive"
    # 中は macos-arm64/ や macOS-arm64/ の下にある。run の場所から求める。
    local run
    run="$(find "$ex" -maxdepth 3 -name run -type f | head -n 1 || true)"
    if [ -z "$run" ]; then
        rm -rf "$ex"
        die "${label} の .7z に run が見つかりません"
    fi
    rm -rf "$target"
    mkdir -p "$(dirname "$target")"
    mv "$(dirname "$run")" "$target"
    rm -rf "$ex"
    chmod +x "${target}/run"
    ok "配置完了: ${target}/run"
}

invoke_aivis_speech() {
    if [ "$(uname -s)" = "Darwin" ]; then
        step "AivisSpeech Engine ${AIVISSPEECH_ENGINE_VERSION}（macOS arm64）"
        install_macos_tts_engine "AivisSpeech Engine" \
            "https://github.com/Aivis-Project/AivisSpeech-Engine/releases/download/${AIVISSPEECH_ENGINE_VERSION}/AivisSpeech-Engine-macOS-arm64-${AIVISSPEECH_ENGINE_VERSION}.7z.001" \
            "${AIVISSPEECH_ENGINE_SHA256_MACOS_ARM64}" "${PROJECT_ROOT}/aivisspeech_engine"
        return 0
    fi
    step "AivisSpeech（リモート HTTP）"
    ok "Linux / Docker では AivisSpeech 本体は入れません。ホストで起動し host.docker.internal:10104 へ接続してください。"
}

# アプリ版 VOICEVOX（GUI の TTS「VOICEVOX」）。Windows はアプリ（setup_assets.ps1）、macOS は VOICEVOX ENGINE を入れる。
# 以前はこのスクリプトにステップが無く、エンジン管理で選ぶと「Unknown --only value: VoicevoxApp」で失敗していた。
invoke_voicevox_app() {
    if [ "$(uname -s)" = "Darwin" ]; then
        step "VOICEVOX ENGINE ${VOICEVOX_ENGINE_VERSION}（macOS arm64・約 1.9 GB）"
        install_macos_tts_engine "VOICEVOX ENGINE" \
            "https://github.com/VOICEVOX/voicevox_engine/releases/download/${VOICEVOX_ENGINE_VERSION}/voicevox_engine-macos-arm64-${VOICEVOX_ENGINE_VERSION}.7z.001" \
            "${VOICEVOX_ENGINE_SHA256_MACOS_ARM64}" "${PROJECT_ROOT}/voicevox_engine"
        return 0
    fi
    step "VOICEVOX（リモート HTTP）"
    ok "Linux / Docker では VOICEVOX 本体は入れません。ホストで起動し host.docker.internal:50021 へ接続するか、TTS を VOICEVOX-Core にしてください。"
}

# ランタイムは Release / コンテナと GGUF だけで動く。ソース clone は通常不要だが、
# 開発用途の明示的な `--only AudioCppVendor` との互換性のため、このステップだけ残す。
invoke_audio_cpp_vendor() {
    step "audio.cpp ベンダーディレクトリ（ソース一式）"
    local root="${PROJECT_ROOT}/audio.cpp"
    local manager="${root}/tools/model_manager_v2.py"
    if [ -e "$manager" ]; then
        ok "既にあるためスキップ: audio.cpp/"
        return 0
    fi
    git clone --depth 1 https://github.com/0xShug0/audio.cpp.git "$root"
    [ -e "$manager" ] || die "clone 後も見つかりません: ${manager}"
    ok "clone 完了: audio.cpp/"
}

# macOS 用の audio.cpp サーバー（公式の Metal 版）。版は setup_assets.ps1 の $AudioCppVersion とそろえる。
AUDIOCPP_VERSION="0.9.6"
AUDIOCPP_SHA256_MACOS_ARM64="11848bf10d1142f18ec852051ff8dcd90c12b65b95e6f902b487bae565e3dfe0"

# 置き場は paths.resolve_audiocpp_server が macOS で探す場所。フォルダー名の metal で
# audiocpp_client.backend_for_server が backend を metal にする（Mac 版を cuda で起動すると exit 1 で落ちる）。
invoke_audio_cpp_server_macos() {
    step "audio.cpp サーバー ${AUDIOCPP_VERSION}（macOS arm64・Metal）"
    local bin_dir="${PROJECT_ROOT}/audio.cpp/build/macos-metal-release/bin"
    local exe="${bin_dir}/audiocpp_server"
    if [ -x "$exe" ] && "$exe" --version 2>/dev/null | grep -q "audio.cpp ${AUDIOCPP_VERSION}"; then
        ok "既にあるためスキップ: ${exe}"
        return 0
    fi
    if [ "$(uname -m)" != "arm64" ]; then
        die "このスクリプトが入れる audio.cpp の macOS 版は Apple Silicon（arm64）用だけです（検出: $(uname -m)）"
    fi
    local name="audio-v${AUDIOCPP_VERSION}-bin-macos-arm64-metal.tar.gz"
    mkdir -p "${TMP_ROOT}"
    local tgz="${TMP_ROOT}/${name}"
    download "https://github.com/0xShug0/audio.cpp/releases/download/v${AUDIOCPP_VERSION}/${name}" "$tgz"
    local got
    got="$(sha256_of "$tgz")"
    if [ "$got" != "${AUDIOCPP_SHA256_MACOS_ARM64}" ]; then
        rm -f "$tgz"
        die "audio.cpp の tar.gz の SHA-256 が違います: ${got}（期待値 ${AUDIOCPP_SHA256_MACOS_ARM64}）"
    fi
    rm -rf "$bin_dir"
    mkdir -p "$bin_dir"
    # tar.gz の直下に audiocpp_server・model_specs などが入っている
    tar -xzf "$tgz" -C "$bin_dir"
    rm -f "$tgz"
    [ -x "$exe" ] || die "展開後も audiocpp_server が見つかりません: ${exe}"
    "$exe" --version >/dev/null || die "audio.cpp のサーバーを起動できません: ${exe}"
    ok "配置完了（metal）: ${exe}"
}

invoke_audio_cpp_server() {
    if [ "$(uname -s)" = "Darwin" ]; then
        invoke_audio_cpp_server_macos
        return 0
    fi
    step "audio.cpp サーバー（Linux バイナリまたは公式 Docker イメージ）"
    local linux_bin="${PROJECT_ROOT}/audio.cpp/build/linux-cuda-release/bin/audiocpp_server"
    if [ -x "$linux_bin" ]; then
        ok "既にあるためスキップ: ${linux_bin}"
        return 0
    fi
    local url=""
    url="$(github_release_asset_url "0xShug0/audio.cpp" "audio-*-bin-linux-x64-cuda*.zip" || true)"
    if [ -z "$url" ]; then
        url="$(github_release_asset_url "0xShug0/audio.cpp" "*linux*cuda*.zip" || true)"
    fi
    if [ -n "$url" ]; then
        mkdir -p "${TMP_ROOT}"
        local zip="${TMP_ROOT}/audiocpp-linux.zip"
        download "$url" "$zip"
        local ex="${TMP_ROOT}/audiocpp_extract"
        rm -rf "$ex"
        mkdir -p "$ex"
        unzip -q "$zip" -d "$ex"
        rm -f "$zip"
        local found
        found="$(find "$ex" -name 'audiocpp_server' -type f | head -n 1 || true)"
        if [ -n "$found" ]; then
            mkdir -p "$(dirname "$linux_bin")"
            cp -a "$(dirname "$found")/." "$(dirname "$linux_bin")/"
            chmod +x "$linux_bin"
            rm -rf "$ex"
            ok "配置完了: ${linux_bin}"
            return 0
        fi
        rm -rf "$ex"
        warn "ZIP 内に audiocpp_server が見つかりませんでした"
    fi
    warn "Linux 向けプリビルドは公式リリースにありません。GGUF を置いたうえで docker compose --profile audiocpp up を使うか、ホストの audiocpp_server へ host.docker.internal で接続してください。"
}

invoke_supertonic_gguf() {
    step "Supertonic-3 GGUF"
    local target="${PROJECT_ROOT}/audio.cpp/models/Supertonic-3-GGUF/supertonic-3-orig.gguf"
    if [ -s "$target" ]; then
        ok "既にあるためスキップ: ${target}"
        return 0
    fi
    download "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Supertonic-3-GGUF/supertonic-3-orig.gguf" "$target"
    ok "配置完了: ${target}"
}

invoke_audio_cpp() {
    step "audio.cpp サーバーと Supertonic GGUF"
    invoke_audio_cpp_server
    invoke_supertonic_gguf
}

invoke_qwen3_tts_cpp_gguf() {
    step "Qwen3-TTS CustomVoice Q8 GGUF（audio.cpp）"
    local target="${PROJECT_ROOT}/audio.cpp/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"
    if [ -s "$target" ]; then
        ok "既にあるためスキップ: ${target}"
        return 0
    fi
    download "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf" "$target"
    ok "配置完了: ${target}"
}

# audio.cpp の GGUF を 1 つ取る（あればスキップ）。Docker の audiocpp サービスは audio.cpp/models をそのまま使う。
get_audiocpp_model_file() {
    local url="$1" target="${PROJECT_ROOT}/$2"
    if [ -s "$target" ]; then
        ok "既にあるためスキップ: ${target}"
        return 0
    fi
    download "$url" "$target"
    ok "配置完了: ${target}"
}

# LFM2.5-Audio-1.5B-JP（LFM Open License v1.0）。4 つのファイルを同じフォルダーに置く。リビジョンを固定する。
invoke_lfm2_audio_gguf() {
    step "LFM2.5-Audio-1.5B-JP GGUF（audio.cpp・約 1.8 GB）"
    local rev="64b96718b341dbd5650f9e85627cecdcbd4ac61b" f
    for f in LFM2.5-Audio-1.5B-JP-Q8_0.gguf mmproj-LFM2.5-Audio-1.5B-JP-Q8_0.gguf              vocoder-LFM2.5-Audio-1.5B-JP-Q8_0.gguf tokenizer-LFM2.5-Audio-1.5B-JP-Q8_0.gguf; do
        get_audiocpp_model_file "https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP-GGUF/resolve/${rev}/${f}"             "audio.cpp/models/LFM2.5-Audio-1.5B-JP-GGUF/${f}"
    done
}

# Irodori-TTS の audio.cpp 版（500M v3・速い v4.1 Small MF・600M v3 VoiceDesign）。
# v4.1 Small MF は audio.cpp の置き場では v4 Small のフォルダーに入っている。
invoke_irodori_audiocpp_gguf() {
    step "Irodori-TTS 500M v3 / v4.1 Small MF / 600M v3 VoiceDesign GGUF（audio.cpp）"
    local base="https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main"
    get_audiocpp_model_file "${base}/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf"         "audio.cpp/models/Irodori-TTS-500M-v3-GGUF/irodori-tts-500m-v3-q8_0.gguf"
    get_audiocpp_model_file "${base}/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf"         "audio.cpp/models/Irodori-TTS-600M-v3-VoiceDesign-GGUF/irodori-tts-600m-v3-voicedesign-q8_0.gguf"
    get_audiocpp_model_file "${base}/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf"         "audio.cpp/models/Irodori-TTS-v4-Small-GGUF/irodori-tts-v4.1-small-mf-q8_0.gguf"
    # Yomi-MF（漢字の読みを良くしたもの）。版を固定する
    get_audiocpp_model_file "https://huggingface.co/kazu44ttaka/Irodori-TTS-v4.1-Small-MF-Yomi-GGUF/resolve/a5cb7a064a774ccb3f540471926b3a4e31bc7041/irodori-tts-v4.1-small-mf-yomi-q8_0.gguf"         "audio.cpp/models/Irodori-TTS-v4.1-Small-MF-Yomi-GGUF/irodori-tts-v4.1-small-mf-yomi-q8_0.gguf"
}

invoke_verify_assets() {
    step "検証（Linux / Docker / macOS の配置確認）"
    local -a missing=()
    # 既定のステップで取るものだけを確かめる（ほかのエンジンは、エンジン管理が入っているかを判定する）。
    local -a checks=(
        "Kanaria v1.0|${PROJECT_ROOT}/sherpa-onnx-kanaria-v1.0/tokens.txt"
        "smart-turn ONNX|${PROJECT_ROOT}/smart-turn-v3.2-gpu.onnx"
        "OpenJTalk 辞書|${VOICEVOX_RUNTIME}/dict/open_jtalk_dic_utf_8-1.11/sys.dic"
        "VVM 0|${VOICEVOX_RUNTIME}/models/vvms/0.vvm"
    )
    local check name path
    for check in "${checks[@]}"; do
        name="${check%%|*}"
        path="${check#*|}"
        if [ -s "$path" ]; then
            ok "${name}: ${path}"
        else
            warn "${name} が見つからないか空です: ${path}"
            missing+=("$name")
        fi
    done

    local voicevox_so="${VOICEVOX_RUNTIME}/onnxruntime/lib/libvoicevox_onnxruntime.so"
    local voicevox_so_alt="${voicevox_so}.1"
    if [ "$(uname -s)" = "Darwin" ]; then
        voicevox_so="${VOICEVOX_RUNTIME}/onnxruntime/lib/libvoicevox_onnxruntime.dylib"
        voicevox_so_alt="$voicevox_so"
    fi
    if [ -e "$voicevox_so" ] || [ -e "$voicevox_so_alt" ]; then
        ok "VOICEVOX ORT: ${VOICEVOX_RUNTIME}/onnxruntime/lib/"
    else
        warn "VOICEVOX ORT が見つかりません: ${VOICEVOX_RUNTIME}/onnxruntime/lib/"
        missing+=("VOICEVOX ORT")
    fi

    if ((${#missing[@]} > 0)); then
        die "${#missing[@]} 件の必須資産が揃っていません: ${missing[*]}"
    fi
    ok "既定の資産が揃っています（ほかのエンジンは GUI の「エンジン管理」で入れる）"
}

run_step() {
    case "$1" in
        SherpaModels)      invoke_sherpa_models ;;
        Qwen3AsrOnnxModel) invoke_qwen3_asr_onnx_model ;;
        Qwen3AsrOnnxFp32Model) invoke_qwen3_asr_onnx_fp32_model ;;
        Qwen3AsrOnnx17BModel) invoke_qwen3_asr_onnx_17b_model ;;
        NemotronOnnxModels) invoke_nemotron_onnx_models ;;
        SherpaPrebuilt)    invoke_sherpa_prebuilt ;;
        SmartTurn)         invoke_smart_turn ;;
        SenseVoiceModel)   invoke_sensevoice_model ;;
        SpeechCppRuntime)  invoke_speechcpp_runtime ;;
        SpeechCppAsrModel) invoke_speechcpp_asr_model ;;
        SpeechCppIrodoriModel) invoke_speechcpp_irodori_model ;;
        SpeechCppIrodoriYomiModel) invoke_speechcpp_irodori_yomi_model ;;
        SpeechCppIrodoriV5PddModel) invoke_speechcpp_irodori_v5_pdd_model ;;
        SpeechCppIrodoriV5Model) invoke_speechcpp_irodori_v5_model ;;
        KanariaModel)      invoke_kanaria_model ;;
        ParakeetJaModel)   invoke_parakeet_ja_model ;;
        IrodoriCpuRuntime) invoke_irodori_cpu_runtime ;;
        IrodoriCpuModel)   invoke_irodori_cpu_model ;;
        PhononModel)       invoke_phonon_model ;;
        FunAsrNanoModel)   invoke_funasr_nano_model ;;
        CohereAsrModel)    invoke_cohere_asr_model ;;
        UnidicDict)        invoke_unidic_dict ;;
        UnidicDictIfInstalled) invoke_unidic_dict if-installed ;;
        TsukasaVendor)     invoke_tsukasa_vendor ;;
        VoicevoxRuntime)   invoke_voicevox_runtime ;;
        AivisSpeech)       invoke_aivis_speech ;;
        VoicevoxApp)       invoke_voicevox_app ;;
        AudioCppVendor)    invoke_audio_cpp_vendor ;;
        AudioCppServer)    invoke_audio_cpp_server ;;
        SupertonicGguf)    invoke_supertonic_gguf ;;
        AudioCpp)          invoke_audio_cpp ;;
        Qwen3TTSCppGguf)   invoke_qwen3_tts_cpp_gguf ;;
        Lfm2AudioGguf)     invoke_lfm2_audio_gguf ;;
        IrodoriAudioCppGguf) invoke_irodori_audiocpp_gguf ;;
        VerifyAssets)      invoke_verify_assets ;;
        *) die "Unknown --only value: $1" ;;
    esac
}

printf 'MaAI-SDS エンジン資産セットアップ (app=%s data=%s)\n' "${APP_ROOT}" "${PROJECT_ROOT}"
mkdir -p "${TMP_ROOT}"

if [ -n "${ONLY}" ]; then
    run_step "${ONLY}"
    exit 0
fi

# 既定は、既定の設定（sherpa-onnx の ReazonSpeech と VOICEVOX-Core）で対話できるところまで。
# ほかのエンジン（SenseVoice などの ONNX モデル・Tsukasa・audio.cpp の GGUF など）は、
# GUI の「エンジン管理」で選ぶと --only で取る。Windows 版（setup_assets.ps1）と同じ。
default_steps=(KanariaModel SmartTurn UnidicDictIfInstalled VoicevoxRuntime VerifyAssets)
for s in "${default_steps[@]}"; do run_step "$s"; done
ok "既定ステップが完了しました（個別取得は --only を使ってください）"
