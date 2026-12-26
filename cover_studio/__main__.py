"""Cover Studio のサーバを起動する。

python -m cover_studio
python -m cover_studio --root D:/covers --port 8080 --no-browser --device cpu
python -m cover_studio --hub-repo anime-song/tsumugi-piano-cover --checkpoints-dir ""   # 公開した重みだけを使う

画面は web/ を npm run build したもの (cover_studio/static)。ないときは GitHub の Release からビルド済みのものを取ってくる
(cover_studio.web)。それも取れなければ API の説明 (/docs) を開く。
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser
from pathlib import Path

from piano_ar.hub import HF_REPOS

from .app import create_app
from .engine import REPO_ROOT, Engine, TsumugiSetup, find_models, find_score_models
from .web import ensure_web


def _optional_dir(value: str) -> Path | None:
    return Path(value).resolve() if value else None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cover_studio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "projects", help="プロジェクトを置くフォルダ")
    parser.add_argument(
        "--pretrained-dir",
        type=_optional_dir,
        default=REPO_ROOT / "pretrained",
        help="piano_cover.export の出力を探すフォルダ (空文字で探さない)",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=_optional_dir,
        default=REPO_ROOT / "checkpoints",
        help="学習のチェックポイント (**/best.pt) を探すフォルダ (空文字で探さない)",
    )
    parser.add_argument(
        "--hub-repo",
        nargs="*",
        default=list(HF_REPOS),
        help="Hugging Face の repository (並べた順に一覧の先頭に出し、最初のものが既定。何も渡さなければ使わない)",
    )
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--tsumugi-dir", type=Path, default=None, help="tsumugi のリポジトリ (既定 .tsumugi/tsumugi)")
    parser.add_argument("--tsumugi-python", type=Path, default=None, help="tsumugi の環境の Python (既定 その .venv)")
    parser.add_argument("--ffmpeg-dir", type=Path, default=None, help="FFmpeg の共有ライブラリ版の bin (Windows)")
    parser.add_argument("--tsumugi-compile", action="store_true", help="採譜で torch.compile を使う")
    parser.add_argument("--tsumugi-device", default="auto", help="採譜のデバイス (auto / cuda / cpu)")
    parser.add_argument(
        "--tsumugi-render-compare",
        action="store_true",
        help="採譜の後に tsumugi の Render & Compare の後処理 (楽器・細切れ・拍・ベロシティ) を行う。FluidSynth が要る",
    )
    parser.add_argument(
        "--tsumugi-fluidsynth", type=Path, default=None, help="FluidSynth の実行ファイル (既定 PATH から探す)"
    )
    parser.add_argument(
        "--sheetsage-model",
        default=None,
        help="拍とメロディを予測する SheetSage2-Refined (Hugging Face の repository か手元のフォルダ。既定 anime-song/SheetSage2-Refined)",
    )
    parser.add_argument(
        "--frames-pca",
        type=Path,
        default=None,
        help="原曲の音声の特徴を使うモデルの、特徴を作る PCA (既定 data/audio_frames/original/pca.npz)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--no-web-download", action="store_true", help="画面 (web/ のビルド) が無くても GitHub から取ってこない"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    import uvicorn

    hub_repos = [repo for repo in args.hub_repo if repo]
    models = find_models(args.pretrained_dir, args.checkpoints_dir, hub_repos)
    score_models = find_score_models(args.pretrained_dir, args.checkpoints_dir, hub_repos)
    tsumugi = TsumugiSetup.detect(args.tsumugi_dir, args.tsumugi_python, args.ffmpeg_dir)
    if tsumugi is not None:
        tsumugi.compile = args.tsumugi_compile
        tsumugi.device = args.tsumugi_device
        tsumugi.render_compare = args.tsumugi_render_compare
        tsumugi.fluidsynth = args.tsumugi_fluidsynth.resolve() if args.tsumugi_fluidsynth else None
        print(f"tsumugi: {tsumugi.dir} ({tsumugi.python})")
        if tsumugi.render_compare:
            print("採譜の後に Render & Compare の後処理を行います")
    else:
        print("tsumugi が見つかりません。採譜は使えません (採譜済みの MIDI を音源と一緒に入れれば生成はできます)")
    print("モデル: " + (", ".join(m.label for m in models) or "なし"))
    print("楽譜化のモデル: " + (", ".join(m.label for m in score_models) or "なし"))
    if not args.no_web_download:
        ensure_web()  # 無ければ GitHub の Release からビルド済みのものを取ってくる (Node.js が要らない)

    engine = Engine(models, args.device, tsumugi, args.sheetsage_model, args.frames_pca, score_models)
    app = create_app(args.root, engine)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://{args.host}:{args.port}/"]).start()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
