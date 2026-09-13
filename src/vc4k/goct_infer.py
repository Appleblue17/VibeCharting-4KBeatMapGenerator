"""Stage 0: run GOCT's pretrained model (CPU or GPU).

Ports the greedy two-beat generation loop from GOCT's
`metrics_cond_centered_AR.py`, with the device made a parameter, and (unlike
GOCT) can render the generated tokens straight to a `.osu` file. This is a
reference-reproduction harness only: no behaviour of the model is changed.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .goct_bridge import ensure_package, load_model_class
from .goct_data import preprocess_sample
from .osz import package_osz
from .render import render_osu

# Hyperparameters from GOCT's conf/model/finediffdecoderprelnbipast.yaml,
# which is the config the released mel checkpoint was trained with.
MEL_CONFIG = dict(
    encoder_hidden_size=256,
    decoder_hidden_size=256,
    encoder_layers=3,
    decoder_layers=3,
    decoder_max_length=200,
    condition_dim=48,
    norm_first=True,
    bidirectional_past_context=True,
)
BAR_TOKEN = 177
BEAT_TOKEN = 96
PAD_TOKEN = 177


def load_model(ckpt_path: str | Path, device: str = "cpu"):
    model_class = load_model_class()
    model = model_class(**MEL_CONFIG).to(device)
    state = torch.load(str(ckpt_path), map_location=device)
    if not isinstance(state, dict):
        state = state.state_dict()
    for wrapper in ("model_state_dict", "state_dict"):
        if wrapper in state:
            state = state[wrapper]
            break
    model.load_state_dict(state)
    model.eval()
    return model


def length_in_beats(beat_to_sample_map) -> int:
    return int(round(beat_to_sample_map[-1][0]))


def ground_truth_tokens(ddc: dict, beat_encoder, n_beats: int, token_length: int = 200):
    """Reproduce `AudioChartTwoBeatSongDataset`'s token construction."""
    notes = ddc["charts"][0]["notes"]
    out = []
    for beat in range(0, n_beats - 2, 2):
        window = [x for x in notes if beat <= x[1] < beat + 4]
        encoded = beat_encoder.encode(window, beat)
        where_is_96 = encoded[1:].index(BEAT_TOKEN) + 1
        chart = np.array(encoded[where_is_96 + 1:])
        right_pad = token_length // 2 - len(chart)
        chart = np.pad(chart, (0, right_pad), constant_values=(PAD_TOKEN, PAD_TOKEN))
        out.append(chart)
    return np.array(out)


def generate_greedy(
    model,
    mel_log: torch.Tensor,
    fine_difficulty: torch.Tensor,
    device: str = "cpu",
    max_gen_length: int = 200,
    trunc_how_many: int = 92,
    reference: torch.Tensor | None = None,
    counter=None,
    n_windows: int | None = None,
    max_windows: int | None = None,
):
    """Greedy two-beat generation, ported from GOCT."""
    if n_windows is None:
        n_windows = reference.shape[1] if reference is not None else max(0, mel_log.shape[2] // 96 - 1)
    if max_windows is not None:
        n_windows = min(n_windows, max_windows)

    macro = [PAD_TOKEN] * (max_gen_length // 2 - 1) + [BEAT_TOKEN, BEAT_TOKEN] \
        + [PAD_TOKEN] * (max_gen_length // 2 - 1)
    macro = macro[trunc_how_many:]
    macro = torch.tensor(macro).long().to(device).unsqueeze(0)

    generated = []
    for index in range(n_windows):
        retrieve_this = (max_gen_length // 2) - trunc_how_many
        where_is_96 = int(retrieve_this)
        audio_this_cycle = mel_log[:, :, 96 * index:96 * (index + 2)]
        if audio_this_cycle.shape[2] < 96 * 2:
            break
        tokens_this_cycle = macro[:, :].clone()
        created_tokens = None
        while retrieve_this < 199 - trunc_how_many:
            with torch.no_grad():
                model_output = model(audio_this_cycle, tokens_this_cycle, fine_difficulty)
            created_tokens = torch.argmax(model_output, 2).long()
            if int(created_tokens[0, retrieve_this]) == BAR_TOKEN:
                break
            tokens_this_cycle[0, retrieve_this + 1] = created_tokens[0, retrieve_this]
            retrieve_this += 1
        assert created_tokens is not None
        created = created_tokens[:, where_is_96:retrieve_this]
        if counter is not None and reference is not None:
            counter.update(reference[0, index, :], created[0, :])
        generated.append(created)

        created_length = created.shape[1]
        macro = torch.cat((
            torch.tensor([[PAD_TOKEN] * (max_gen_length // 2 - 1 - created_length)]).long().to(device),
            torch.tensor([[BEAT_TOKEN]]).long().to(device),
            created,
            torch.tensor([[BEAT_TOKEN]]).long().to(device),
            torch.tensor([[PAD_TOKEN] * (max_gen_length // 2 - 1)]).long().to(device),
        ), axis=1)
        how_many_pad = max_gen_length - macro.shape[1]
        macro = torch.nn.functional.pad(macro, (0, how_many_pad), "constant", PAD_TOKEN)
        macro = macro[:, trunc_how_many:]
    return generated


def run_song(
    osu_path: str | Path,
    model,
    device: str = "cpu",
    max_windows: int | None = None,
    difficulty: float | None = None,
):
    ensure_package()
    from goct_code.counter.osu4kcounter import Osu4kTwoBeatOnsetCounter
    from goct_code.loader.beatencoder import TwoTwoEncoder

    sample = preprocess_sample(osu_path, difficulty=difficulty)
    ddc, mel = sample["ddc"], sample["mel"]

    beat_path = Path(str(sample["json_path"]) + ".beat.json")
    bmap = json.loads(beat_path.read_text(encoding="utf-8"))["beat_to_sample_map"]
    n_beats = length_in_beats(bmap)

    mel = np.log10(mel + 1e-10)
    if mel.shape[1] % 96 != 0:
        mel = np.pad(mel, ((0, 0), (0, 96 - mel.shape[1] % 96)), constant_values=0)
    mel_t = torch.tensor(mel).float().unsqueeze(0).to(device)

    notes = ddc["charts"][0]["notes"]
    if notes:
        encoder = TwoTwoEncoder()
        reference = torch.tensor(
            ground_truth_tokens(ddc, encoder, n_beats)
        ).long().unsqueeze(0).to(device)
        counter = Osu4kTwoBeatOnsetCounter()
    else:
        reference, counter = None, None

    fine = torch.tensor([[float(ddc["charts"][0]["difficulty_fine"])]]).float().to(device)
    n_windows = max(0, mel.shape[1] // 96 - 1)
    if reference is not None:
        n_windows = min(n_windows, reference.shape[1])

    generated = generate_greedy(
        model, mel_t, fine, device=device,
        reference=reference, counter=counter,
        n_windows=n_windows, max_windows=max_windows,
    )
    return {
        "song": f'{ddc["artist"]} - {ddc["title"]}',
        "difficulty_fine": float(ddc["charts"][0]["difficulty_fine"]),
        "timing_only": sample["timing_only"],
        "windows": len(generated),
        "precision": counter.precision() if counter else None,
        "recall": counter.recall() if counter else None,
        "f1": counter.f1() if counter else None,
        "generated": [window[0].tolist() for window in generated],
        "reference": reference[0].tolist() if reference is not None else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="data/goct_ckpts/mel/0.0002_and_32/ckpt_epoch_9.pth")
    parser.add_argument("--osu", default=None, help="run a single .osu file")
    parser.add_argument("--samples", default="data/goct_samples",
                        help="directory globbed for */*.osu when --osu is not given")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="only generate the first N two-beat windows (smoke test)")
    parser.add_argument("--limit", type=int, default=None, help="max songs")
    parser.add_argument("--difficulty", type=float, default=None,
                        help="override the difficulty conditioning value")
    parser.add_argument("--format-version", type=int, default=None, dest="format_version",
                        help="force the rendered .osu format version (14 for stable, 128 for lazer); default keeps the source's")
    parser.add_argument("--dump-dir", default=None,
                        help="write generated + reference tokens here, one JSON per song")
    parser.add_argument("--render-dir", default=None,
                        help="write rendered .osu beatmaps here, one per song")
    parser.add_argument("--osz-dir", default=None,
                        help="package rendered charts as importable .osz files here")
    args = parser.parse_args()

    model = load_model(args.ckpt, args.device)
    print(f"loaded checkpoint on {args.device}")

    if args.osu:
        paths = [Path(args.osu)]
        if not paths[0].exists():
            raise SystemExit(f"not found: {args.osu}")
    else:
        paths = sorted(Path(args.samples).glob("*/*.osu"))
        if args.limit:
            paths = paths[:args.limit]

    for path in paths:
        result = run_song(path, model, args.device, args.max_windows, args.difficulty)
        f1 = "n/a (no ground truth)" if result["f1"] is None else f'{result["f1"]:.4f}'
        print(f'{result["song"]} [{path.parent.name}]  fine={result["difficulty_fine"]:.2f} '
              f'windows={result["windows"]}  F1={f1}')

        if args.dump_dir:
            out_dir = Path(args.dump_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{path.parent.name}.json"
            out_path.write_text(json.dumps({
                "song": result["song"],
                "difficulty_fine": result["difficulty_fine"],
                "timing_only": result["timing_only"],
                "windows": result["windows"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
                "generated": result["generated"],
                "reference": result["reference"],
            }, indent=2), encoding="utf-8")
            print(f"  wrote {out_path}")

        if args.render_dir:
            out_dir = Path(args.render_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{path.parent.name}.osu"
            notes = render_osu(path, result["generated"], out_path, args.format_version)
            print(f"  rendered {out_path} ({len(notes)} notes)")
        if args.osz_dir:
            out_dir = Path(args.osz_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as staging:
                staged = Path(staging) / path.name
                notes = render_osu(path, result["generated"], staged, args.format_version)
                osz_path = package_osz(staged, path.parent, out_dir / f"{path.parent.name}.osz")
            print(f"  packaged {osz_path} ({len(notes)} notes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
