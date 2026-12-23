import json
from pathlib import Path
import pandas as pd


class PitchReplayExporter:
    """Collects per-frame homography outputs and writes pitch-replay files."""

    def __init__(self, fps: float = 25.0, pitch_length: float = 105.0, pitch_width: float = 68.0):
        self.fps = float(fps)
        self.half_l = pitch_length / 2.0
        self.half_w = pitch_width / 2.0
        self.rows: list[dict] = []

    def log_object(
        self,
        frame_idx: int,
        track_id: int,
        role: str,          # "home", "away", or "ball"
        x_m: float,         # 0..105 from ViewTransformer
        y_m: float,         # 0..68  from ViewTransformer
        confidence: float = 1.0,
        observed: bool = True,
    ) -> None:
        self.rows.append(
            {
                "frame": int(frame_idx),
                "t": float(frame_idx) / self.fps,
                "track_id": int(track_id),
                "role": str(role),
                "x": float(x_m) - self.half_l,   # center-origin [-52.5, +52.5]
                "y": float(y_m) - self.half_w,   # center-origin [-34.0, +34.0]
                "observed": bool(observed),
                "confidence": float(confidence),
            }
        )

    def save(
        self,
        out_dir: str,
        home_name: str = "Arsenal",
        home_colour: str = "#E63946",
        away_name: str = "Leicester City",
        away_colour: str = "#2A6FDB",
        home_attacks: str = "right",
        source: str = "football-tactical-tracking-hud (Roboflow + ByteTrack + HSV)",
        source_video: str | None = None,
    ) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(self.rows)
        if df.empty:
            raise ValueError("No tracking rows logged; frames.parquet would be empty.")

        df = df.astype(
            {
                "frame": "int32",
                "t": "float64",
                "track_id": "int32",
                "role": "string",
                "x": "float32",
                "y": "float32",
                "observed": "bool",
                "confidence": "float32",
            }
        )
        df.to_parquet(out / "frames.parquet", index=False)

        n_frames = int(df["frame"].max()) + 1
        match_meta = {
            "fps": self.fps,
            "home": {"name": home_name, "colour": home_colour},
            "away": {"name": away_name, "colour": away_colour},
            "source": source,
            "n_frames": n_frames,
            "segments": [],
            "pitch_length": self.half_l * 2.0,
            "pitch_width": self.half_w * 2.0,
            "format_version": 1,
            "source_video": source_video,
            "video_start_s": 0.0,
            "home_attacks": home_attacks,
        }
        (out / "match.json").write_text(json.dumps(match_meta, indent=2), encoding="utf-8")
