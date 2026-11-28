# NFL Big Data Bowl 2026 – Prediction · 97th / 1,899 (Bronze)

**English** | [简体中文](README.zh-CN.md)

My modeling notebook for the Kaggle competition [NFL Big Data Bowl 2026 – Prediction](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction) (NFL Next Gen Stats, Sep 2025 – Jan 2026).

**Approach in one line:** encode every player on the field jointly with a spatio-temporal encoder (attention across players, GRU across time), condition on the targeted player, and decode the future trajectory frame by frame with a GRU. Horizontal mirror augmentation, which uses the left/right symmetry of the field, gave the biggest single gain.

## The competition

- **Task:** given Next Gen Stats tracking data up to the moment the quarterback releases the ball, plus the targeted receiver and the ball's landing spot, predict the (x, y) position of each scored player in every frame while the ball is in the air. Data is recorded at 10 frames per second, and the number of frames to predict varies by play.
- **Data:** `input_2023_w01–18.csv` contains tracking data before the throw (x, y, speed `s`, acceleration `a`, orientation `o`, direction `dir`, player role and side, height and weight, ball landing point, `num_frames_output`). `output_2023_w*.csv` contains the target positions after the throw. The test data is served one play at a time through the evaluation API, and the final leaderboard was scored live on the last five weeks of the 2025 NFL season.
- **Metric:** RMSE over x and y (lower is better).

## Pipeline

```
18 weeks of input/output ─► drop anomalous play ─► (optional) unify play direction
      │
      ├─► horizontal mirror copy (train only): y → 53.3 − y, dir/o → 180° − angle, ball_land_y mirrored
      ▼
26 features per player per frame ─► last 10 frames × all N players  [T, N, F]
      ▼
ST-Encoder ×2  (spatial MHA over players + temporal GRU, residual + LayerNorm + FFN)
      ▼
target-player token ─► attention over all players' last-frame tokens ─► gated residual context
      ▼
horizon embedding + GRU decoder ─► (dx, dy) per future frame, relative to last observed position
```

### Features
Position (x, y); speed and acceleration decomposed into x/y components; sin and cos of `o` and `dir`; distance and relative angle to the ball's landing spot; yard line; `num_frames_output`; role one-hots (offense, defense, targeted receiver, coverage, passer); height and weight.

### Model and training
- `STEncoderLayer`: within each frame, multi-head attention across players (4 heads, with a key-padding mask because the number of players varies); a GRU along time for each player. d_model = 192, 2 layers.
- `AttnGlobalContext`: the targeted player's token is the query in attention pooling over the whole field, followed by a sigmoid-gated residual fusion.
- Horizon GRU decoder with a learned embedding for each future frame.
- **Loss:** temporal Huber loss (δ = 0.5) weighted by `exp(−0.03·t)`, with padded frames masked out.
- AdamW, lr 1.5e-4, 6 epochs of warm-up followed by cosine decay, gradient clipping at 1.0. **GroupKFold (5 folds) by (game_id, play_id)**, so that no play appears in both training and validation.

### Score progression (RMSE)
| Version | CV | LB |
|---|---:|---:|
| Single-player sequence baseline (GRU + MHA, mirror augmentation) | 0.594 | – |
| Multi-player ST-Encoder + GRU | 0.587 | 0.584 |
| + field-wide attention context + horizon GRU decoder | 0.558 | 0.558 |
| Public core ST-Encoder, 5 folds with unified direction (reference) | 0.565 | 0.550 |
| **My ST-Encoder + horizon GRU, 5-fold GroupKFold** | 0.575 | **0.543** |

**Notes from the experiments**
- Mirror augmentation improved RMSE by more than 0.02.
- A few higher-order motion features (sudden stops, turns, changes of speed) help, but too many second-order features add noise: training loss goes down while RMSE goes up.
- Cumulative-sum features overfit slightly.

## Files
- `nfl_modelset.ipynb`: inference script for the evaluation API, the single-player baseline, the multi-player ST-Encoder + GRU, the public 5-fold ST-Encoder core (reference), and the ST-Encoder + horizon GRU decoder in single-split and 5-fold versions.
