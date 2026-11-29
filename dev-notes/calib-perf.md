# statract.calib の速度の監視

JAX を使う `statract.calib` は、書き方の小さな違いで大きく遅くなります（`lax.cond` で勾配が約 4 倍、閉じ込めた配列を `k` で添字すると逆伝播が検査数の 2 乗など）。遅くなったまま main に入らないよう、PR ごとに速さを比べます。

## 仕組み

- `bench/perf/calib_perf.py` が 8 つの処理を計る。`exp(Q t)` のバッチ、`propagate`（1 段と 4 段）、前向き尤度の値と勾配（行列版と `trans_xs` 版）、ヘッセ行列の 1 列、`fit_mle` の通し、`simulate_exams`。それぞれ初回（コンパイル込み）と、繰り返しの中央値を出す。
- 秒数は機械で変わるので、絶対値の基準は持たない。`compare` が同じ機械で base と head を交互に 3 回ずつ動かし、処理ごとに最速の回どうしを比べる。
- 失敗の条件：定常の時間が base の 1.25 倍を超え、かつ 10 ms 以上遅い。またはコンパイル時間が 1.5 倍を超え、かつ 0.5 秒以上遅い。同じコードどうしの比較では差は 1 割前後だった。
- base で動かない処理（新しい関数など）は new として比べない。

## いつ走るか

`.github/workflows/calib-perf.yml`。`src/statract/calib/`、ベンチマーク、`pyproject.toml`、`uv.lock` が変わった PR だけで走る（約 5 分）。表は Job summary に出て、JSON は artifact に残る。

手元では `task perf:calib`（origin/main と比べる）。`-- --only forward_scan_grad` で一部だけ。

## 処理を足すとき

`_workloads()` に `(first, again)` を返す関数を足す。定常の時間が 50 ms 以上になる大きさにする（小さいと雑音が勝つ）。
