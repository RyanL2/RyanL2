# Ryan Lei

Applied Math / ML @ UWaterloo · Prediction lead @ WATonomous · Waterloo Vision and Image Processing Lab

I fix silent-correctness bugs in ML compilers and dev tools: the ones that return wrong numbers with no error.

#### Highlights

- Tied #1 on comma's Controls Challenge (6.880), then showed the top of the leaderboard isn't measuring control · [write-up](https://ryleitianebao.medium.com/i-tied-for-1-on-a-self-driving-benchmark-by-building-something-that-didnt-need-to-exist-07400657fef7)
- Wrote TileLang's `VerifyBufferInit` pass, shipped on by default; it found 3 latent read-before-write bugs in the official examples

#### Merged upstream

- **[PyTorch](https://github.com/pytorch/pytorch/pull/193277)**: `torch.compile` silently dropped a custom `jvp` under forward-mode AD and returned wrong tangents
- **[PyTorch](https://github.com/pytorch/pytorch/pull/198124)**: compiled code kept running a stale graph after a method was replaced
- **[Coder](https://github.com/coder/coder/pull/29764)**: an https login token was readable and deletable through the http URL on the same host
- **[TileLang](https://github.com/tile-ai/tilelang/pull/2956)**: a general read-before-write check for tile buffers, 28 tests

#### Building

- **[Dry Run](https://github.com/RyanL2/dry-run)**: runs a coding agent's shell command in a copy-on-write shadow and judges what it actually did
- **[commacontrol](https://github.com/RyanL2/commacontrol)**: closed-form optimum for comma's Controls Challenge, checked against an exact DP

Open to research and infra work on agents and ML systems · [LinkedIn](https://linkedin.com/in/lei-ryan) · [Email](mailto:ryleitianebao@gmail.com)
