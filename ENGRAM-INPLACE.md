# Optional in-place Engram reader (engine patch 0112)

For deployments retaining the original 1214 release shards, this Linux reader avoids a second packed table copy. Packed mode remains the default. This is an engine option for custom launchers, not a change to the stock prepare or download flow.

Rebuild the image. Mount the release directory read-only as the engine's Engram directory on each rank. Set `TF_DSV41_ENGRAM_INPLACE=1` inside both engine containers. Before launch run the following in the rebuilt image for each rank, with `R` set to 0 or 1:

```sh
tf-dsv41-engram-pack verify-inplace RELEASE_DIR --rank "$R" --world 2 --samples 100000
```

Use the actual mount path for `RELEASE_DIR`. Require a zero exit and a `PASS:` line (check stderr as well as stdout). If packed tables are available, add `--packed TABLES_DIR` for comparison. Sparse files must retain the complete local rank's data and scales, including boundary rows. Do not interchange rank-specific files. To revert, unset the flag and point the engine at packed tables again.
