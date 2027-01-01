# Nerun integration

Library and server sources follow [SeekStorm v5.5.0](https://github.com/SeekStorm/SeekStorm/tree/890be13aceef57d933aad5a6b986af04b2aab373).
The library remains at the repository root for path dependencies, with Rust modules under
`src/seekstorm`. Build the separate server using `cargo build --release -p seekstorm_server`.
The upstream client and MCP packages are outside this fork's scope.

Local changes retain explicit task ownership without a persistent shard-to-root cycle,
pending indexing waits, checked batch retirement, allocation after reopen, and vector
tail coverage. The library uses the SmallVec 1.x array API to support Rust 1.98.
The library defaults to upstream AHash and the server selects GXHash. Use the same
hash selection for creation and reopening. Use fresh v7 indexes. No old-format
conversion or implicit deletion is provided by this upgrade.
