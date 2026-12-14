# LI frontend projections

The frontend publishes Q records, scaled head weights and fresh K records. Paged
scoring and selection belong to retrieval. The independent cases exercise fixture
and device-bound projection inputs. Q is U8 [32,68] per token owner, with 64 B
of FP4 payload followed by four E8M0 scales per head. The configured weight owner
publishes BF16 [8,32] after scaling by 1/64, with 64 bytes per query.
Eight K shards reduce the projection; the K owner publishes eight 68-byte rows
and, when bound by L20, writes both split and combined index pages directly.
Each projection runs with four PEs per participating core.
