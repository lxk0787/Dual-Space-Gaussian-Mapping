# Research demonstration

The original December 4 demonstration follows the paper: system overview, dual-branch mapping,
synchronized reconstruction, real-world text retrieval and approach planning,
four mapping benchmarks, and simulated navigation. The seven chapters share a
single H.264/MP4 file (1920 × 1080, 30 FPS, 179.5 seconds, 5,385 frames).
The verified MP4 is 45,432,387 bytes, with SHA-256
`469338a6cffdd82721c6bd6a17ab0e7bebedf109f2449228104502793a0f24dc`.

The overview and system architecture preview images on the current project
page reflect the December 6 manuscript revision; the original MP4 is retained
unchanged under `v1.0.0`.

The RGB, depth, entity, local Gaussian and instance panels are synchronized
recorded observations and saved outputs. The global reconstruction visualization
uses actual geometry lineage times and measured semantic visibility, with a
marked final snapshot. Computed paths are visualized in the reconstructed map;
they are not recordings of physical closed-loop path execution.

- [Final paper overview](system_overview.webp)
- [System architecture](system_architecture.webp)
- [Synchronized reconstruction preview](synchronized_mapping.webp)
- [Real retrieval and planning preview](real_retrieval_planning.webp)
- [Mapping predictions](mapping_results.webp)
- [Simulated navigation](navigation_results.webp)
- [Video release assets](../../releases)

Only the rendered demonstration and reviewed preview figures are distributed.
The interactive local replay contains selected source RGB-D observations and
geometry samples and is retained separately from the public code repository.
