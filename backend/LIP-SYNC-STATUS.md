# Lip-sync status (backend)

**Unsupported.** Keep `POST /jobs` rejecting `lip_sync=true` with HTTP 422. No lip-sync model is bundled, loaded, or invoked. Existing Kokoro narration is audio-only. This review does not change Android source.

## Published backend inspection

`backend/main.py` rejects the flag before enqueueing, stores `lip_sync: false`, and only muxes narration after video generation. The README explicitly says mouth animation is unimplemented. There are no lip-sync dependencies/model integrations. The GitHub API reported no repository license; do not infer project reuse rights.

## Candidate/license/integration review (official sources checked 2026-12-17)

- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip): official README restricts outputs to personal/research/non-commercial use; commercial use is prohibited absent separate contact. Rejected.
- [MuseTalk](https://github.com/TMElyralab/MuseTalk): README says code is MIT and trained model available for any purpose, but also says ancillary model weights have separate terms and MuseTalk 1.5 commercial use needs confirmation from HDTF maintainers. Its setup requires multiple ancillary checkpoints (face/pose, VAE, Whisper, sync/face parsing). It can dub video+audio, but full-stack rights are not unambiguous, and no local end-to-end integration/test exists. Rejected pending written, clear terms for exact checkpoint and every required asset.
- [LatentSync](https://github.com/bytedance/LatentSync): README offers 1.5/1.6 checkpoints and states 18 GB minimum VRAM for 1.6; code license alone does not resolve checkpoint terms. Official-source search surfaced an open question about 1.6 weight licensing. Not adopted.
- [SadTalker](https://github.com/OpenTalker/SadTalker): README says code license was updated to Apache-2.0, but it is portrait-to-talking-head generation, not a direct lip-sync postprocessor for this backend's generated video; README also lists third-party checkpoints, including Wav2Lip. Complete asset rights/suitability were not established. Not adopted.

## Decision

Do not silently fall back to narration-only output when lip-sync is requested. Reconsider only when the exact model/checkpoint and all detector/encoder/auxiliary weights have clear compatible terms and support this backend's generated video plus narration audio. Any future support needs a modular local-only stage and an end-to-end inference test on actual face-containing video/audio. API mocks alone do not prove lip-sync. No paid/hosted inference is authorized or used.
