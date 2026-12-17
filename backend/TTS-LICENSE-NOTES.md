# Local PT-BR narration model and license notes

ClipForge uses the official `hexgrad/Kokoro-82M` model via the `kokoro` library for optional local Brazilian Portuguese text-to-speech. The model card says Kokoro's weights are Apache-licensed; the official voice table lists Brazilian Portuguese `pf_dora` (female), `pm_alex` (male), and `pm_santa` (male). This integration selects `pf_dora` and `pm_alex`.

Official sources:
- Model and weight-license statement: https://huggingface.co/hexgrad/Kokoro-82M
- Voice labels and Brazilian Portuguese support: https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
- Local inference library and documented API usage: https://github.com/hexgrad/kokoro

The model is downloaded on first use and run by the host; no paid inference provider is involved. The backend does not include or redistribute model weights. Review the official repository and model card for the current library, model, and individual voice/data terms before redistributing or commercial deployment. The speech integration is audio-only. Lip-sync / mouth animation remains unsupported.
