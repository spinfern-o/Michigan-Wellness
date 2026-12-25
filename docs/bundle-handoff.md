# Model bundle and weights: how teammates get them

The model files are not in git (they are large build outputs and checkpoints). They are shared in the team's **U-M Dropbox** folder `michigan-wellness-model-weights` (sign in with your umich.edu account), one subfolder per freeze tag (the current one is `exp-freeze-11/`). Ask the model owner to share the folder with your umich.edu address. The folder is shared with named teammates only, never by an "anyone with the link" link, because the weights are deliberately kept out of the public repo.

Each subfolder holds three files:

| File | Who needs it | What it is |
|---|---|---|
| `model-bundle-<tag>.zip` | everyone who deploys the quiz | the served model files, unpacking to `model/` (meta.json, crisis.onnx, crisis-tfidf.json, emotion-encoder.<hash>.onnx, emotion-tfidf.json, encoder-vocab.json) |
| `model-weights-<tag>.tar.gz` | only whoever rebuilds or retrains the model | `checkpoints/crisis.pt`, the CAPS-signed crisis model `checkpoints/crisis_tfidf/s13/crisis-union.json` with the MiniLM head it pins (`checkpoints/crisis_minilm/s13/crisis-head.json`), and the emotion model's two `.joblib` files |
| `SHA256SUMS` | everyone | the sha256 of both archives and of every file inside them |

No dataset, no Reddit post and no student text is in either archive.

## Deploying the quiz (most teammates)

1. Download `model-bundle-<tag>.zip` and `SHA256SUMS` from the Dropbox subfolder for the tag the handoff names.
2. Check the archive: `shasum -a 256 -c SHA256SUMS --ignore-missing`. Every line you have must say `OK`. If one does not, do not deploy it; ask the model owner.
3. Unzip it and serve its `model/` folder at `/model/` on the quiz's own origin, over HTTPS.
4. Caching (see `docs/q1-model-handoff.md`, hosting): `emotion-encoder.<hash>.onnx` gets `Cache-Control: public, max-age=31536000, immutable`; `meta.json` and every other file gets `Cache-Control: no-cache`.
5. Replace the whole previous `/model/` folder each time, so the old encoder file is gone.

The test files (`parity.json`, `analyzer.json`, `encoder-cases.json`) are deliberately not in the zip: never serve them.

## Rebuilding the bundle (owner or whoever retrains)

You need the weights archive, the repo at the same tag, and Python 3 with the locked dependencies.

1. `git clone` the repo and `git checkout <tag>`.
2. Check and unpack the weights from the repo root: `shasum -a 256 -c SHA256SUMS --ignore-missing`, then `tar -xzf model-weights-<tag>.tar.gz`. The files land at their `model/...` paths.
   - `crisis-union.json`'s sha256 must equal the last `signoff: crisis-model ...` line in `model/experiments/final/caps-signoff.md`, and the files it pins must match the shas inside it. Anything else is not the model CAPS signed.
   - `.joblib` files run code when loaded: load only the ones from this Dropbox folder, after the checksum matches.
3. `cd model && python -m venv .venv && .venv/bin/pip install -r requirements.lock`.
4. Run `.venv/bin/python -m qexp.browser parity cand-t75`. The first run needs network access to fetch `all-MiniLM-L6-v2` (about 90 MB) at the revision pinned in `experiments/protocol.toml`; later runs can use `HF_HUB_OFFLINE=1`.
5. That command rebuilds `web/public/` and records parity. The build is deterministic: a correct rebuild produces the same encoder file name (`emotion-encoder.c5d41a33.onnx` at exp-freeze-9, exp-freeze-10 and exp-freeze-11) and the same hashes as `SHA256SUMS`. A different hash means different weights or code.
6. `.venv/bin/python -m qexp.final gate` must still report `ready: true`.

## Publishing a new version (model owner)

1. Get the gate to `ready: true` at a new freeze tag.
2. `cd model && .venv/bin/python scripts/package_handoff.py` (writes `~/model-handoff/<tag>/`, outside the repo). It refuses unless the gate is ready, the bundle matches the parity record, the crisis checkpoint (and every file a union pins) is the CAPS-signed one and the protocol is frozen.
3. Upload the three files to a new `<tag>/` subfolder in the Dropbox folder. Keep the old subfolders: each one matches a tag in git.
4. Update the tag named in `docs/q1-model-handoff.md` and tell the team.
