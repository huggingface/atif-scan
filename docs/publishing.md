# Publishing to PyPI and GitHub

`atif-scan` and `atif-inspect` are console entry points in the same distribution.
After publication:

```bash
uvx atif-scan@latest --help
uvx atif-scan@latest --version
uvx --from atif-scan@latest atif-inspect --help
```

## One-time configuration

The PyPI project owner configures a GitHub Trusted Publisher with owner
`huggingface`, repository `atif-scan`, workflow filename `publish.yml` and environment
`pypi`. No long-lived PyPI token is stored in GitHub. The GitHub `pypi` environment
allows only the `main` branch and `v*` tags; manual dispatch is accepted only on main.
Actions are pinned to commits and maintained by Dependabot.

## Release flow

1. Update the project version and lockfile, run all four development checks, build
   and inspect synthetic viewer screenshots, and merge to main.
2. Create and push an annotated stable `vMAJOR.MINOR.PATCH` tag whose version
   matches `pyproject.toml`. Release commits must be ancestors of main.
   **Pushing the tag starts publication**; do not also dispatch the workflow.
   For 0.9.0, after verifying that `origin/main` is the intended release commit:

   ```bash
   git fetch origin main --tags
   git log -1 --oneline origin/main
   git tag -a v0.9.0 origin/main -m "atif-scan 0.9.0"
   git push origin refs/tags/v0.9.0
   ```
3. `publish.yml` validates the tag, tests the exact release commit on Python 3.12
   and 3.14, then builds one wheel and one source archive from a clean checkout.
4. Archive validation rejects paths outside the package namespace, links and
   untracked source files. Only the two validated distributions are uploaded.
   Isolated wheel smoke tests compare `atif-scan --version` with the tag
   and exercise both console scripts and synthetic v1 and v2 scans;
   fresh base and MCP-extra resolutions must meet the recorded dependency security
   floors.
5. A separate, source-free `pypi` job downloads the immutable build artifact and
   uploads it using OIDC Trusted Publishing and PyPI attestations. Only that job
   has `id-token: write`. It does not install or execute the release package.
6. Only after PyPI succeeds, a separate job with `contents: write` verifies the
   remote tag still points at the published commit. It creates a GitHub release
   with generated notes and marks it **Latest**, or marks an existing stable
   release Latest without overwriting its notes. It never promotes an older
   version over a newer stable release.

CI jobs must succeed in this workflow: unrelated concurrently running checks do not
authorize publication. Publishing is serialized and never cancels an in-progress
upload. Existing versions are not skipped or overwritten; investigate partial
uploads before retrying. PyPI releases and published Git tags are immutable.

## Recovery

Manual dispatch is for an **existing, pushed tag** that has not been uploaded to
PyPI. It never creates a tag. If resolution failed because the tag was missing,
follow step 2 instead. If only the GitHub release job failed after a successful
upload, use **Re-run failed jobs** on that run; do not publish to PyPI again.

```bash
# Only if the remote tag exists and the version is not on PyPI:
gh workflow run publish.yml --ref main -f release_tag=v0.9.0
```

The workflow/validator checkout remains separate from the pinned release checkout.
Do not publish from an arbitrary branch or introduce a replacement package version
under an existing tag.

The main lockfile includes patched `certifi` and `filelock` versions. Historical tags
retain their original lockfiles. Wheels do not enforce `uv.lock`: `uvx` resolves
runtime dependencies from package metadata. Smoke checks therefore also validate
fresh dependency resolutions, including the optional MCP dependency set.

After upload, verify the PyPI file hashes against the workflow artifacts and run
`uvx atif-scan@0.9.0 --version` and `uvx atif-scan@latest --version` from outside the
checkout. A successful GitHub tag/build alone does not mean PyPI was updated.
