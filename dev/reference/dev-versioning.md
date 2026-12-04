# Toolbox versioning policy

Last updated: 2026-12-04

The toolbox uses manual Semantic Versioning. A release requires an explicit request; ordinary commits and
development milestones do not create one.

## Authority and compatibility

Git release tags `vX.Y.Z` are the version authority; new tags are annotated. Earlier `v0.1.0-alpha` and
`v0.2.0-alpha` tags remain valid historical releases; new tags use plain `vX.Y.Z`. Do not rewrite tags
or infer a release from a branch name. The runner shows a release label only for a clean checkout at
an exact release tag. Other checkouts show `development (<short-commit>)`, with `local changes` or
`working tree unknown` when applicable. Without a commit it says `version unavailable`.
Invocation JSON retains both the nearest ancestral `release_tag` and any `exact_release_tag`.
The commit identifies the checkout; an ancestral tag does not version its later changes.

Compatibility covers documented commands, configuration keys and meaning, durable output paths and formats,
and scientific calculation methods. Internal refactors and disposable intermediates are outside that surface.
Before 1.0, incompatible changes still need a breaking-change notice and migration guidance.

| Change | Before 1.0 | From 1.0 onward |
|---|---|---|
| Compatible fix | Patch | Patch |
| Compatible feature | Minor | Minor |
| Incompatible interface or scientific-method change | Minor, with breaking-change notice | Major |

Classify the full delta since the preceding release by its largest required bump. Version `1.0.0` requires
explicit acceptance of interface stability; tests or a milestone alone do not establish it. Later major
releases also require explicit approval.

A numerical bug fix may be a patch if it restores the documented method. Explain the changed results,
cause, measured magnitude and scope, and validate against suitable references. A deliberate method change
is incompatible even when commands and schemas stay stable. Do not re-record a baseline merely to pass a
gate; first explain and accept the result change.

## Release checklist

1. On an explicit release request, compare the candidate with the preceding release tag. Reconcile
   `CHANGELOG.md`'s Unreleased section, classify the full delta, and identify breaks, migration steps,
   numerical changes and known limitations. Agree the target version and any stability decision.
2. Prepare a dated changelog entry and an empty Unreleased section. Follow the
   [Git conventions](dev-git-conventions.md) and [validation ladder](dev-validation.md).
3. Verify the candidate public trunk (`main`) commit and release delta under that ladder, including
   its pre-publication batch gate. Reuse applicable evidence for the same content and inputs; a tag
   alone needs no new run.
   Select software, execution, numerical and visual checks by affected claims. Use
   `semantic_tree_diff.py` when claiming tree compatibility after a shape change. Retain commands,
   results, candidate identity and relevant input identity.
4. With explicit tagging authorization, create a new annotated `vX.Y.Z` tag on the verified `main`
   commit and confirm its target. Never tag a task branch as a toolbox release.
5. Before an authorized push, record the candidate commit and annotated tag object. Confirm that `origin` is the intended public repository and push only the approved branch and exact release tag. Inspect the outgoing commits and tagged tree for local-only files, generated outputs and sensitive content. Keep the pre-push hook enabled and satisfy the [batch gate](dev-validation.md#validation-ladder).
6. After pushing the approved refs, query the public remote with `git ls-remote --exit-code origin refs/heads/main "refs/tags/<tag>" "refs/tags/<tag>^{}"`. Compare the branch, tag object and peeled commit with the corresponding local values from `git rev-parse main "<tag>" "<tag>^{commit}"`. Require all three rows and compare each by ref name. If public `main` has advanced, confirm that it contains the release commit and confirm CI on both platforms for the exact release commit. A tag push alone does not run branch-filtered CI.
7. With separate publication authorization, preview the release against the approved tag, changelog and asset list. Check the version, release notes, and draft or prerelease status. Download the source archive and each approved asset from the public release after publication. Check that the source archive represents the tagged tree, accounting for Git archive attributes, and compare asset names and checksums with the approved files. This toolbox uses Git tags for versions and defines no package build, so only expect additional assets if the release plan includes them.

Git commands can check ref identity and list the tagged tree with `git ls-tree -r --name-only "<tag>^{commit}"`. Archive and asset checks can compare member lists and checksums. Review the release notes and the intended public file and asset list before relying on those checks.

Tagging, pushing and publication are distinct actions. Do not replace a tag after failure or rewrite a
published release; preserve evidence and correct published versions forward.

## Tooling boundary

Inspect local release history with `git tag --merged HEAD --list 'v*'`, `git show <tag>`, and
`git diff <tag>..HEAD`; select an actual release tag, since the listing can include other `v*` names.
The tag remains authoritative. Do not add a `VERSION` file, package version, build backend or packaging
tables as a side effect of ordinary tooling changes; `pyproject.toml` currently defines none of these.
Repository Git automation intentionally declares no file-based version carrier because release tags are
authoritative. Its absence does not create another version source or automate a release.
