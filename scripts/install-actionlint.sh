#!/usr/bin/env bash
# Installs actionlint for `just lint-workflows` in CI. taiki-e/install-action
# doesn't list it, so this takes the official release tarball, checks it
# against the SHA-256 pinned here (from the release's checksums file), and
# puts `actionlint` in the given folder (default ~/.local/bin).
set -euo pipefail

version=1.7.12
dest=${1:-"$HOME/.local/bin"}

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) target=linux_amd64 sha=8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8 ;;
  Linux-aarch64) target=linux_arm64 sha=325e971b6ba9bfa504672e29be93c24981eeb1c07576d730e9f7c8805afff0c6 ;;
  Darwin-arm64) target=darwin_arm64 sha=aba9ced2dee8d27fecca3dc7feb1a7f9a52caefa1eb46f3271ea66b6e0e6953f ;;
  *)
    echo "error: no pinned actionlint $version build for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

tarball="actionlint_${version}_$target.tar.gz"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl --fail --silent --show-error --location --retry 3 --output "$work/$tarball" \
  "https://github.com/rhysd/actionlint/releases/download/v$version/$tarball"
echo "$sha  $work/$tarball" | sha256sum --check --quiet
tar -xzf "$work/$tarball" -C "$work" actionlint
mkdir -p "$dest"
install -m 0755 "$work/actionlint" "$dest/actionlint"
echo "actionlint $version installed in $dest"
