"""The npm release consumes the version already reviewed on main."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/release-npm.yml"


def test_npm_release_never_bumps_or_pushes_main():
    """Version changes belong to the same PR, not the release workflow."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    commands = "\n".join(step.get("run", "") for step in workflow["jobs"]["release"]["steps"])
    for forbidden in ("bump_version.py", "git commit", "HEAD:main", "bun install"):
        assert forbidden not in commands
    inputs = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"]["workflow_dispatch"][
        "inputs"
    ]
    assert "bump" not in inputs
    assert "version" not in inputs


def test_npm_release_and_publish_share_dispatch_sha():
    """Advancing main cannot change the tagged or packed release source."""
    release = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert release["release"]["if"] == "github.ref == 'refs/heads/main'"
    checkout = next(
        step for step in release["release"]["steps"] if "checkout@" in step.get("uses", "")
    )
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert release["publish"]["with"]["ref"] == "${{ github.sha }}"
    assert release["publish"]["with"]["expected_version"] == "${{ needs.release.outputs.new }}"
    publish = yaml.safe_load((ROOT / ".github/workflows/publish-npm.yml").read_text())
    for job in ("fli-js-tests", "release-build"):
        checkout = next(
            step for step in publish["jobs"][job]["steps"] if "checkout@" in step.get("uses", "")
        )
        assert checkout["with"]["ref"] == "${{ inputs.ref || github.sha }}"


@pytest.mark.parametrize("packed_version, expected", [("0.7.42", 0), ("0.7.41", 1)])
def test_packed_npm_version_must_match_reviewed_release(tmp_path, packed_version, expected):
    """The actual pack inspector rejects a mismatched release artifact."""
    publish = yaml.safe_load((ROOT / ".github/workflows/publish-npm.yml").read_text())
    step = next(
        step
        for step in publish["jobs"]["release-build"]["steps"]
        if step.get("name") == "Inspect packed contents"
    )
    assert step.get("env", {}).get("EXPECTED_VERSION") == "${{ inputs.expected_version }}"
    inspector = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    pack = tmp_path / "pack.json"
    pack.write_text(
        json.dumps(
            [
                {
                    "version": packed_version,
                    "size": 1,
                    "files": [
                        {"path": name}
                        for name in ("dist/index.js", "package.json", "README.md", "LICENSE")
                    ],
                }
            ]
        )
    )
    result = subprocess.run(
        ["python3", "-c", inspector],
        env={**os.environ, "PACK_JSON": str(pack), "EXPECTED_VERSION": "0.7.42"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, result.stderr
    if expected:
        assert "Packed version does not match reviewed release" in result.stderr


def test_npm_release_selects_committed_version_without_mutation(tmp_path):
    """Run the actual workflow selector; a second patch bump must not occur."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["release"]["steps"]
    selector = next((step for step in steps if step.get("id") == "version"), None)
    assert selector is not None
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/bump_version.py", tmp_path / "scripts/bump_version.py")
    package = tmp_path / "fli-js/package.json"
    package.parent.mkdir()
    original = json.dumps({"name": "fli-js", "version": "0.7.42"})
    package.write_text(original)
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", selector["run"]],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_OUTPUT": str(output), "BUMP": "patch"},
        check=True,
    )
    assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
        "current": "0.7.42",
        "new": "0.7.42",
        "tag": "fli-js-v0.7.42",
    }
    assert package.read_text() == original
