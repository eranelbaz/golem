import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts/golem-toml-model.py"


def test_a_model_with_read_paths_resolves_to_its_primary_copy(tmp_path):
    (tmp_path / "golem.toml").write_text(
        '[disks]\nb = { at = "/", ratio = 1 }\na = { at = "/", ratio = 2 }\n'
        '[models.m]\npath = "q/m.gguf"\nread_paths.b = "/b"\nread_paths.a = "/a"\n'
        '[models.x]\npath = "x"\nread_paths.a = "/a"\n')
    def run(name):
        return subprocess.run([str(SCRIPT), name], env = {"GOLEM_CONFIG_DIR": str(tmp_path), "PATH": "/usr/bin"},
                              capture_output = True, text = True, check = True).stdout
    out = run("m")
    assert "GOLEM_MODEL=/a/q/m.gguf\n" in out and "GOLEM_AB_GIB" not in out
    assert "GOLEM_READ_DIRS='/b/q\n/a/q'\n" in out
    assert "GOLEM_MODEL=/a/x\n" in run("x")
