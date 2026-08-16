import pytest

from scripts.env import to_example, from_example


def test_to_example_strips_values(tmp_path):
    env_path = tmp_path / ".env"
    example_path = tmp_path / ".env.example"
    env_path.write_text(
        'DEEPSEEK_API_KEY="sk-secret"\nSEARCHAPI_IO_API_KEY=another-secret\n# 注释保留\n',
        encoding="utf-8",
    )

    to_example(env_path, example_path)
    content = example_path.read_text(encoding="utf-8")

    assert "DEEPSEEK_API_KEY=" in content
    assert "sk-secret" not in content
    assert "another-secret" not in content
    assert "# 注释保留" in content
    assert "SEARCHAPI_IO_API_KEY=" in content


def test_to_example_requires_env(tmp_path):
    with pytest.raises(FileNotFoundError):
        to_example(tmp_path / "missing.env", tmp_path / "example")


def test_from_example_copies(tmp_path):
    example_path = tmp_path / ".env.example"
    env_path = tmp_path / ".env"
    example_path.write_text("KEY1=\nKEY2=\n", encoding="utf-8")

    from_example(example_path, env_path)
    assert env_path.read_text(encoding="utf-8") == "KEY1=\nKEY2=\n"


def test_from_example_refuses_overwrite(tmp_path):
    example_path = tmp_path / ".env.example"
    env_path = tmp_path / ".env"
    example_path.write_text("KEY=\n", encoding="utf-8")
    env_path.write_text("KEY=real-secret\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        from_example(example_path, env_path)
    assert env_path.read_text(encoding="utf-8") == "KEY=real-secret\n"
